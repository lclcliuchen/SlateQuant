"""Price and select precision across the backbone of a local decoder."""

from collections.abc import Mapping
from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from types import MappingProxyType

import torch

from ._shards import _valid_hash
from ._stock_inputs import _split_limit
from ._token_records import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
    iter_stock_token_documents,
)
from .budget import (
    PrecisionBudgetEstimate,
    PrecisionBudgetResult,
    _option_mapping,
    _original_payload,
    _plan_precision_budget,
    _precision_layout,
)
from .causal import _window_sizes, iter_causal_windows
from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .checkpoint_pricing import _checkpoint_menu, _resolve_assignment
from .generation import _configuration
from .model_calibration import LayerCalibrationOptions, _positive_integer
from .precision_identity import _menu_sha256
from .profile_selection import (
    _profile_choices,
    _profile_metric,
    _profile_pin,
    _profile_requirements,
    _profile_source,
)
from .split_validation import open_token_split
from .stock_blocks import StockBlockPlan
from .stock_calibration import _DEFAULT_SAMPLE_BYTES, _backbone, _inputs, _stock_prefix
from .stock_evaluation import stock_causal_forward
from .stock_import import (
    _check_model_pin,
    _load_weights,
    _open_stock_template,
    load_verified_stock_model,
)
from .transformers_cli import _TEMPLATE_LIMIT, _template_bytes


@dataclass(frozen=True)
class StockPrecisionPlan:
    """Apply a shared menu of named precisions to selected decoder blocks.

    The allocator can choose independently for each projection. Use None as
    the value of a dense option. Leave blocks unset to cover all blocks.
    """

    choices: Mapping[str, LayerCalibrationOptions | None]
    blocks: tuple[int, ...] | None = None

    def __post_init__(self):
        StockBlockPlan(blocks=self.blocks)
        choices = _option_mapping({"backbone": self.choices})["backbone"]
        if any(
            option is not None and not isinstance(option, LayerCalibrationOptions)
            for option in choices.values()
        ):
            raise TypeError("Stock choices must be LayerCalibrationOptions or None")
        object.__setattr__(self, "choices", MappingProxyType(choices))

    def expand(self, config):
        """Return a separate named choice mapping for each backbone projection."""
        groups = StockBlockPlan(blocks=self.blocks).groups(config)
        return {name: dict(self.choices) for group in groups for name in group}


def _backbone_choices(model, layers):
    if isinstance(layers, StockPrecisionPlan):
        return layers.expand(model.config)
    groups = _option_mapping(layers)
    prefix = model.base_model_prefix + "."
    if any(not name.startswith(prefix) for name in groups):
        raise ValueError(
            f"Precision selection requires backbone layers under {prefix!r}"
        )
    return groups


@dataclass(frozen=True)
class _StockPricing:
    estimate: PrecisionBudgetEstimate
    checks: dict
    targets: tuple
    choices: dict

    def checkpoints(self, model):
        return _checkpoint_menu(model, self.choices, self.targets, self.estimate)


def _price_meta_targets(model, layers, max_rows, input_profiles=None):
    """Use the same named layer menu and cost model as the allocation search."""
    choices = _option_mapping(_backbone_choices(model, layers))
    targets, estimate = _precision_layout(
        model, choices, _template_bytes(model), max_rows, metadata_only=True
    )
    checks = {}
    if input_profiles is not None:
        for binding, layer, item, _ in _profile_requirements(
            targets, choices, input_profiles
        ):
            checks[binding.name] = (layer, item.parameter_sha256)
    return _StockPricing(estimate, checks, targets, choices)


def _pricing_profiles(profiles, metric, expected):
    _check_model_pin(expected)
    if profiles is None:
        if metric is not None:
            raise ValueError("A profile metric requires input profiles")
        return None, expected
    _profile_metric(metric)
    return _profile_source(profiles, expected)


def estimate_stock_budget(
    source,
    *,
    layers,
    input_profiles=None,
    profile_metric=None,
    expected_model_sha256=None,
    max_rows=128,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Inspect a local stock model and price each choice without calibration.

    Pass a StockPrecisionPlan or a mapping from layer paths to named choices.
    Validate the full checkpoint, including sharded weights, without
    materializing decoder parameters. Verify reused projection fingerprints
    during the scan. The residual width determines the price. Ranking the
    actual columns happens during fitting. Requested and profiled model
    digests must agree with the source. No token documents are needed.
    """
    max_rows = _positive_integer(max_rows, "Sample capacity")
    input_profiles, expected_model_sha256 = _pricing_profiles(
        input_profiles, profile_metric, expected_model_sha256
    )
    with _open_stock_template(
        source,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
    ) as (directory, inventory, model, state, counts):
        pricing = _price_meta_targets(model, layers, max_rows, input_profiles)
        _load_weights(
            directory,
            inventory,
            state,
            counts,
            expected=expected_model_sha256,
            profile_checks=pricing.checks,
        )
        return pricing.estimate


@dataclass(frozen=True)
class StockBudgetResult:
    """Allocation, input accounting and capacity limits from one local search."""

    plan: PrecisionBudgetResult
    model_type: str
    context_size: int
    stride: int
    max_windows: int
    max_rows: int
    seed: int
    sample_capacity_bytes: int
    replay_capacity_bytes: int
    streams: dict[str, dict[str, int]]
    workload: str
    max_held_out_mse: float | None
    profile_info: dict | None = None
    attention_implementation: str | None = None
    token_split_sha256: str | None = None
    model_sha256: str | None = None
    menu_sha256: str | None = None
    fixed_allocation: Mapping[str, str] | None = None

    def report(self):
        """Return serializable measurements for the allocation and its inputs."""
        return {
            **self.plan.report(),
            **(
                {"input_profiles": deepcopy(self.profile_info)}
                if self.profile_info
                else {}
            ),
            "model_type": self.model_type,
            **({"model_sha256": self.model_sha256} if self.model_sha256 else {}),
            **({"menu_sha256": self.menu_sha256} if self.menu_sha256 else {}),
            **(
                {"fixed_allocation": dict(self.fixed_allocation)}
                if self.fixed_allocation is not None
                else {}
            ),
            "attention_implementation": self.attention_implementation,
            **(
                {"token_split_sha256": self.token_split_sha256}
                if self.token_split_sha256
                else {}
            ),
            "workload": self.workload,
            "context_size": self.context_size,
            "stride": self.stride,
            "max_windows": self.max_windows,
            "max_rows": self.max_rows,
            "max_held_out_mse": self.max_held_out_mse,
            "seed": self.seed,
            "sample_capacity_bytes": self.sample_capacity_bytes,
            "replay_capacity_bytes": self.replay_capacity_bytes,
            "streams": {role: dict(row) for role, row in self.streams.items()},
        }


def _scoring_batches(documents, size, stride, limit, counts):
    def windows():
        for document in documents:
            if document.tokens:
                counts["documents"] += 1
            yield from iter_causal_windows(document, context_size=size, stride=stride)

    # A prompt-only window consumes the same input allowance as a scored one.
    # It must not move the end of the evaluation prefix.
    for window in islice(windows(), limit):
        counts["tokens"] += len(window.input_ids) - window.prefix_tokens
        counts["windows"] += 1
        targets = int(window.score_mask.sum())
        if targets:
            counts["targets"] += targets
            counts["scored_windows"] += 1
            yield window


def _budget_forward(model, batch):
    if torch.is_tensor(batch):
        return _backbone(model, batch)
    logits = stock_causal_forward(model, batch).logits
    # The prediction for token i is at i - 1. Replayed context and the first
    # token of a document never count toward ranking or held-out metrics.
    return logits[0, :-1][batch.score_mask[1:]]


def _distinct_inputs(paths):
    seen = {}
    for role, path in paths.items():
        info = Path(path).stat()
        identity = (info.st_dev, info.st_ino)
        if identity in seen:
            raise ValueError(
                f"{seen[identity]} and {role} require separate token files"
            )
        seen[identity] = role


@torch.no_grad()
def plan_stock_budget(
    source,
    fit_documents=None,
    ranking_documents=None,
    *,
    layers,
    max_model_bytes,
    workload,
    context_size,
    held_out_documents=None,
    token_split=None,
    expected_split_sha256=None,
    expected_model_sha256=None,
    expected_menu_sha256=None,
    max_split_bytes=None,
    max_held_out_mse=None,
    input_profiles=None,
    profile_metric=None,
    stride=None,
    max_rows=128,
    max_windows=16,
    seed=0,
    search="pareto",
    fixed_allocation=None,
    ranking_metric="logit_kl",
    max_trials=8,
    frontier_limit=512,
    max_checkpoint_bytes=None,
    require_checkpoint=False,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_sample_bytes=_DEFAULT_SAMPLE_BYTES,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Fit and rank stock decoder projections against distinct local JSONL files.

    Fit windows include all input tokens in non-overlapping chunks. Ranking
    and held-out windows use shifted, masked next-token logits. The window
    limit applies independently to each stream, including unscored windows.
    Saved input profiles can supply a common feature order across every
    automatic residual width. Fixed column lists and dense choices are kept.
    The sample limit counts fit reservoirs and retained token and mask tensors.
    Each pass has independent module registries and shares the importer's
    read-only parameters and buffers. Weights, fitted options and transient
    solver allocations have separate costs.

    Alternatively pass token_split pointing to a published three-way split.
    The full inventory is verified, including records beyond max_windows.
    Pin its exact manifest with expected_split_sha256.
    Use expected_model_sha256 to require a known source before reading
    any calibration or evaluation rows. Profile model digests also apply.
    Pin the expanded layer options with expected_menu_sha256 from a
    checkpoint count. This identifies the requested choices before
    resolving profile columns. The fit data and profiles remain separate.
    With search="checkpoint", only packed assignments within both byte
    limits consume trials. Their predicted file lengths are checked on the
    bound models before scoring.
    Set search="fixed" and fixed_allocation to fit just one complete
    assignment from the requested menu. The menu digest still covers all
    requested options. The sample limit covers only the selected choices.
    """
    if (search == "fixed") != (fixed_allocation is not None):
        raise ValueError("Use fixed_allocation and search='fixed' together")
    if expected_menu_sha256 is not None and not _valid_hash(expected_menu_sha256):
        raise ValueError("Expected a lowercase precision menu SHA-256")
    max_split_bytes = _split_limit(token_split, expected_split_sha256, max_split_bytes)
    if token_split is None:
        if fit_documents is None or ranking_documents is None:
            raise ValueError(
                "Provide separate fit and ranking documents or a token split"
            )
    elif any(
        path is not None
        for path in (fit_documents, ranking_documents, held_out_documents)
    ):
        raise ValueError("Separate documents cannot be combined with a token split")
    context_size, stride = _window_sizes(context_size, stride)
    max_windows = _positive_integer(max_windows, "Window limit")
    max_rows = _positive_integer(max_rows, "Sample capacity")
    limit = _positive_integer(max_sample_bytes, "Precision sample byte limit")
    if input_profiles is not None:
        input_profiles, expected_model_sha256 = _profile_source(
            input_profiles, expected_model_sha256
        )
    model, model_sha256 = load_verified_stock_model(
        source,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
        expected_model_sha256=expected_model_sha256,
    )
    geometry = _configuration(model.config, 4)
    if context_size > geometry.context:
        raise ValueError(f"Context size exceeds the model limit of {geometry.context}")
    requested = _option_mapping(_backbone_choices(model, layers))
    selected = None
    if fixed_allocation is not None:
        selected = _resolve_assignment(requested, fixed_allocation)
        if not any(
            requested[name][label] is not None for name, label in selected.items()
        ):
            raise ValueError(
                "A fixed checkpoint requires at least one packed projection"
            )
    choices, profile_info = _profile_choices(
        model, requested, input_profiles, profile_metric
    )
    if selected is not None:
        choices = {
            name: {label: choices[name][label]} for name, label in selected.items()
        }
    targets, estimate = _precision_layout(
        model, _option_mapping(choices), _original_payload(model), max_rows
    )
    menu_sha256 = _menu_sha256(targets, requested)
    if expected_menu_sha256 is not None and menu_sha256 != expected_menu_sha256:
        raise ValueError(
            "The selected precision menu SHA-256 differs from the expected digest"
        )
    paths = {"fit": fit_documents, "ranking": ranking_documents}
    if held_out_documents is not None or token_split is not None:
        paths["held_out"] = held_out_documents
    # Each fit token uses an int64 ID. Each scoring token also has a bool mask.
    replay = (8 + 9 * (len(paths) - 1)) * context_size * max_windows
    capacity = estimate.sample_capacity_bytes + replay
    if capacity > limit:
        raise ValueError(
            f"Precision samples require {capacity} bytes, above the {limit}-byte limit"
        )
    counts = {role: {"documents": 0, "tokens": 0, "windows": 0} for role in paths}
    for role in paths.keys() - {"fit"}:
        counts[role].update(targets=0, scored_windows=0)
    with ExitStack() as stack:
        checked = None
        if token_split is not None:
            checked = stack.enter_context(
                open_token_split(
                    token_split,
                    expected_manifest_sha256=_profile_pin(
                        profile_info, expected_split_sha256
                    ),
                    vocabulary_size=geometry.vocabulary,
                    max_output_bytes=max_split_bytes,
                    max_record_bytes=max_line_bytes,
                    max_document_tokens=max_document_tokens,
                )
            )
            if checked.report.outputs.ranking is None:
                raise ValueError("Precision search requires a ranking partition")

        def read(role):
            if checked is not None:
                records = checked.documents(role)
            else:
                if role == "fit":
                    _distinct_inputs(paths)
                records = iter_stock_token_documents(
                    paths[role],
                    max_line_bytes=max_line_bytes,
                    max_document_tokens=max_document_tokens,
                    vocabulary_size=geometry.vocabulary,
                )
            documents = stack.enter_context(closing(records))
            if role == "fit":
                yield from _inputs(documents, context_size, counts[role])
            else:
                yield from _scoring_batches(
                    documents, context_size, stride, max_windows, counts[role]
                )

        # Both model and forward adapter are owned here. User-supplied models
        # and callbacks in the public planner always receive isolated tensors.
        result = _plan_precision_budget(
            model,
            choices,
            read("fit"),
            read("ranking"),
            clone=_stock_prefix,
            max_model_bytes=max_model_bytes,
            workload=workload,
            held_out_batches=read("held_out") if "held_out" in paths else None,
            max_held_out_mse=max_held_out_mse,
            max_rows=max_rows,
            max_batches=max_windows,
            seed=seed,
            forward=_budget_forward,
            search="checkpoint" if selected is not None else search,
            ranking_metric=ranking_metric,
            max_trials=max_trials,
            frontier_limit=frontier_limit,
            max_checkpoint_bytes=max_checkpoint_bytes,
            require_checkpoint=require_checkpoint,
        )
    if selected is not None:
        result = replace(result, search="fixed")
    return StockBudgetResult(
        plan=result,
        fixed_allocation=MappingProxyType(selected) if selected is not None else None,
        model_sha256=model_sha256,
        menu_sha256=menu_sha256,
        token_split_sha256=checked.report.sha256 if checked is not None else None,
        model_type=model.config.model_type,
        attention_implementation=model.config._attn_implementation,
        context_size=context_size,
        stride=stride,
        max_windows=max_windows,
        max_rows=max_rows,
        seed=int(seed),
        sample_capacity_bytes=estimate.sample_capacity_bytes,
        replay_capacity_bytes=replay,
        streams=counts,
        profile_info=profile_info,
        workload=workload,
        max_held_out_mse=None if max_held_out_mse is None else float(max_held_out_mse),
    )
