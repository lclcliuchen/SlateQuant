"""Build packed CPU checkpoints directly from local stock models and token IDs."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import chain
from math import isfinite
from pathlib import Path

import torch

from ._stock_inputs import StockInput
from ._token_records import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
)
from .causal import _registered_payload
from .checkpoint import (
    _DEFAULT_TENSOR_LIMIT,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
)
from .generation import _configuration
from .model import _resolve_targets, plan_projection_bindings
from .model_calibration import (
    _calibration_settings,
    _packing_options,
    _positive_integer,
    _sample_capacity,
    calibrate_model,
)
from .profile_selection import _profile_layers, _profile_pin, _profile_source
from .progressive import _calibrate_stages
from .stock_blocks import StockBlockPlan
from .transformers_cli import _TEMPLATE_LIMIT

_DEFAULT_SAMPLE_BYTES = 256 << 20


def _inputs(documents, context_size, counts, *, start_window=0):
    # There are no labels during calibration. Disjoint chunks sample every
    # consumed token once without carrying activations across two documents.
    for document in documents:
        tokens = document.tokens
        first = 0
        if start_window:
            available = (len(tokens) + context_size - 1) // context_size
            skip = min(start_window, available)
            start_window -= skip
            first = skip * context_size
        if first >= len(tokens):
            continue
        counts["documents"] += 1
        for offset in range(first, len(tokens), context_size):
            part = tokens[offset : offset + context_size]
            counts["tokens"] += len(part)
            counts["windows"] += 1
            yield torch.tensor([part], dtype=torch.long, device="cpu")


def _backbone(model, inputs):
    # Calibration needs the activations, never a vocabulary-sized logits matrix.
    hidden = model.base_model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        use_cache=False,
        return_dict=True,
    ).last_hidden_state
    if not torch.isfinite(hidden).all():
        raise ValueError("Non-finite decoder output during calibration")
    return hidden


def _stock_prefix(model):
    """Separate module registries while sharing the importer's read-only tensors."""
    shared = {id(value): value for value in chain(model.parameters(), model.buffers())}
    prefix = deepcopy(model, shared)
    originals = {id(module) for module in model.modules()}
    if any(id(module) in originals for module in prefix.modules()):
        raise ValueError("Stock decoder must have independent module registries")
    return prefix


def _sample_budget(model, layers, groups, max_rows, replay_bytes, limit):
    _, targets = _resolve_targets(model, layers)
    prefix = model.base_model_prefix + "."
    capacities = {}
    for binding, _ in targets:
        if not binding.name.startswith(prefix):
            raise ValueError(f"Calibration requires backbone layers under {prefix!r}")
        options = layers[binding.name]
        keep, _ = _packing_options(binding, options)
        capacities[binding.name] = _sample_capacity(binding, options, keep, max_rows)
    if groups:
        # The first stage has no packed prefix. Later stages pair fresh
        # dense and packed-prefix rows and release both before moving on.
        samples = max(
            sum(capacities[name] for name in group) * (2 if index else 1)
            for index, group in enumerate(groups)
        )
    else:
        samples = sum(capacities.values())
    total = samples + replay_bytes
    if total > limit:
        raise ValueError(
            f"Calibration samples require {total} bytes, above the {limit}-byte limit"
        )
    return samples


@torch.no_grad()
def pack_stock_checkpoint(
    source,
    documents=None,
    destination=None,
    *,
    layers,
    context_size,
    token_split=None,
    expected_split_sha256=None,
    expected_model_sha256=None,
    max_split_bytes=None,
    progressive=False,
    input_profiles=None,
    profile_metric=None,
    max_windows=32,
    max_rows=128,
    seed=0,
    batch_rows=256,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_sample_bytes=_DEFAULT_SAMPLE_BYTES,
    max_shard_bytes=None,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Calibrate named backbone projections and publish a new file or shard directory.

    Pass a mapping of layer paths to options or a StockBlockPlan. The local
    model is owned by this call. Input documents contain token IDs,
    optional scoring masks do not exclude activation rows from calibration.
    For a verified split, omit documents and pass destination by name.
    Only the fit role supplies activation rows.
    In progressive mode, each block is calibrated using the packed prefix.
    An input profile mapping fixes the floating columns using dense model
    statistics before any block is packed. Fitting still uses the supplied
    calibration documents and the current prefix.
    A stored model digest or expected_model_sha256 checks every source
    weight, including earlier layers that influence the selected inputs.
    The report identifies both the original stock model and the published
    checkpoint. Sharding does not change either digest.
    The sample budget covers paired activation reservoirs, peak profiles,
    and retained token batches. Model weights and workspaces are separate.
    """
    from .stock_import import load_verified_stock_model

    if destination is None:
        raise ValueError("Choose a checkpoint destination")
    inputs = StockInput(
        documents=documents,
        token_split=token_split,
        expected_split_sha256=expected_split_sha256,
        max_split_bytes=max_split_bytes,
        max_line_bytes=max_line_bytes,
        max_document_tokens=max_document_tokens,
    )
    if not isinstance(progressive, bool):
        raise TypeError("progressive must be a boolean")
    if not isinstance(layers, StockBlockPlan):
        if progressive:
            raise ValueError("Progressive calibration needs a StockBlockPlan")
        if not isinstance(layers, Mapping) or not layers:
            raise ValueError("Select at least one named backbone layer")
        layers = dict(layers)
    context_size = _positive_integer(context_size, "Calibration context size")
    max_rows, max_windows, seed, batch_rows, _ = _calibration_settings(
        max_rows, max_windows, seed, batch_rows, _backbone
    )
    sample_limit = _positive_integer(max_sample_bytes, "Calibration sample byte limit")
    if max_shard_bytes is not None:
        max_shard_bytes = _positive_integer(max_shard_bytes, "Shard byte limit")
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {destination}")
    if not destination.parent.is_dir():
        raise ValueError("Checkpoint destination needs an existing parent directory")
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
        raise ValueError(
            f"Calibration context exceeds the model limit of {geometry.context}"
        )
    groups = ()
    if isinstance(layers, StockBlockPlan):
        blocks = layers.groups(model.config)
        layers = {name: opt for group in blocks for name, opt in group.items()}
        if progressive:
            groups = tuple(tuple(group) for group in blocks)
    layers, profile_info = _profile_layers(
        model, layers, input_profiles, profile_metric
    )
    replay_bytes = 8 * context_size * max_windows if progressive else 0
    sample_bytes = _sample_budget(
        model, layers, groups, max_rows, replay_bytes, sample_limit
    )
    dense_bytes = _registered_payload(model)["logical_tensor_bytes"]
    counts = {"documents": 0, "tokens": 0, "windows": 0}
    settings = dict(
        max_rows=max_rows,
        max_batches=max_windows,
        seed=seed,
        batch_rows=batch_rows,
        forward=_backbone,
    )
    details = {}
    if profile_info is not None:
        details["input_profiles"] = profile_info
        if token_split is not None:
            inputs = replace(
                inputs,
                expected_split_sha256=_profile_pin(profile_info, expected_split_sha256),
            )
    with inputs.open("fit", geometry.vocabulary) as (corpus, provenance):
        details.update(provenance)
        batches = _inputs(corpus, context_size, counts)
        if progressive:
            result = _calibrate_stages(
                model,
                layers,
                groups,
                batches,
                owned_prefix=_stock_prefix(model),
                **settings,
            )
            model = result.model
            details["stages"] = [asdict(stage) for stage in result.stages]
        else:
            result = calibrate_model(model, layers, batches, **settings)
            plan_projection_bindings(model, result.projections).apply()
    summaries = {}
    for name, report in result.layers.items():
        record = asdict(report)
        if any(
            isinstance(value, float) and not isfinite(value)
            for value in record.values()
        ):
            raise ValueError(f"Non-finite calibration metric for {name!r}")
        record["shape"] = asdict(result.projections[name].shape)
        summaries[name] = record
    packed_bytes = _registered_payload(model)["logical_tensor_bytes"]
    if max_shard_bytes is None:
        checkpoint_sha256 = save_model_checkpoint(
            destination, model, max_tensor_bytes=max_tensor_bytes, overwrite=False
        )
    else:
        checkpoint_sha256 = save_sharded_model_checkpoint(
            destination,
            model,
            max_tensor_bytes=max_tensor_bytes,
            max_shard_bytes=max_shard_bytes,
        )
    return {
        "model_type": model.config.model_type,
        "model_sha256": model_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "attention_implementation": model.config._attn_implementation,
        "storage": {
            "format": "single" if max_shard_bytes is None else "sharded",
            "dense_tensor_bytes": dense_bytes,
            "packed_tensor_bytes": packed_bytes,
            "sample_capacity_bytes": sample_bytes,
            "replay_capacity_bytes": replay_bytes,
        },
        "calibration": {
            **counts,
            "windows": result.batches,
            "seed": result.seed,
            "context_size": context_size,
        },
        "layers": summaries,
        **details,
    }
