"""Preflight local decoder sizes and bindings without allocating CPU weights."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .checkpoint_counts import CheckpointBudget, _count_checkpoints
from .generation import _configuration
from .model_calibration import _positive_integer
from .precision_identity import _menu_sha256
from .profile_selection import _profile_report
from .stock_budget import _price_meta_targets, _pricing_profiles
from .stock_import import (
    _NAMES,
    _load_weights,
    _open_stock_template,
    _tensor_entries,
)
from .transformers_cli import _TEMPLATE_LIMIT, _template_bytes


def _serialized(source):
    sizes = Counter()
    for record in source.records.values():
        sizes[_NAMES[record.dtype]] += record.stop - record.start
    files = [shard.revision[2] for shard in source.shards]
    payload = sum(sizes.values())
    return {
        "shards": len(files),
        "file_bytes": sum(files),
        "header_bytes": sum(files) - payload,
        "tensor_bytes": payload,
        "tensor_count": len(source.records),
        "tensor_bytes_by_dtype": dict(sorted(sizes.items())),
        "largest_file_bytes": max(files),
        "largest_tensor_bytes": max(r.stop - r.start for r in source.records.values()),
    }


def _template(model, state):
    aliases = defaultdict(list)
    retained = {}
    for name, value in state.items():
        aliases[id(value)].append(name)
        retained[id(value)] = value.nbytes
    return {
        "registered_bytes": _template_bytes(model),
        "parameter_bytes": sum(p.nbytes for p in model.parameters()),
        "buffer_bytes": sum(b.nbytes for b in model.buffers()),
        "state_bytes": sum(retained.values()),
        "state_names": len(state),
        "state_objects": len(retained),
        "aliases": sorted(
            sorted(group) for group in aliases.values() if len(group) > 1
        ),
    }


def _geometry(model):
    width = model.get_input_embeddings().weight.element_size()
    geometry = _configuration(model.config, width)
    retained = geometry.retained_tokens(geometry.context)
    return {
        "vocabulary_size": geometry.vocabulary,
        "context_size": geometry.context,
        "decoder_layers": geometry.layers,
        "key_value_heads": geometry.key_heads,
        "head_width": geometry.head_width,
        "key_value_element_bytes": width,
        "key_value_bytes_per_token": geometry.step_bytes,
        "max_retained_tokens": retained,
        "max_retained_key_value_bytes": retained * geometry.step_bytes,
    }


def _locations(source, state, entries):
    by_name = {
        record.name: {
            "name": record.name,
            "file": shard.name,
            "offset": shard.data_offset + record.start,
            "bytes": record.stop - record.start,
        }
        for shard in source.shards
        for record in shard.tensors
    }
    rows = []
    for entry in entries:
        names = entry["names"]
        target = state[names[0]]
        rows.append(
            {
                **entry,
                "template_dtype": _NAMES[target.dtype],
                "template_bytes": target.nbytes,
                "locations": [by_name[name] for name in names if name in by_name],
            }
        )
    return rows


def inspect_stock_model(
    path,
    *,
    verify_weights=False,
    details=False,
    precision_plan=None,
    checkpoint_allocation=None,
    checkpoint_budget=None,
    checkpoint_prices=False,
    input_profiles=None,
    profile_metric=None,
    max_rows=128,
    expected_model_sha256=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Inspect a local Safetensors inventory without building a CPU decoder.

    The same shape, alias, dtype and capacity checks as load_stock_model
    apply. File sizes cover Safetensors shards including their headers.
    Registered bytes include nonpersistent buffers. The KV estimate assumes
    a single sequence at the decoder's native precision.

    Set ``verify_weights=True`` to scan the payload, check finite and tied
    values and identify the configuration and logical weights together.
    Providing ``expected_model_sha256`` always enables that check.
    Use ``details=True`` to include per-object storage locations and
    absolute byte offsets. Per-object hashes require payload verification.
    Supply a StockPrecisionPlan or a per-layer menu as precision_plan to
    estimate storage and calibration reservoirs for up to max_rows samples.
    Pricing uses the same source and template as the inventory. Without
    verification the estimate cannot certify any weight values.
    Input profiles require a menu and always enable a full weight scan.
    An explicit checkpoint_allocation maps each selected layer to a menu
    label. It adds exact manifest and logical checkpoint sizes to the
    estimate. An entirely dense assignment has no packed checkpoint.
    Supply a CheckpointBudget to count the labels that fit both byte
    limits, independently of any explicit checkpoint_allocation. Counts
    are decimal strings. The count checks storage, not model quality.
    Use checkpoint_prices=True to also list assignment multiplicities
    at each distinct pair of tensor and file sizes.
    """
    if type(verify_weights) is not bool:
        raise ValueError("verify_weights must be a Boolean")
    if type(details) is not bool:
        raise ValueError("details must be a Boolean")
    if input_profiles is not None and precision_plan is None:
        raise ValueError("Input profiles require a precision plan")
    if checkpoint_allocation is not None and precision_plan is None:
        raise ValueError("Checkpoint allocation requires a precision plan")
    if type(checkpoint_prices) is not bool:
        raise ValueError("checkpoint_prices must be a Boolean")
    if checkpoint_prices and checkpoint_budget is None:
        checkpoint_budget = CheckpointBudget()
    if checkpoint_budget is not None:
        if not isinstance(checkpoint_budget, CheckpointBudget):
            raise ValueError("checkpoint_budget must be a CheckpointBudget")
        if precision_plan is None:
            raise ValueError("Checkpoint counting requires a precision plan")
    input_profiles, expected_model_sha256 = _pricing_profiles(
        input_profiles, profile_metric, expected_model_sha256
    )
    max_rows = _positive_integer(max_rows, "Sample capacity")
    verify_weights = (
        verify_weights
        or expected_model_sha256 is not None
        or input_profiles is not None
    )
    with _open_stock_template(
        path, max_template_bytes=max_template_bytes, max_tensor_bytes=max_tensor_bytes
    ) as (directory, source, model, state, binding_counts):
        report = {
            "schema": "slatequant-stock-inspection/1",
            "model_type": model.config.model_type,
            "attention_implementation": model.config._attn_implementation,
            "config_sha256": source.config_sha256,
            "payload_verified": verify_weights,
            "safetensors": _serialized(source),
            "template": _template(model, state),
            "geometry": _geometry(model),
        }
        checks = {}
        if precision_plan is not None:
            pricing = _price_meta_targets(
                model, precision_plan, max_rows, input_profiles
            )
            checks = pricing.checks
            report["precision"] = pricing.estimate.report()
            if checkpoint_allocation is not None or checkpoint_budget is not None:
                menu = pricing.checkpoints(model)
            if checkpoint_allocation is not None:
                report["precision"]["checkpoint"] = menu.measure(checkpoint_allocation)
            if checkpoint_budget is not None:
                counts = _count_checkpoints(
                    menu, checkpoint_budget, include_prices=checkpoint_prices
                )
                counts["menu_sha256"] = _menu_sha256(pricing.targets, pricing.choices)
                report["precision"]["checkpoint_counts"] = counts
            if checks:
                report["input_profiles"] = _profile_report(
                    input_profiles, checks, profile_metric
                )
        entries = None
        if verify_weights:
            report["model_sha256"], entries = _load_weights(
                directory,
                source,
                state,
                binding_counts,
                fingerprint=True,
                expected=expected_model_sha256,
                profile_checks=checks,
            )
        folder, separator, _ = source.shards[0].name.partition("/")
        if separator:
            report["shard_generation"] = {
                "sha256": folder.removeprefix("model-shards-"),
                "verified": verify_weights,
            }
        if details:
            if entries is None:
                entries = _tensor_entries(source, state)
            report["tensors"] = _locations(source, state, entries)
        return report


def _source_options(args):
    return dict(
        expected_model_sha256=args.expect_model_sha256,
        max_template_bytes=args.max_template_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
    )


def _inspect(args):
    summary = inspect_stock_model(
        args.source,
        details=args.details,
        verify_weights=args.verify_weights,
        **_source_options(args),
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


def add_stock_inspection_command(commands):
    parser = commands.add_parser(
        "inspect-stock",
        help="Check a local decoder and estimate weight and cache bytes from headers.",
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Directory containing config.json and local Safetensors weights.",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="List logical tensors with tied names, loaded sizes and file locations.",
    )
    parser.add_argument(
        "--verify-weights",
        action="store_true",
        help="Read and verify every value and return the logical model SHA-256.",
    )
    _source_arguments(parser)
    parser.set_defaults(handler=_inspect)


def _source_arguments(parser):
    parser.add_argument(
        "--expect-model-sha256",
        help="Verify this lowercase model digest from inspect-stock --verify-weights.",
    )
    parser.add_argument(
        "--max-template-bytes",
        type=int,
        default=_TEMPLATE_LIMIT,
        help="Limit total parameter and buffer bytes of the loaded model.",
    )
    parser.add_argument(
        "--max-tensor-bytes",
        type=int,
        default=_DEFAULT_TENSOR_LIMIT,
        help="Limit total serialized tensor bytes across all weight files.",
    )
