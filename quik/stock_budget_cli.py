"""CLI support for per-projection precision menus on local decoders."""

import json
from pathlib import Path

from ._shards import _shard_limit
from ._token_records import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .checkpoint import (
    save_model_checkpoint,
    save_sharded_model_checkpoint,
)
from .checkpoint_counts import CheckpointBudget
from .model_calibration import LayerCalibrationOptions
from .profile_cli import add_profile_selection, profile_arguments
from .stock_budget import StockPrecisionPlan, estimate_stock_budget, plan_stock_budget
from .stock_calibration import _DEFAULT_SAMPLE_BYTES
from .stock_inspection import _source_arguments, _source_options, inspect_stock_model
from .text_cli import _split_arguments
from .transformers_cli import _json_file

_MENU_BYTES = 64 << 10
_ALLOCATION_BYTES = 1 << 20


def _read_menu(path):
    if path is None:
        return {
            f"w{bits}a{bits}": LayerCalibrationOptions(bits=bits, activation_bits=bits)
            for bits in (4, 8)
        }
    data = _json_file(path, _MENU_BYTES, "precision menu")
    if not isinstance(data, dict) or not data:
        raise ValueError("A precision menu must be a nonempty JSON object")
    choices = {}
    for name, options in data.items():
        if not name.strip():
            raise ValueError("A precision option needs a nonempty label")
        if options is None:
            choices[name] = None
        elif isinstance(options, dict):
            try:
                choices[name] = LayerCalibrationOptions(**options)
            except TypeError as error:
                raise ValueError(
                    f"Invalid precision choice {name!r}: {error}"
                ) from error
        else:
            raise ValueError(f"Precision choice {name!r} must be an object or null")
    return choices


def _plan_args(args):
    choices = _read_menu(args.menu)
    if args.layer:
        if len(set(args.layer)) != len(args.layer):
            raise ValueError("Each --layer path must be distinct")
        layers = dict.fromkeys(args.layer, choices)
    else:
        layers = StockPrecisionPlan(
            choices, None if args.all_blocks else tuple(args.block)
        )
    return dict(
        layers=layers,
        **profile_arguments(args),
        max_rows=args.max_rows,
        **_source_options(args),
    )


def _count_limits(args):
    limits = {
        "max_model_bytes": args.max_model_bytes,
        "max_checkpoint_bytes": args.max_checkpoint_bytes,
        "max_states": args.max_count_states,
        "max_transitions": args.max_count_transitions,
    }
    provided = {key: value for key, value in limits.items() if value is not None}
    if args.count_checkpoints or args.checkpoint_prices:
        return CheckpointBudget(**provided)
    if provided:
        raise ValueError(
            "Estimate byte and work limits require --count-checkpoints or --checkpoint-prices"
        )
    return None


def _read_allocation(path):
    if path is None:
        return None
    allocation = _json_file(path, _ALLOCATION_BYTES, "allocation")
    if not isinstance(allocation, dict) or not allocation:
        raise ValueError("An allocation must be a nonempty JSON object")
    return allocation


def _estimate(args):
    limits = _count_limits(args)
    if args.headers_only and args.expect_model_sha256 is not None:
        raise ValueError("--headers-only cannot verify --expect-model-sha256")
    allocation = _read_allocation(args.allocation)
    if (
        args.headers_only
        or args.with_source
        or allocation is not None
        or limits is not None
    ):
        if args.headers_only and args.input_profile is not None:
            raise ValueError("--headers-only cannot use --input-profile")
        options = _plan_args(args)
        plan = options.pop("layers")
        inventory = inspect_stock_model(
            args.source,
            precision_plan=plan,
            checkpoint_allocation=allocation,
            checkpoint_budget=limits,
            checkpoint_prices=args.checkpoint_prices,
            verify_weights=not args.headers_only,
            **options,
        )
        report = inventory.pop("precision")
        if allocation is not None:
            report["allocation"] = allocation
        if args.headers_only or args.with_source:
            report["source"] = inventory
    else:
        report = estimate_stock_budget(args.source, **_plan_args(args)).report()
    print(json.dumps(report, indent=2, allow_nan=False))


def _search(args):
    if (args.search == "fixed") != (args.allocation is not None):
        raise ValueError("Use --search fixed and --allocation together")
    destination = args.output
    if args.max_shard_bytes is not None:
        if destination is None:
            raise ValueError("--max-shard-bytes requires --output")
        _shard_limit(args.max_shard_bytes)
    if destination is not None:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"Checkpoint destination already exists: {destination}"
            )
        if not destination.parent.is_dir():
            raise ValueError(
                "Checkpoint destination needs an existing parent directory"
            )
    result = plan_stock_budget(
        args.source,
        args.fit,
        args.ranking,
        **_plan_args(args),
        max_model_bytes=args.max_model_bytes,
        expected_menu_sha256=args.expect_menu_sha256,
        workload=args.workload,
        context_size=args.context_size,
        stride=args.stride,
        held_out_documents=args.held_out,
        token_split=args.token_split,
        expected_split_sha256=args.expect_split_sha256,
        max_split_bytes=args.max_split_bytes,
        max_held_out_mse=args.max_held_out_mse,
        max_windows=args.max_windows,
        max_trials=args.max_trials,
        search=args.search,
        fixed_allocation=_read_allocation(args.allocation),
        ranking_metric=args.ranking_metric,
        frontier_limit=args.frontier_limit,
        max_checkpoint_bytes=args.max_checkpoint_bytes,
        require_checkpoint=destination is not None,
        seed=args.seed,
        max_sample_bytes=args.max_sample_bytes,
        max_line_bytes=args.max_line_bytes,
        max_document_tokens=args.max_document_tokens,
    )
    report = result.report()
    accepted = result.plan.status == "selected"
    if destination is not None:
        report["checkpoint"] = {
            "format": "single" if args.max_shard_bytes is None else "sharded",
            "published": accepted,
        }
    # Verify all metrics can be represented before publishing a file.
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if destination is not None and accepted:
        if args.max_shard_bytes is None:
            identity = save_model_checkpoint(
                destination,
                result.plan.model,
                max_tensor_bytes=args.max_tensor_bytes,
                overwrite=False,
            )
        else:
            identity = save_sharded_model_checkpoint(
                destination,
                result.plan.model,
                max_tensor_bytes=args.max_tensor_bytes,
                max_shard_bytes=args.max_shard_bytes,
            )
        report["checkpoint_sha256"] = identity
        encoded = json.dumps(report, indent=2, allow_nan=False)
    print(encoded)
    return 0 if accepted else 1


def _menu_arguments(parser):
    parser.add_argument("source", type=Path, help="Local Safetensors model directory.")
    add_profile_selection(parser)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--layer",
        action="append",
        help="Backbone projection path. Repeat for more layers.",
    )
    selection.add_argument(
        "--block",
        type=int,
        action="append",
        help="Decoder block index. Repeat for more blocks.",
    )
    selection.add_argument(
        "--all-blocks", action="store_true", help="Select every decoder block."
    )
    parser.add_argument(
        "--menu",
        type=Path,
        help="JSON object mapping labels to packing options or null for dense. Defaults to W4A4 and W8A8.",
    )
    parser.add_argument(
        "--max-rows", type=int, default=128, help="Activation reservoir rows per layer."
    )
    _source_arguments(parser)


def add_stock_budget_commands(commands):
    estimate = commands.add_parser(
        "estimate-stock",
        help="Price a precision menu without reading calibration examples.",
    )
    _menu_arguments(estimate)
    estimate.add_argument(
        "--allocation",
        type=Path,
        help="Include checkpoint bytes for a JSON object mapping layer paths to menu labels.",
    )
    counts = estimate.add_argument_group("Exact checkpoint counts")
    counts.add_argument(
        "--count-checkpoints",
        action="store_true",
        help="Count packed assignments that fit all byte limits, without fitting.",
    )
    counts.add_argument(
        "--checkpoint-prices",
        action="store_true",
        help="Count assignments and list the multiplicity of each tensor and file price.",
    )
    counts.add_argument(
        "--max-model-bytes", type=int, help="Inclusive tensor limit for counting."
    )
    counts.add_argument(
        "--max-checkpoint-bytes",
        type=int,
        help="Inclusive logical file limit for counting.",
    )
    counts.add_argument(
        "--max-count-states",
        type=int,
        help=f"Maximum distinct states per layer (default {CheckpointBudget.max_states}).",
    )
    counts.add_argument(
        "--max-count-transitions",
        type=int,
        help=f"Maximum transitions in the count (default {CheckpointBudget.max_transitions}).",
    )
    source = estimate.add_mutually_exclusive_group()
    source.add_argument(
        "--headers-only",
        action="store_true",
        help="Include the source inventory and skip tensor payload verification.",
    )
    source.add_argument(
        "--with-source",
        action="store_true",
        help="Include the verified source inventory and full model SHA-256.",
    )
    estimate.set_defaults(handler=_estimate)

    search = commands.add_parser(
        "budget-stock",
        help="Rank local decoder precision assignments under a byte budget.",
    )
    _menu_arguments(search)
    search.add_argument(
        "--expect-menu-sha256",
        help="Require the layer bindings and fitting options recorded by --count-checkpoints.",
    )
    search.add_argument(
        "--output",
        type=Path,
        help="Create a packed checkpoint only when the allocation passes every gate.",
    )
    search.add_argument(
        "--max-shard-bytes",
        type=int,
        help="Write a new directory of bounded shards. The checkpoint cap excludes the shard index.",
    )
    search.add_argument(
        "fit", type=Path, nargs="?", help="JSONL documents for activation calibration."
    )
    search.add_argument(
        "ranking",
        type=Path,
        nargs="?",
        help="Separate JSONL documents for scoring assignments.",
    )
    _split_arguments(
        search, "Read a verified three-way split instead of independent paths."
    )
    search.add_argument(
        "--held-out",
        type=Path,
        help="Independent JSONL documents used only after selection.",
    )
    search.add_argument(
        "--max-held-out-mse",
        type=float,
        help="Reject a selection above this held-out logit MSE.",
    )
    search.add_argument(
        "--max-model-bytes",
        type=int,
        required=True,
        help="Logical tensor budget for the complete decoder.",
    )
    search.add_argument(
        "--max-checkpoint-bytes",
        type=int,
        help="Require a packed allocation that fits this file size.",
    )
    search.add_argument("--context-size", type=int, required=True)
    search.add_argument(
        "--stride",
        type=int,
        help="New tokens per window after the first scoring window.",
    )
    search.add_argument("--workload", required=True)
    search.add_argument(
        "--max-windows",
        type=int,
        default=16,
        help="Window limit per input file, including prompt-only windows.",
    )
    search.add_argument(
        "--search",
        choices=("pareto", "joint", "checkpoint", "fixed"),
        default="pareto",
        help="Use checkpoint to prune oversize files or fixed to fit just one allocation.",
    )
    search.add_argument(
        "--allocation",
        type=Path,
        help="With --search fixed, supply one JSON menu label per selected layer.",
    )
    search.add_argument(
        "--ranking-metric", choices=("mse", "logit_kl"), default="logit_kl"
    )
    search.add_argument("--max-trials", type=int, default=8)
    search.add_argument("--frontier-limit", type=int, default=512)
    search.add_argument("--seed", type=int, default=0)
    search.add_argument("--max-sample-bytes", type=int, default=_DEFAULT_SAMPLE_BYTES)
    search.add_argument("--max-line-bytes", type=int, default=_DEFAULT_LINE_BYTES)
    search.add_argument(
        "--max-document-tokens", type=int, default=_DEFAULT_DOCUMENT_TOKENS
    )
    search.set_defaults(handler=_search)
