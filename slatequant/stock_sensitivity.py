"""Rank local restoration experiments against a fixed compressed decoder."""

import json
from contextlib import nullcontext
from pathlib import Path

from ._checkpoint_output import _new_destination
from ._distribution import _DISTANCE_BYTES
from ._logit_blocks import _block_capacity
from ._restoration import _RestorationPlan
from ._restoration_selection import _OBJECTIVES, _Selection
from ._sensitivity import (
    _sensitivity_report,
    _SensitivityScorer,
    _trial_layers,
    _trial_options,
)
from ._shards import _shard_limit
from ._stock_inputs import StockInput
from ._token_records import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .causal import _evaluate_windows, _window_sizes
from .checkpoint import (
    _DEFAULT_TENSOR_LIMIT,
    _model_checkpoint_bytes,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
)
from .model_calibration import _positive_integer
from .stock_evaluation import (
    _check_reference,
    _load_score_pair,
    _score_arguments,
    _score_options,
)
from .transformers_cli import _TEMPLATE_LIMIT


def _publish_selected(
    destination, result, plan, packed, max_tensor_bytes, output_shard_bytes
):
    layout = "single" if output_shard_bytes is None else "sharded"
    winner = result["selection"]["winner"]
    if winner is None:
        return {"published": False, "format": layout}
    # Ensure the measurements can be serialized before committing any output.
    json.dumps(result, allow_nan=False)
    layers = winner["layers"]
    with plan.restore(layers) if layers else nullcontext():
        if (
            _model_checkpoint_bytes(packed, max_tensor_bytes=max_tensor_bytes)
            != winner["checkpoint_bytes"]
        ):
            raise RuntimeError("Selected checkpoint differs from its measured price")
        if output_shard_bytes is None:
            digest = save_model_checkpoint(
                destination, packed, max_tensor_bytes=max_tensor_bytes, overwrite=False
            )
        else:
            digest = save_sharded_model_checkpoint(
                destination,
                packed,
                max_tensor_bytes=max_tensor_bytes,
                max_shard_bytes=output_shard_bytes,
            )
    return {"published": True, "format": layout, "checkpoint_sha256": digest}


def analyze_stock_sensitivity(
    checkpoint,
    config,
    documents=None,
    *,
    reference,
    workload,
    context_size,
    stride=None,
    max_windows=None,
    layers=None,
    group_by="layer",
    max_trials=32,
    objective="mean_kl",
    max_model_bytes=None,
    max_checkpoint_bytes=None,
    output=None,
    output_shard_bytes=None,
    max_logit_bytes=4 << 20,
    token_split=None,
    expected_split_sha256=None,
    max_split_bytes=None,
    expected_checkpoint_sha256=None,
    expected_reference_sha256=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Measure the effect of borrowing original projections on ranking data.

    Each trial starts from the same packed checkpoint. Select canonical
    paths in a tuple to narrow the experiment. Group by layer, by decoder
    block, or evaluate the entire selection jointly. A verified split must
    include a ranking file. Plain documents are the caller's ranking data.

    Use the actual packing source as the dense reference. Unpacked tensors
    must agree exactly. Provide expected digests from the original fit to
    verify the source and the packed model independently.

    Minimize mean_kl, peak_kl, mean_tv or mean_nll subject to the limits
    on model tensors and logical checkpoint bytes. The original packed
    model competes as trial zero. Fully dense results are diagnostic only.
    If no eligible candidate exists, selection.winner is None.

    Pass output to save the chosen checkpoint in a new file. Supplying
    output_shard_bytes writes a new directory instead. max_shard_bytes
    limits the input only. Evaluate the result on held-out data later.
    """
    if reference is None:
        raise ValueError("Sensitivity analysis requires a dense reference")
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    context_size, stride = _window_sizes(context_size, stride)
    if max_windows is not None:
        max_windows = _positive_integer(max_windows, "Window limit")
    _block_capacity(max_logit_bytes, bytes_per_logit=_DISTANCE_BYTES)
    max_trials = _trial_options(group_by, layers, max_trials)
    policy = _Selection(objective, max_model_bytes, max_checkpoint_bytes)
    max_tensor_bytes = _positive_integer(
        max_tensor_bytes, "Checkpoint tensor byte limit"
    )
    destination = _new_destination(output, checkpoint, reference, token_split)
    if output_shard_bytes is not None:
        if destination is None:
            raise ValueError("Output shard size requires a checkpoint destination")
        _shard_limit(output_shard_bytes)
    inputs = StockInput(
        documents=documents,
        token_split=token_split,
        expected_split_sha256=expected_split_sha256,
        max_split_bytes=max_split_bytes,
        max_line_bytes=max_line_bytes,
        max_document_tokens=max_document_tokens,
    )
    packed, dense, geometry, pins = _load_score_pair(
        checkpoint,
        config,
        reference,
        context_size,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
        max_shard_bytes=max_shard_bytes,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_reference_sha256=expected_reference_sha256,
    )
    _check_reference(dense, packed, context_size)
    plan = _RestorationPlan(dense, packed)
    groups = _trial_layers(
        packed.config,
        plan.matches,
        group_by=group_by,
        layers=layers,
        max_trials=max_trials,
    )
    scorer = _SensitivityScorer(plan, groups, max_logit_bytes)
    with inputs.open("ranking", geometry.vocabulary) as (corpus, provenance):
        baseline = _evaluate_windows(
            dense,
            None,
            corpus,
            workload=workload,
            context_size=context_size,
            stride=stride,
            max_windows=max_windows,
            score_window=None,
            packed_model=packed,
            score_pair=scorer,
        )
    result = {
        "model_type": packed.config.model_type,
        "attention_implementation": packed.config._attn_implementation,
        "group_by": group_by,
        "max_trials": max_trials,
        **pins,
        **provenance,
        **_sensitivity_report(baseline, scorer),
    }
    result["selection"] = policy.choose(result)
    if destination is not None:
        result["output"] = _publish_selected(
            destination, result, plan, packed, max_tensor_bytes, output_shard_bytes
        )
    return result


def _analyze(args):
    report = analyze_stock_sensitivity(
        args.checkpoint,
        args.config,
        args.documents,
        **_score_options(args),
        group_by=args.group_by,
        layers=tuple(args.layer) if args.layer else None,
        max_trials=args.max_trials,
        objective=args.objective,
        max_model_bytes=args.max_model_bytes,
        max_checkpoint_bytes=args.max_checkpoint_bytes,
        output=args.output,
        output_shard_bytes=args.output_shard_bytes,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    required = args.require_eligible or args.output is not None
    return int(required and report["selection"]["winner"] is None)


def add_sensitivity_command(commands):
    parser = commands.add_parser(
        "sensitivity-stock",
        help="Measure the cost and accuracy of restoring decoder layers on ranking data.",
    )
    _score_arguments(parser, role="ranking", require_reference=True)
    choice = parser.add_argument_group("selection")
    choice.add_argument(
        "--output",
        type=Path,
        help="Publish the selected model at a new path. Return status 1 if none fits.",
    )
    choice.add_argument(
        "--output-shard-bytes",
        type=int,
        help="Write --output as a new directory with this limit per output shard.",
    )
    choice.add_argument(
        "--objective",
        choices=_OBJECTIVES,
        default="mean_kl",
        help="Minimize this ranking score, including the unchanged packed model.",
    )
    choice.add_argument(
        "--max-model-bytes",
        type=int,
        help="Inclusive limit on registered tensors.",
    )
    choice.add_argument(
        "--max-checkpoint-bytes",
        type=int,
        help="Inclusive logical file size limit.",
    )
    choice.add_argument(
        "--require-eligible",
        action="store_true",
        help="Exit with status 1 after reporting if no checkpoint fits the limits.",
    )
    parser.add_argument(
        "--layer",
        action="append",
        metavar="PATH",
        help="Packed projection to examine. Repeat to select a subset.",
    )
    parser.add_argument(
        "--group-by",
        choices=("layer", "block", "joint"),
        default="layer",
        help="Restore one projection, a block, or all selected layers per trial.",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=32,
        help="Reject requests above this many restorations (default 32).",
    )
    parser.add_argument(
        "--max-logit-bytes",
        type=int,
        default=4 << 20,
        help="Combined scoring matrix limit in bytes (minimum 24, default 4 MiB).",
    )
    parser.set_defaults(handler=_analyze)
