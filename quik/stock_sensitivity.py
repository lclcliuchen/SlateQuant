"""Rank local restoration experiments against a fixed compressed decoder."""

from ._distribution import _DISTANCE_BYTES
from ._logit_blocks import _block_capacity
from ._restoration import _RestorationPlan
from ._sensitivity import (
    _sensitivity_report,
    _SensitivityScorer,
    _trial_layers,
    _trial_options,
)
from ._stock_inputs import StockInput
from ._token_records import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .causal import _evaluate_windows, _window_sizes
from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .model_calibration import _positive_integer
from .stock_evaluation import _check_reference, _load_score_pair
from .transformers_cli import _TEMPLATE_LIMIT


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
    return {
        "model_type": packed.config.model_type,
        "attention_implementation": packed.config._attn_implementation,
        "group_by": group_by,
        "max_trials": max_trials,
        **pins,
        **provenance,
        **_sensitivity_report(baseline, scorer),
    }
