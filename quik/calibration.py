"""Fit weight clipping against the actual packed CPU projection."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch.nn import functional as F

from ._gptq import (
    _DEFAULT_BLOCK_SIZE,
    _DEFAULT_DAMPING,
    _gptq_projection,
    _weight_method_options,
)
from ._sparsegpt import _sparsegpt_projection
from .evaluation import _projection_output_batches
from .projection import (
    PackedProjection,
    ProjectionShape,
    _finite_float,
    _integer,
    _matching_input_rows,
    _residual_count,
    _sparsity_gram,
    rank_residual_columns,
)

_SCORE_CACHE_BYTES = 8 << 20
_SCORE_CACHE_BATCHES = 128


@dataclass(frozen=True)
class CalibrationResult:
    """The selected projection and output errors on the calibration rows."""

    projection: PackedProjection
    weight_clip: float
    mean_squared_error: float
    baseline_mean_squared_error: float
    weight_method: str = "clip"
    clip_mean_squared_error: float | None = None
    gptq_mean_squared_error: float | None = None
    sparsegpt_mean_squared_error: float | None = None


def _prepared_scoring_batches(projection, rows, weight, bias, batch_rows):
    geometry = projection.shape
    codes = (geometry.stored_width * geometry.activation_bits + 7) // 8
    metadata = (
        1
        + (geometry.activation_mode != "symmetric")
        + (geometry.activation_mode == "min-offset")
    )
    row_bytes = (
        geometry.groups * (codes + 4 * metadata)
        + 4 * projection.residual_columns.numel()
        + 8 * geometry.outputs
    )
    batch_count = (len(rows) + batch_rows - 1) // batch_rows
    if len(rows) * row_bytes > _SCORE_CACHE_BYTES or batch_count > _SCORE_CACHE_BATCHES:
        return None
    return tuple(
        (projection.prepare_activations(batch), F.linear(batch.double(), weight, bias))
        for batch in rows.split(batch_rows)
    )


def _output_mse(projection, rows, weight, bias, batch_rows, *, prepared_batches=None):
    squared_error = 0.0
    batches = (
        _projection_output_batches(projection, rows, weight, bias, batch_rows)
        if prepared_batches is None
        else (
            (projection(inputs).double(), expected)
            for inputs, expected in prepared_batches
        )
    )
    for actual, expected in batches:
        squared_error += (actual - expected).square().sum().item()
    return squared_error / (len(rows) * weight.shape[0])


@torch.no_grad()
def calibrate_projection(
    weight,
    calibration,
    *,
    bits=4,
    group_size=128,
    residual_columns=(),
    bias=None,
    batch_rows=256,
    sparsity="dense",
    sparsity_selection="magnitude",
    activation_mode="symmetric",
    activation_dtype=None,
    activation_bits=None,
    weight_method="clip",
    gptq_block_size=_DEFAULT_BLOCK_SIZE,
    gptq_damping=_DEFAULT_DAMPING,
    keep=0,
    keep_fraction=0.0,
    residual_selection="weighted-peak",
):
    """Fit a packed projection by minimizing representative output MSE.

    The dense reference uses float64 arithmetic on the float32 input values
    accepted by the packed runtime. Ties favor the least aggressive clipping.
    Activation-based 2:4 selection uses the same calibration set for every
    clipping candidate. Optional GPTQ feedback refits dense integer codes, and
    SparseGPT refits both the physical 2:4 masks and codes. Feedback uses the
    selected clip lattice and is kept when it improves calibration error.
    A retention count or fraction selects floating columns from fit inputs.
    """
    source = _finite_float(weight, "Weight")
    rows = _matching_input_rows(source, calibration, "Calibration")
    batch_rows = _integer(batch_rows, "Calibration batch size")
    if batch_rows < 1:
        raise ValueError("Calibration batch size must be positive")
    shape = ProjectionShape(
        source.shape[1],
        source.shape[0],
        bits,
        group_size,
        sparsity,
        activation_mode,
        activation_dtype,
        activation_bits,
    )
    gptq_block_size, gptq_damping = _weight_method_options(
        weight_method,
        gptq_block_size,
        gptq_damping,
        shape.sparsity,
    )
    count = _residual_count(shape.inputs, keep, keep_fraction, residual_selection)
    residual_columns = tuple(residual_columns)
    if count:
        if residual_columns:
            raise ValueError(
                "Choose explicit residual columns or automatic residual selection"
            )
        residual_columns = rank_residual_columns(
            source, rows, count, method=residual_selection
        )
    gram = _sparsity_gram(shape, sparsity_selection, rows)
    options = {"residual_columns": residual_columns, "bias": bias, "gram": gram}
    best_clip = 1.0
    best = PackedProjection._pack_weight(source, shape, **options)
    options.update(sparse_masks=best.masks, gram=None)
    reference_weight = source.double()
    reference_bias = best.bias.double() if best.bias is not None else None
    reference = (rows, reference_weight, reference_bias, batch_rows)
    prepared_batches = _prepared_scoring_batches(best, *reference)
    baseline = _output_mse(best, *reference, prepared_batches=prepared_batches)
    best_error = baseline
    for clip in (0.875, 0.75, 0.625, 0.5):
        candidate = PackedProjection._pack_weight(
            source, shape, weight_clip=clip, **options
        )
        error = _output_mse(candidate, *reference, prepared_batches=prepared_batches)
        if error < best_error:
            best, best_clip, best_error = candidate, clip, error
    if not isfinite(best_error):
        raise ValueError("No clipping candidate produced finite calibration outputs")
    clip_mse = best_error
    feedback_mse = None
    selected_method = "clip"
    feedback = {"gptq": _gptq_projection, "sparsegpt": _sparsegpt_projection}.get(
        weight_method
    )
    if feedback is not None:
        candidate = feedback(
            source,
            rows,
            best,
            block_size=gptq_block_size,
            damping=gptq_damping,
            batch_rows=batch_rows,
        )
        candidate_mse = _output_mse(
            candidate, *reference, prepared_batches=prepared_batches
        )
        if isfinite(candidate_mse):
            feedback_mse = candidate_mse
            if candidate_mse < best_error:
                best, best_error, selected_method = (
                    candidate,
                    candidate_mse,
                    weight_method,
                )
    return CalibrationResult(
        best,
        best_clip,
        best_error,
        baseline,
        selected_method,
        clip_mse,
        feedback_mse if weight_method == "gptq" else None,
        feedback_mse if weight_method == "sparsegpt" else None,
    )
