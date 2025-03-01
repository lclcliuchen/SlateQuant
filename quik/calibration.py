"""Fit weight clipping against the actual packed CPU projection."""

from dataclasses import dataclass
from math import isfinite

import torch

from .evaluation import _projection_output_batches
from .projection import (
    PackedProjection,
    ProjectionShape,
    _finite_float,
    _integer,
    _matching_input_rows,
    _sparsity_gram,
)


@dataclass(frozen=True)
class CalibrationResult:
    """The selected projection and output errors on the calibration rows."""

    projection: PackedProjection
    weight_clip: float
    mean_squared_error: float
    baseline_mean_squared_error: float


def _output_mse(projection, rows, weight, bias, batch_rows):
    squared_error = 0.0
    for actual, expected in _projection_output_batches(
        projection, rows, weight, bias, batch_rows
    ):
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
):
    """Select a clipping fraction by minimizing representative output MSE.

    The dense reference uses float64 arithmetic on the float32 input values
    accepted by the packed runtime. Ties favor the least aggressive clipping.
    Activation-based 2:4 selection uses the same calibration set for every
    clipping candidate.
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
    )
    gram = _sparsity_gram(shape, sparsity_selection, rows)
    options = {"residual_columns": tuple(residual_columns), "bias": bias, "gram": gram}
    best_clip = 1.0
    best = PackedProjection._pack_weight(source, shape, **options)
    reference_weight = source.double()
    reference_bias = best.bias.double() if best.bias is not None else None
    baseline = _output_mse(best, rows, reference_weight, reference_bias, batch_rows)
    best_error = baseline
    for clip in (0.875, 0.75, 0.625, 0.5):
        candidate = PackedProjection._pack_weight(
            source, shape, weight_clip=clip, **options
        )
        error = _output_mse(
            candidate, rows, reference_weight, reference_bias, batch_rows
        )
        if error < best_error:
            best, best_clip, best_error = candidate, clip, error
    if not isfinite(best_error):
        raise ValueError("No clipping candidate produced finite calibration outputs")
    return CalibrationResult(best, best_clip, best_error, baseline)
