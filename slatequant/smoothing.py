"""Activation-aware diagonal scaling for calibrated packed CPU projections."""

import json
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .archive import (
    _read_array,
    _unique_object,
    atomic_output,
    load_bundle,
    save_bundle,
)
from .calibration import calibrate_projection
from .evaluation import _tolerance
from .model import LinearBinding
from .model_calibration import (
    LayerCalibrationOptions,
    _packing_options,
    _positive_integer,
)
from .projection import (
    PackedProjection,
    _finite_float,
    _matching_input_rows,
    rank_residual_columns,
)

_FACTOR_LIMIT = 256.0
_DEFAULT_FACTOR = 64.0
_SCHEMA = "slatequant-smoothed/1"
_PACKED_ENTRY = "projection.sqpack"
_FACTORS_ENTRY = "input_factors.bin"
_MANIFEST_ENTRY = "manifest.json"
_MAX_MANIFEST_BYTES = 4096


def _in_range(value, lower, upper, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not lower <= value <= upper
    ):
        raise ValueError(f"{name} must be a real number in [{lower}, {upper}]")
    return float(value)


def _fitting_rows(weight, inputs):
    source = _finite_float(weight, "Weight")
    return source, _matching_input_rows(source, inputs, "Fit")


def _absolute_extrema(values):
    absolute = values.abs()
    peak = absolute.amax(0).double()
    floor = absolute.masked_fill_(absolute == 0, torch.inf).amin(0).double()
    return peak, floor


@dataclass(frozen=True)
class _SmoothingStatistics:
    activation_peak: torch.Tensor
    activation_minimum: torch.Tensor
    weight_peak: torch.Tensor
    weight_minimum: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor


def _statistics(source, rows, max_factor):
    a_peak, a_min = _absolute_extrema(rows)
    w_peak, w_min = _absolute_extrema(source)
    return _smoothing_statistics(a_peak, a_min, w_peak, w_min, max_factor)


def _smoothing_statistics(
    a_peak, a_min, w_peak, w_min, max_factor, *, divisor_peak=None
):
    """Bound scaled numerator and denominator operands to the FP32 range."""
    fp32 = torch.finfo(torch.float32)
    smallest = fp32.tiny * fp32.eps
    largest = a_peak if divisor_peak is None else torch.maximum(a_peak, divisor_peak)
    lower = torch.maximum(largest / fp32.max, smallest / w_min).clamp_min(
        1 / max_factor
    )
    upper = torch.minimum(fp32.max / w_peak, a_min / smallest).clamp_max(max_factor)
    return _SmoothingStatistics(a_peak, a_min, w_peak, w_min, lower, upper)


def _factors(statistics, alpha):
    a_peak, a_min = statistics.activation_peak, statistics.activation_minimum
    w_peak, w_min = statistics.weight_peak, statistics.weight_minimum
    lower, upper = statistics.lower, statistics.upper
    live = (a_peak > 0) & (w_peak > 0)
    factors = torch.ones_like(a_peak, dtype=torch.float32)
    proposed = (alpha * a_peak[live].log() - (1 - alpha) * w_peak[live].log()).exp()
    factors[live] = proposed.clamp(min=lower[live], max=upper[live]).float()
    outside = (factors.double() < lower) | (factors.double() > upper)
    factors = torch.where(
        outside, torch.nextafter(factors, torch.ones_like(factors)), factors
    )
    actual = factors.double()
    # FP32 rounding at a bound may move a stored factor outside the safe interval.
    invalid = (
        ~(a_peak / actual).float().isfinite() | ~(w_peak * actual).float().isfinite()
    )
    invalid |= (a_min / actual).float().eq(0) | (w_min * actual).float().eq(0)
    return factors.masked_fill(invalid, 1.0)


@torch.no_grad()
def smoothing_factors(weight, fit_inputs, *, alpha=0.5, max_factor=_DEFAULT_FACTOR):
    """Derive finite per-input FP32 factors from representative activation and weight peaks."""
    alpha = _in_range(alpha, 0.0, 1.0, "Smoothing alpha")
    ceiling = _in_range(max_factor, 1.0, _FACTOR_LIMIT, "Maximum smoothing factor")
    source, rows = _fitting_rows(weight, fit_inputs)
    return _factors(_statistics(source, rows, ceiling), alpha)


def _validated_factors(factors, inputs):
    values = _finite_float(factors, "Input smoothing factors")
    if values.shape != (inputs,):
        raise ValueError("Input smoothing factors must match the packed input width")
    if ((values < 1 / _FACTOR_LIMIT) | (values > _FACTOR_LIMIT)).any():
        raise ValueError("Input smoothing factors are outside [1/256, 256]")
    return values


def _rescale(source, factors, *, folding):
    wide = source.to(dtype=torch.float64, copy=True)
    factors = factors.double()
    if folding:
        wide.mul_(factors)
    else:
        wide.div_(factors)
    result = wide.float()
    label = "Folded weights" if folding else "Smoothed activations"
    if not torch.isfinite(result).all():
        raise ValueError(f"{label} exceed the finite float32 range")
    if (source.ne(0) & result.eq(0)).any():
        raise ValueError(f"{label} underflowed nonzero values in float32")
    return result


class SmoothedProjection(nn.Module):
    """Divide input channels by stored factors before running folded packed weights."""

    def __init__(self, projection, factors):
        super().__init__()
        if not isinstance(projection, PackedProjection):
            raise TypeError("Expected a PackedProjection for diagonal smoothing")
        if projection.codes.device.type != "cpu":
            raise ValueError("SmoothedProjection requires a CPU packed projection")
        self.projection = projection
        self.register_buffer(
            "factors", _validated_factors(factors, projection.shape.inputs).clone()
        )

    @torch.no_grad()
    def forward(self, activations=None, *, input=None):
        if activations is not None and input is not None:
            raise TypeError("Provide either activations or input")
        source = _finite_float(
            input if activations is None else activations, "Activations"
        )
        inputs = self.projection.shape.inputs
        if source.ndim < 1 or source.shape[-1] != inputs:
            raise ValueError(f"Activations must have a trailing width of {inputs}")
        factors = _validated_factors(self.factors, inputs)
        return self.projection(_rescale(source, factors, folding=False))


@dataclass(frozen=True)
class SmoothingTrial:
    alpha: float | None
    selection_mean_squared_error: float | None
    minimum_factor: float
    maximum_factor: float
    failure: str | None = None


@dataclass(frozen=True)
class SmoothingCalibrationResult:
    projection: SmoothedProjection
    unsmoothed_projection: PackedProjection
    alpha: float | None
    selection_mean_squared_error: float
    unsmoothed_mean_squared_error: float
    trials: tuple[SmoothingTrial, ...]


def _bias_tensor(bias, outputs):
    if bias is None:
        return None
    values = _finite_float(bias, "Bias")
    if values.shape != (outputs,):
        raise ValueError("Bias must have one value per projection output")
    return values


def _output_pairs(projection, rows, source, bias, batch_rows):
    weights = source.double()
    offset = bias.double() if bias is not None else None
    for start in range(0, len(rows), batch_rows):
        batch = rows[start : start + batch_rows]
        actual = projection(batch).double()
        if not torch.isfinite(actual).all():
            raise ValueError("Projection produced non-finite outputs")
        yield actual, F.linear(batch.double(), weights, offset)


def _measure(projection, rows, source, bias, batch_rows):
    loss = 0.0
    for actual, expected in _output_pairs(projection, rows, source, bias, batch_rows):
        loss += (actual - expected).square().sum().item()
    mean = loss / (len(rows) * source.shape[0])
    if not isfinite(mean):
        raise ValueError("Smoothing selection error exceeds the finite float64 range")
    return mean


def _alpha_choices(alphas):
    choices = []
    for alpha in alphas:
        if len(choices) >= 8:
            raise ValueError("Smoothing accepts at most eight alpha choices")
        choices.append(_in_range(alpha, 0.0, 1.0, "Smoothing alpha"))
    if not choices or len(set(choices)) != len(choices):
        raise ValueError("Smoothing requires nonempty, unique alpha choices")
    return sorted(choices)


@torch.no_grad()
def calibrate_smoothed_projection(
    weight,
    fit_inputs,
    selection_inputs,
    *,
    options=None,
    alphas=(0.25, 0.5, 0.75),
    max_factor=_DEFAULT_FACTOR,
    residual_columns=(),
    bias=None,
    batch_rows=256,
):
    """Fit scale and quantization candidates on one split and select on another."""
    if fit_inputs is selection_inputs:
        raise ValueError("Smoothing needs separate fitting and selection inputs")
    source, fit = _fitting_rows(weight, fit_inputs)
    selection = _matching_input_rows(source, selection_inputs, "Selection")
    alpha_values = _alpha_choices(alphas)
    ceiling = _in_range(max_factor, 1.0, _FACTOR_LIMIT, "Maximum smoothing factor")
    batch_rows = _positive_integer(batch_rows, "Smoothing batch size")
    bias = _bias_tensor(bias, source.shape[0])
    shape = LinearBinding(
        "projection",
        ("projection",),
        source.shape[1],
        source.shape[0],
        bias is not None,
    )
    auto, packing = _packing_options(
        shape, LayerCalibrationOptions() if options is None else options
    )
    residual = tuple(residual_columns)
    fixed = packing.pop("residual_columns", ())
    if residual and auto:
        raise ValueError(
            "Choose explicit residual columns or automatic residual selection"
        )
    if fixed:
        residual = fixed
    elif auto:
        residual = rank_residual_columns(
            source, fit, auto, method=packing["residual_selection"]
        )
    packing.update(bias=bias, batch_rows=batch_rows, residual_columns=residual)
    identity = calibrate_projection(source, fit, **packing).projection
    baseline = _measure(identity, selection, source, bias, batch_rows)
    selected = SmoothedProjection(
        identity, torch.ones(source.shape[1], dtype=torch.float32)
    )
    best_alpha = None
    best = baseline
    trials = [SmoothingTrial(None, baseline, 1.0, 1.0)]
    statistics = _statistics(source, fit, ceiling)
    for alpha in alpha_values:
        factors = _factors(statistics, alpha)
        factors[identity.residual_columns] = 1.0
        minimum, maximum = factors.amin().item(), factors.amax().item()
        try:
            folded_weight = _rescale(source, factors, folding=True)
            folded_inputs = _rescale(fit, factors, folding=False)
            packed = calibrate_projection(
                folded_weight, folded_inputs, **packing
            ).projection
            candidate = SmoothedProjection(packed, factors)
            score = _measure(candidate, selection, source, bias, batch_rows)
        except ValueError as error:
            trials.append(SmoothingTrial(alpha, None, minimum, maximum, str(error)))
            continue
        trials.append(SmoothingTrial(alpha, score, minimum, maximum))
        if score < best:
            selected, best_alpha, best = candidate, alpha, score
    return SmoothingCalibrationResult(
        selected, identity, best_alpha, best, baseline, tuple(trials)
    )


@torch.no_grad()
def evaluate_smoothed_projection(
    projection,
    weight,
    inputs,
    *,
    workload,
    bias=None,
    atol=0.0,
    rtol=0.0,
    batch_rows=256,
):
    """Measure held-out outputs against the unscaled dense weight and inputs."""
    if not isinstance(projection, SmoothedProjection):
        raise TypeError("Expected a SmoothedProjection")
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    source = _finite_float(weight, "Reference weight")
    shape = projection.projection.shape
    if source.shape != (shape.outputs, shape.inputs):
        raise ValueError("Reference weight must match the smoothed projection shape")
    rows = _matching_input_rows(source, inputs, "Evaluation")
    bias = _bias_tensor(
        projection.projection.bias if bias is None else bias, shape.outputs
    )
    atol = _tolerance(atol, "Absolute tolerance")
    rtol = _tolerance(rtol, "Relative tolerance")
    batch_rows = _positive_integer(batch_rows, "Evaluation batch size")
    absolute = squared = maximum = reference_norm = 0.0
    violations = 0
    for actual, expected in _output_pairs(projection, rows, source, bias, batch_rows):
        difference = (actual - expected).abs()
        absolute += difference.sum().item()
        squared += difference.square().sum().item()
        maximum = max(maximum, difference.amax().item())
        reference_norm += expected.square().sum().item()
        violations += int((difference > atol + rtol * expected.abs()).sum().item())
    if not all(
        isfinite(value) for value in (absolute, squared, reference_norm, maximum)
    ):
        raise ValueError("Smoothing errors exceed the finite float64 range")
    count = len(rows) * shape.outputs
    return {
        "workload": workload,
        "input_rows": len(rows),
        "output_values": count,
        "factor_bytes": projection.factors.numel() * projection.factors.element_size(),
        "error": {
            "mean_absolute_error": absolute / count,
            "mean_squared_error": squared / count,
            "max_absolute_error": maximum,
            "relative_l2_error": sqrt(squared) / sqrt(reference_norm)
            if reference_norm
            else None,
            "tolerance": {"atol": atol, "rtol": rtol},
            "violations": violations,
            "within_tolerance": violations == 0,
        },
    }


def save_smoothed_projection(path, layer):
    """Atomically save factors and one unmodified native packed bundle."""
    if not isinstance(layer, SmoothedProjection):
        raise TypeError("Expected a SmoothedProjection")
    inputs = layer.projection.shape.inputs
    factors = _validated_factors(layer.factors, inputs)
    metadata = json.dumps({"schema": _SCHEMA, "inputs": inputs, "factor_dtype": "<f4"})
    with TemporaryDirectory(prefix="slatequant-smoothing-") as scratch:
        nested = Path(scratch) / _PACKED_ENTRY
        save_bundle(nested, {"projection": layer.projection})
        with (
            atomic_output(path) as stream,
            ZipFile(stream, "w", compression=ZIP_STORED) as storage,
        ):
            storage.writestr(_MANIFEST_ENTRY, metadata)
            storage.writestr(
                _FACTORS_ENTRY, factors.numpy().astype("<f4", copy=False).tobytes()
            )
            storage.write(nested, _PACKED_ENTRY)


def load_smoothed_projection(path):
    """Reload validated factors and packed weights without fitting inputs."""
    expected = {_MANIFEST_ENTRY, _FACTORS_ENTRY, _PACKED_ENTRY}
    with (
        ZipFile(path, "r") as storage,
        TemporaryDirectory(prefix="slatequant-smoothing-") as scratch,
    ):
        names = storage.namelist()
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError(
                "Smoothing archive requires unique manifest, factors, and packed bundle entries"
            )
        if any(entry.compress_type != ZIP_STORED for entry in storage.infolist()):
            raise ValueError("Smoothing archive entries must use uncompressed storage")
        if storage.getinfo(_MANIFEST_ENTRY).file_size > _MAX_MANIFEST_BYTES:
            raise ValueError("Smoothing manifest exceeds the supported size")
        manifest = json.loads(
            storage.read(_MANIFEST_ENTRY), object_pairs_hook=_unique_object
        )
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema", "inputs", "factor_dtype"}
            or manifest["schema"] != _SCHEMA
            or manifest["factor_dtype"] != "<f4"
        ):
            raise ValueError("Unsupported smoothing archive schema")
        inputs = _positive_integer(manifest["inputs"], "Smoothing input width")
        if storage.getinfo(_FACTORS_ENTRY).file_size != 4 * inputs:
            raise ValueError(
                "Smoothing factor payload does not match the declared input width"
            )
        nested = Path(scratch) / _PACKED_ENTRY
        with storage.open(_PACKED_ENTRY) as raw, nested.open("wb") as sink:
            copyfileobj(raw, sink)
        with ZipFile(nested, "r") as bundle:
            if any(entry.compress_type != ZIP_STORED for entry in bundle.infolist()):
                raise ValueError("Nested packed entries must use uncompressed storage")
        projections = load_bundle(nested)
        if (
            set(projections) != {"projection"}
            or projections["projection"].shape.inputs != inputs
        ):
            raise ValueError(
                "Smoothing metadata does not match the native packed projection"
            )
        factors = _read_array(storage, _FACTORS_ENTRY, np.dtype("<f4"), (inputs,))
        return SmoothedProjection(projections["projection"], factors)
