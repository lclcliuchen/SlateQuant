"""Numerical and payload measurements for a named inference workload."""

from dataclasses import asdict
from math import isfinite, sqrt
from numbers import Real
from sys import float_info

import torch
from torch.nn import functional as F

from .projection import PackedProjection, _finite_float, _integer, _matching_input_rows

_TOLERANCE_MULTIPLIERS = (0.25, 0.5, 1.0, 2.0)
_DIAGNOSTIC_QUANTILES = ((0.5, "p50"), (0.9, "p90"), (0.95, "p95"), (0.99, "p99"))
_DIAGNOSTIC_WORST = 5


def _quantiles(values):
    return {
        name: float(torch.quantile(values, quantile).item())
        for quantile, name in _DIAGNOSTIC_QUANTILES
    }


def _error_diagnostics(row_maxima, output_sums, output_maxima, row_count):
    rows = torch.cat(row_maxima)
    outputs = output_sums / row_count
    row_order = torch.argsort(rows, descending=True, stable=True)[:_DIAGNOSTIC_WORST]
    output_order = torch.argsort(outputs, descending=True, stable=True)[
        :_DIAGNOSTIC_WORST
    ]
    return {
        "row_max_absolute_error_quantiles": _quantiles(rows),
        "output_mean_absolute_error_quantiles": _quantiles(outputs),
        "worst_rows": [
            {"row": int(index), "max_absolute_error": float(rows[index])}
            for index in row_order
        ],
        "worst_outputs": [
            {
                "output": int(index),
                "mean_absolute_error": float(outputs[index]),
                "max_absolute_error": float(output_maxima[index]),
            }
            for index in output_order
        ],
    }


class _LogitMetrics:
    def __init__(self):
        self.rows = self.agreements = 0
        self.kl = 0.0

    def update(self, dense, actual):
        if dense.ndim < 1 or dense.shape[-1] < 2:
            raise ValueError("Logit ranking requires at least two classes per row")
        expected_log_probabilities = dense.log_softmax(-1)
        actual_log_probabilities = actual.log_softmax(-1)
        divergence = F.kl_div(
            actual_log_probabilities,
            expected_log_probabilities,
            reduction="none",
            log_target=True,
        )
        self.kl += divergence.sum(-1).clamp_min_(0.0).sum().item()
        self.agreements += (dense.argmax(-1) == actual.argmax(-1)).sum().item()
        self.rows += dense.numel() // dense.shape[-1]

    def report(self):
        if not self.rows or not isfinite(self.kl):
            raise ValueError("Logit metrics require finite KL over at least one row")
        return {
            "rows": self.rows,
            "mean_kl_divergence": self.kl / self.rows,
            "top1_agreement": self.agreements / self.rows,
        }


def _projection_output_batches(projection, rows, weight, bias, batch_rows, **options):
    device = projection.codes.device
    for start in range(0, len(rows), batch_rows):
        batch = rows[start : start + batch_rows]
        actual = projection(batch.to(device), **options).to(
            device=weight.device, dtype=torch.float64
        )
        yield actual, F.linear(batch.double(), weight, bias)


def _tolerance(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not 0 <= value <= float_info.max
    ):
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def _payload_bytes(tensor):
    return tensor.numel() * tensor.element_size() if tensor is not None else 0


def _storage_report(projection, weight, bias):
    fields = {
        "codes": _payload_bytes(projection.codes),
        "scales": _payload_bytes(projection.scales),
        "residual_indices": _payload_bytes(projection.residual_columns),
        "residual_weights": _payload_bytes(projection.residual_weight),
        "bias": _payload_bytes(projection.bias),
    }
    if projection.masks is not None:
        fields["masks"] = _payload_bytes(projection.masks)
    packed = sum(fields.values())
    dense = _payload_bytes(weight) + _payload_bytes(bias)
    return {
        "packed_payload_bytes": packed,
        "packed_breakdown_bytes": fields,
        "dense_float32_payload_bytes": dense,
        "packed_to_dense_ratio": packed / dense,
    }


def _reference_inputs(projection, weight, inputs, workload, bias):
    if not isinstance(projection, PackedProjection):
        raise TypeError("Expected a PackedProjection")
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    weight = _finite_float(weight, "Reference weight")
    if weight.shape != (projection.shape.outputs, projection.shape.inputs):
        raise ValueError(
            "Reference weight must match the projection's [outputs, inputs] shape"
        )
    rows = _matching_input_rows(weight, inputs, "Evaluation")
    if bias is None and projection.bias is not None:
        bias = projection.bias.detach().cpu()
    if bias is not None:
        bias = _finite_float(bias, "Reference bias")
        if bias.shape != (projection.shape.outputs,):
            raise ValueError(
                "Reference bias must contain one value per projection output"
            )
    return weight, rows, bias


def _kernel_options(device, **requested):
    for name, flag in requested.items():
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be a boolean")
        if flag and device.type != "cuda":
            raise ValueError(f"{name} requires a CUDA projection")
    return {key: True for key, flag in requested.items() if flag}


@torch.no_grad()
def evaluate_projection(
    projection,
    weight,
    inputs,
    *,
    workload,
    bias=None,
    atol=0.0,
    rtol=0.0,
    batch_rows=256,
    diagnostics=False,
    fuse_cuda_epilogue=False,
    cuda_tiled=False,
    cuda_mma=False,
    cuda_quantize=False,
):
    """Compare the selected inference path with a dense CPU float64 projection.

    Both paths use float32 input values. When bias is omitted, the reference
    uses the bias stored in the projection. Errors are measured over every
    output element, and payload bytes exclude bundle metadata. CUDA options
    are requests, and ineligible shapes retain their regular fallbacks.
    Enabling diagnostics adds per-row and per-output error summaries: quantiles
    of each row's maximum error and each output's mean error, plus the five
    worst rows and outputs.
    """
    if not isinstance(diagnostics, bool):
        raise TypeError("diagnostics must be a boolean")
    weight, rows, bias = _reference_inputs(projection, weight, inputs, workload, bias)
    options = _kernel_options(
        projection.codes.device,
        fuse_cuda_epilogue=fuse_cuda_epilogue,
        cuda_tiled=cuda_tiled,
        cuda_mma=cuda_mma,
        cuda_quantize=cuda_quantize,
    )
    batch_rows = _integer(batch_rows, "Evaluation batch size")
    if batch_rows < 1:
        raise ValueError("Evaluation batch size must be positive")
    atol = _tolerance(atol, "Absolute tolerance")
    rtol = _tolerance(rtol, "Relative tolerance")
    storage = _storage_report(projection, weight, bias)
    reference_bias = bias.double() if bias is not None else None
    count = len(rows) * projection.shape.outputs
    absolute_sum = squared_sum = reference_squared_sum = maximum = 0.0
    cumulative = [0] * len(_TOLERANCE_MULTIPLIERS)
    zero_tolerance = atol == 0.0 and rtol == 0.0
    row_maxima = [] if diagnostics else None
    output_sums = output_maxima = None

    for actual, expected in _projection_output_batches(
        projection, rows, weight.double(), reference_bias, batch_rows, **options
    ):
        if not torch.isfinite(actual).all():
            raise ValueError("Packed projection produced non-finite output")
        error = (actual - expected).abs()
        absolute_sum += error.sum().item()
        squared_sum += error.square().sum().item()
        reference_squared_sum += expected.square().sum().item()
        maximum = max(maximum, error.amax().item())
        if zero_tolerance:
            exact = (error == 0).sum().item()
            for index in range(len(_TOLERANCE_MULTIPLIERS)):
                cumulative[index] += exact
        else:
            threshold = atol + rtol * expected.abs()
            for index, multiplier in enumerate(_TOLERANCE_MULTIPLIERS):
                cumulative[index] += (error <= threshold * multiplier).sum().item()
        if diagnostics:
            row_maxima.append(error.amax(dim=1))
            channel_sum = error.sum(dim=0)
            channel_max = error.amax(dim=0)
            if output_sums is None:
                output_sums, output_maxima = channel_sum, channel_max
            else:
                output_sums.add_(channel_sum)
                output_maxima = torch.maximum(output_maxima, channel_max)

    violations = count - cumulative[2]
    geometry = asdict(projection.shape)
    if geometry["activation_dtype"] is None:
        del geometry["activation_dtype"]
    report = {
        "workload": workload,
        "device": str(projection.codes.device),
        **({"requested_cuda_options": options} if options else {}),
        "projection": geometry,
        "input_rows": len(rows),
        "output_values": count,
        "error": {
            "mean_absolute_error": absolute_sum / count,
            "mean_squared_error": squared_sum / count,
            "max_absolute_error": maximum,
            "relative_l2_error": sqrt(squared_sum / reference_squared_sum)
            if reference_squared_sum
            else None,
            "tolerance": {"atol": atol, "rtol": rtol},
            "violations": violations,
            "within_tolerance": violations == 0,
            "tolerance_bands": {
                "up_to_0.25x": cumulative[0],
                "0.25x_to_0.5x": cumulative[1] - cumulative[0],
                "0.5x_to_1x": cumulative[2] - cumulative[1],
                "1x_to_2x": cumulative[3] - cumulative[2],
                "over_2x": count - cumulative[3],
            },
        },
        "storage": storage,
    }
    if diagnostics:
        report["diagnostics"] = _error_diagnostics(
            row_maxima, output_sums, output_maxima, len(rows)
        )
    return report
