"""Capture bounded activation samples and calibrate named CPU model layers."""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from math import frexp, isfinite, ldexp, sqrt
from random import Random

import torch
from torch import nn

from ._gptq import _DEFAULT_BLOCK_SIZE, _DEFAULT_DAMPING, _weight_method_options
from ._model_copy import _copy_model
from .calibration import calibrate_projection
from .evaluation import _LogitMetrics, _tolerance
from .model import (
    LinearBinding,
    _projection_input,
    _projection_weight,
    _resolve_targets,
    plan_projection_bindings,
)
from .projection import (
    PackedProjection,
    ProjectionShape,
    _dense_tensor,
    _integer,
    _residual_count,
    _select_residual_columns,
    rank_residual_columns,
)

_CPU = torch.device("cpu")


@dataclass(frozen=True)
class LayerCalibrationOptions:
    """Packing and residual selection for one named linear layer."""

    bits: int = 4
    group_size: int = 128
    keep: int = 0
    sparsity: str = "dense"
    sparsity_selection: str = "magnitude"
    activation_mode: str = "symmetric"
    activation_dtype: str | None = None
    weight_method: str = "clip"
    gptq_block_size: int = _DEFAULT_BLOCK_SIZE
    gptq_damping: float = _DEFAULT_DAMPING
    activation_bits: int | None = None
    keep_fraction: float = 0.0
    residual_selection: str = "weighted-peak"
    residual_columns: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.residual_columns, (list, tuple)):
            raise TypeError("Residual columns must be a list or tuple of input indices")
        columns = tuple(
            sorted(
                _integer(index, "Residual column") for index in self.residual_columns
            )
        )
        if columns:
            if columns[0] < 0 or len(set(columns)) != len(columns):
                raise ValueError(
                    "Residual columns must be unique nonnegative input indices"
                )
            if (
                self.keep
                or self.keep_fraction
                or self.residual_selection != "weighted-peak"
            ):
                raise ValueError(
                    "Choose explicit residual columns or automatic residual selection"
                )
        object.__setattr__(self, "residual_columns", columns)


@dataclass(frozen=True)
class LayerCalibrationReport:
    binding: LinearBinding
    calls: int
    observed_rows: int
    sampled_rows: int
    residual_columns: tuple[int, ...]
    weight_clip: float
    mean_squared_error: float
    baseline_mean_squared_error: float
    weight_method: str = "clip"
    clip_mean_squared_error: float | None = None
    gptq_mean_squared_error: float | None = None
    sparsegpt_mean_squared_error: float | None = None
    residual_selection: str = "weighted-peak"
    peak_profile_rows: int = 0


@dataclass(frozen=True)
class ModelCalibrationResult:
    projections: dict[str, PackedProjection]
    layers: dict[str, LayerCalibrationReport]
    batches: int
    seed: int


@contextmanager
def _evaluation_mode(model):
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    states = [(module, module.training) for module in model.modules()]
    try:
        for module, _ in states:
            module.training = False
        yield
    finally:
        for module, training in states:
            module.training = training


def _positive_integer(value, name):
    value = _integer(value, name)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _forwards(model, batch):
    return model(batch)


def _run_batch(model, batch, forward, phase, number, output=None):
    try:
        result = forward(model, batch)
        return result if output is None else output(result)
    except Exception as error:
        raise RuntimeError(f"{phase} forward failed at batch {number}") from error


def _gather_activation_rows(tensor, row_ids):
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.is_contiguous():
        return tensor.view(-1, tensor.shape[-1])[row_ids]
    indices = []
    for size in reversed(tensor.shape[:-1]):
        indices.append(row_ids % size)
        row_ids = row_ids // size
    return tensor[tuple(reversed(indices))]


def _activation_input(binding, args, kwargs):
    value = _projection_input(args, kwargs)
    label = f"Activation for {binding.name!r}"
    tensor = _dense_tensor(value, label, _CPU)
    if (
        tensor.dtype != torch.float32
        or tensor.ndim < 1
        or tensor.shape[-1] != binding.inputs
    ):
        raise ValueError(
            f"{label} must be float32 with trailing width {binding.inputs}"
        )
    return tensor, tensor.numel() // binding.inputs, label


def _activation_tiles(tensor, count):
    """Read logical rows in order and bound materialization of strided inputs."""
    width = tensor.shape[-1]
    chunk_rows = max(1, (1 << 18) // width)
    matrix = tensor.view(-1, width) if tensor.is_contiguous() else None
    for start in range(0, count, chunk_rows):
        stop = min(start + chunk_rows, count)
        if matrix is None:
            yield _gather_activation_rows(
                tensor, torch.arange(start, stop, device=_CPU, dtype=torch.long)
            )
        else:
            yield matrix[start:stop]


def _sample_capacity(binding, options, keep, max_rows):
    """Price the FP32 reservoir and its optional feature-peak tensor."""
    peaks = bool(keep) and options.residual_selection == "activation-peak"
    return 4 * binding.inputs * (max_rows + int(peaks))


class _ActivationReservoir:
    def __init__(self, binding, limit, seed, *, track_peaks=False):
        self.binding = binding
        self.limit = limit
        self.rng = Random(f"{seed}:{binding.paths[0]}")
        self.values = torch.empty(
            (limit, binding.inputs), device=_CPU, dtype=torch.float32
        )
        self.observed = 0
        self.calls = 0
        self.peaks = (
            torch.zeros(binding.inputs, device=_CPU, dtype=torch.float32)
            if track_peaks
            else None
        )

    def _update_peaks(self, tensor, count, label):
        for block in _activation_tiles(tensor, count):
            peaks = block.abs().amax(0)
            if not torch.isfinite(peaks).all():
                raise ValueError(f"{label} contains a non-finite peak profile value")
            torch.maximum(self.peaks, peaks, out=self.peaks)

    def capture(self, module, args, kwargs):
        tensor, count, label = _activation_input(self.binding, args, kwargs)
        self.calls += 1
        if self.peaks is not None:
            self._update_peaks(tensor, count, label)
        selected = {}
        # Draw a slot for each new row. Gather only the surviving rows from this call.
        for index in range(count):
            self.observed += 1
            slot = self.observed - 1
            if slot >= self.limit:
                slot = self.rng.randrange(self.observed)
            if slot < self.limit:
                selected[slot] = index
        if not selected:
            return
        row_ids = torch.tensor(list(selected.values()), device=_CPU, dtype=torch.long)
        rows = _gather_activation_rows(tensor, row_ids)
        if not torch.isfinite(rows).all():
            raise ValueError(f"{label} contains a non-finite sampled value")
        self.values[list(selected)] = rows

    def samples(self):
        return self.values[: min(self.observed, self.limit)]


def _packing_options(binding, options):
    _, keep, arguments = _packing_spec(binding, options)
    return keep, arguments


def _packing_spec(binding, options):
    """Resolve geometry, residual width and calibration arguments together."""
    if not isinstance(options, LayerCalibrationOptions):
        raise TypeError(f"Expected LayerCalibrationOptions for {binding.name!r}")
    layout = {
        "bits": options.bits,
        "group_size": options.group_size,
        "sparsity": options.sparsity,
        "activation_mode": options.activation_mode,
    }
    if options.activation_dtype is not None:
        layout["activation_dtype"] = options.activation_dtype
    if options.activation_bits is not None:
        layout["activation_bits"] = options.activation_bits
    shape = ProjectionShape(binding.inputs, binding.outputs, **layout)
    keep = _residual_count(
        binding.inputs,
        options.keep,
        options.keep_fraction,
        options.residual_selection,
        label=f"Residual feature count for {binding.name!r}",
    )
    if options.residual_columns:
        if options.residual_columns[-1] >= binding.inputs:
            raise ValueError(
                f"Residual columns must fit the input width of {binding.name!r}"
            )
        keep = len(options.residual_columns)
        layout["residual_columns"] = options.residual_columns
    selection = options.sparsity_selection
    if selection not in ("magnitude", "activation") or (
        selection == "activation" and options.sparsity != "2:4"
    ):
        raise ValueError(f"Invalid sparsity selection for {binding.name!r}")
    block_size, damping = _weight_method_options(
        options.weight_method,
        options.gptq_block_size,
        options.gptq_damping,
        options.sparsity,
    )
    return (
        shape,
        keep,
        {
            **layout,
            "sparsity_selection": selection,
            "weight_method": options.weight_method,
            "gptq_block_size": block_size,
            "gptq_damping": damping,
            "residual_selection": options.residual_selection,
        },
    )


def _calibration_settings(max_rows, max_batches, seed, batch_rows, forward):
    max_rows = _positive_integer(max_rows, "Sample capacity")
    max_batches = _positive_integer(max_batches, "Calibration batch limit")
    batch_rows = _positive_integer(batch_rows, "Calibration scoring batch size")
    seed = _integer(seed, "Calibration seed")
    if seed < 0:
        raise ValueError("Calibration seed must be nonnegative")
    forward = _forwards if forward is None else forward
    if not callable(forward):
        raise TypeError("Calibration forward must be callable")
    return max_rows, max_batches, seed, batch_rows, forward


def _observe_inputs(model, targets, capture, batches, *, max_batches, forward):
    """Attach collectors only while running bounded batches in evaluation mode."""
    count = 0
    with ExitStack() as hooks:
        for binding, layer in targets:
            hook = layer.register_forward_pre_hook(
                capture[binding.name].capture, with_kwargs=True
            )
            hooks.callback(hook.remove)
        for count, batch in enumerate(islice(batches, max_batches), 1):
            _run_batch(model, batch, forward, "Calibration", count)

    if count:
        try:
            _, current = _resolve_targets(model, capture)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Selected linear layers changed during calibration"
            ) from error
        for (binding, layer), (current_binding, current_layer) in zip(
            targets, current, strict=True
        ):
            if binding != current_binding or layer is not current_layer:
                raise ValueError(f"Layer {binding.name!r} changed during calibration")

    if count == 0:
        raise ValueError("Model calibration requires at least one batch")
    missing = [name for name, sample in capture.items() if sample.observed == 0]
    if missing:
        raise ValueError(
            f"No calibration input rows were observed for {', '.join(repr(name) for name in missing)}"
        )
    return count


def _capture_model_calibration(
    model, layers, calibration_batches, *, max_rows, max_batches, seed, forward
):
    with _evaluation_mode(model):
        _, targets = _resolve_targets(model, layers)
        options = {
            binding.name: _packing_options(binding, layers[binding.name])
            for binding, _ in targets
        }
        capture = {
            binding.name: _ActivationReservoir(
                binding,
                max_rows,
                seed,
                track_peaks=bool(options[binding.name][0])
                and layers[binding.name].residual_selection == "activation-peak",
            )
            for binding, _ in targets
        }
        count = _observe_inputs(
            model,
            targets,
            capture,
            calibration_batches,
            max_batches=max_batches,
            forward=forward,
        )
    return targets, options, capture, count


def _fit_model_calibration(targets, options, capture, count, *, seed, batch_rows):
    projections = {}
    reports = {}
    for binding, layer in targets:
        name = binding.name
        keep, packing = options[name]
        sample = capture[name]
        rows = sample.samples()
        weight = _projection_weight(layer, binding.source_kind)
        packing = packing.copy()
        fixed = packing.pop("residual_columns", ())
        if fixed:
            residual = fixed
        elif sample.peaks is not None:
            residual = _select_residual_columns(sample.peaks, keep)
        else:
            residual = rank_residual_columns(weight, rows, keep) if keep else ()
        fitted = calibrate_projection(
            weight,
            rows,
            bias=layer.bias,
            residual_columns=residual,
            batch_rows=batch_rows,
            **packing,
        )
        projections[name] = fitted.projection
        reports[name] = LayerCalibrationReport(
            binding,
            sample.calls,
            sample.observed,
            len(rows),
            residual,
            fitted.weight_clip,
            fitted.mean_squared_error,
            fitted.baseline_mean_squared_error,
            fitted.weight_method,
            fitted.clip_mean_squared_error,
            fitted.gptq_mean_squared_error,
            fitted.sparsegpt_mean_squared_error,
            "fixed" if fixed else packing["residual_selection"],
            sample.observed if sample.peaks is not None else 0,
        )
    return ModelCalibrationResult(projections, reports, count, seed)


@torch.no_grad()
def calibrate_model(
    model,
    layers,
    calibration_batches,
    *,
    max_rows=128,
    max_batches=32,
    seed=0,
    batch_rows=256,
    forward=None,
):
    """Fit packed projections using live inputs of one or more CPU linear layers.

    One named path selects a shared module and captures all its calls. Each
    target uses a deterministic reservoir whose capacity is `max_rows`. The
    default forward calls `model(batch)`; provide `forward(model, batch)`
    for multiple arguments. Module training flags and hooks are restored.
    """
    if not isinstance(layers, Mapping) or not layers:
        raise ValueError("Model calibration requires named layer options")
    max_rows, max_batches, seed, batch_rows, forward = _calibration_settings(
        max_rows,
        max_batches,
        seed,
        batch_rows,
        forward,
    )
    captured = _capture_model_calibration(
        model,
        dict(layers),
        calibration_batches,
        max_rows=max_rows,
        max_batches=max_batches,
        seed=seed,
        forward=forward,
    )
    return _fit_model_calibration(*captured, seed=seed, batch_rows=batch_rows)


def _output_tensor(value, label, *, snapshot=False):
    tensor = _dense_tensor(value, label, _CPU)
    if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError(f"{label} must be a finite floating-point tensor")
    return tensor.detach().to(dtype=torch.float64, copy=snapshot)


def _copy_evaluation_batch(batch, number):
    try:
        return batch.detach().clone() if torch.is_tensor(batch) else deepcopy(batch)
    except Exception as error:
        raise ValueError(f"Could not copy held-out inputs at batch {number}") from error


class _ScaledMoments:
    """Accumulate sums of magnitudes and squares relative to a running maximum."""

    def __init__(self):
        self.scale = self.absolute = self.squared = 0.0

    def update(self, magnitudes, *, track_absolute=False):
        batch_scale = magnitudes.amax().item()
        if not batch_scale:
            return
        if not isfinite(batch_scale):
            raise ValueError("Model error metrics exceed float64 range")
        scale = max(self.scale, batch_scale)
        previous_weight = self.scale / scale
        batch_weight = batch_scale / scale
        normalized = magnitudes / batch_scale
        if track_absolute:
            self.absolute = (
                previous_weight * self.absolute + batch_weight * normalized.sum().item()
            )
        self.squared = (
            previous_weight**2 * self.squared
            + batch_weight**2 * normalized.square_().sum().item()
        )
        self.scale = scale

    def mean_squared(self, count):
        fraction, exponent = frexp(self.scale)
        return ldexp(fraction**2 * (self.squared / count), 2 * exponent)

    def relative_l2(self, reference):
        if not reference.scale:
            return None
        fraction, exponent = frexp(self.scale)
        reference_fraction, reference_exponent = frexp(reference.scale)
        return ldexp(
            (fraction / reference_fraction) * sqrt(self.squared / reference.squared),
            exponent - reference_exponent,
        )


def _compare_model_outputs(
    model,
    packed,
    batches,
    *,
    workload,
    forward,
    output,
    atol=0.0,
    rtol=0.0,
    logit_metrics=False,
):
    count = values = violations = 0
    errors = _ScaledMoments()
    reference = _ScaledMoments()
    logits = _LogitMetrics() if logit_metrics else None
    for count, batch in enumerate(batches, 1):
        dense_result = _run_batch(
            model,
            _copy_evaluation_batch(batch, count),
            forward,
            "Dense evaluation",
            count,
            output,
        )
        # A forward or output adapter can reuse its tensor for both results.
        dense = _output_tensor(
            dense_result, f"Dense output at batch {count}", snapshot=True
        )
        packed_result = _run_batch(
            packed,
            _copy_evaluation_batch(batch, count),
            forward,
            "Packed evaluation",
            count,
            output,
        )
        actual = _output_tensor(packed_result, f"Packed output at batch {count}")
        if dense.shape != actual.shape:
            raise ValueError(
                f"Model output shapes differ at batch {count}: {dense.shape} and {actual.shape}"
            )
        if not dense.numel():
            continue
        if logits is not None:
            logits.update(dense, actual)
        error = (actual - dense).abs()
        dense_magnitude = dense.abs()
        errors.update(error, track_absolute=True)
        reference.update(dense_magnitude)
        violations += (error > atol + dense_magnitude * rtol).sum().item()
        values += dense.numel()

    if not values:
        raise ValueError("Held-out evaluation produced no output values")
    try:
        mse = errors.mean_squared(values)
        relative_l2 = errors.relative_l2(reference)
    except OverflowError as error:
        raise ValueError("Model error metrics exceed float64 range") from error
    report = {
        "workload": workload,
        "batches": count,
        "output_values": values,
        "error": {
            "mean_absolute_error": errors.scale * (errors.absolute / values),
            "mean_squared_error": mse,
            "max_absolute_error": errors.scale,
            "relative_l2_error": relative_l2,
            "tolerance": {"atol": atol, "rtol": rtol},
            "violations": violations,
            "within_tolerance": violations == 0,
        },
    }
    if logits is not None:
        report["logits"] = logits.report()
    return report


@torch.no_grad()
def evaluate_calibrated_model(
    model,
    projections,
    held_out_batches,
    *,
    workload,
    atol=0.0,
    rtol=0.0,
    max_batches=32,
    forward=None,
    output=None,
):
    """Measure held-out output errors after binding a packed copy of the model.

    The dense source remains structurally unchanged. Both models receive
    independent copies of each batch, and `output(result)` can select a tensor.
    """
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    atol = _tolerance(atol, "Absolute tolerance")
    rtol = _tolerance(rtol, "Relative tolerance")
    max_batches = _positive_integer(max_batches, "Evaluation batch limit")
    forward = _forwards if forward is None else forward
    if not callable(forward) or (output is not None and not callable(output)):
        raise TypeError("Evaluation forward and output adapters must be callable")

    with _evaluation_mode(model):
        packed = _copy_model(model, operation="Packed evaluation")
        plan_projection_bindings(packed, projections).apply()
        return _compare_model_outputs(
            model,
            packed,
            islice(held_out_batches, max_batches),
            workload=workload,
            forward=forward,
            output=output,
            atol=atol,
            rtol=rtol,
        )
