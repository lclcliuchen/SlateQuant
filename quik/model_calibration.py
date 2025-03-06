"""Capture bounded activation samples and calibrate named CPU model layers."""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from math import isfinite, sqrt
from random import Random

import torch
from torch import nn

from ._gptq import _DEFAULT_BLOCK_SIZE, _DEFAULT_DAMPING, _weight_method_options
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


class _ActivationReservoir:
    def __init__(self, binding, limit, seed):
        self.binding = binding
        self.limit = limit
        self.rng = Random(f"{seed}:{binding.paths[0]}")
        self.values = torch.empty(
            (limit, binding.inputs), device=_CPU, dtype=torch.float32
        )
        self.observed = 0
        self.calls = 0

    def capture(self, module, args, kwargs):
        value = _projection_input(args, kwargs)
        label = f"Activation for {self.binding.name!r}"
        tensor = _dense_tensor(value, label, _CPU)
        if (
            tensor.dtype != torch.float32
            or tensor.ndim < 1
            or tensor.shape[-1] != self.binding.inputs
        ):
            raise ValueError(
                f"{label} must be float32 with trailing width {self.binding.inputs}"
            )
        self.calls += 1
        count = tensor.numel() // self.binding.inputs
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
        if tensor.ndim == 1:
            rows = tensor.unsqueeze(0)
        else:
            row_ids = torch.tensor(
                list(selected.values()), device=_CPU, dtype=torch.long
            )
            indices = []
            for size in reversed(tensor.shape[:-1]):
                indices.append(row_ids % size)
                row_ids = row_ids // size
            rows = tensor[tuple(reversed(indices))]
        if not torch.isfinite(rows).all():
            raise ValueError(f"{label} contains a non-finite sampled value")
        self.values[list(selected)] = rows

    def samples(self):
        return self.values[: min(self.observed, self.limit)]


def _packing_options(binding, options):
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
    ProjectionShape(binding.inputs, binding.outputs, **layout)
    keep = _integer(options.keep, f"Residual feature count for {binding.name!r}")
    if not 0 <= keep <= binding.inputs:
        raise ValueError(
            f"Residual feature count for {binding.name!r} must fit the input width"
        )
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
    return keep, {
        **layout,
        "sparsity_selection": selection,
        "weight_method": options.weight_method,
        "gptq_block_size": block_size,
        "gptq_damping": damping,
    }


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
            binding.name: _ActivationReservoir(binding, max_rows, seed)
            for binding, _ in targets
        }
        count = 0
        with ExitStack() as hooks:
            for binding, layer in targets:
                hook = layer.register_forward_pre_hook(
                    capture[binding.name].capture, with_kwargs=True
                )
                hooks.callback(hook.remove)
            for count, batch in enumerate(islice(calibration_batches, max_batches), 1):
                _run_batch(model, batch, forward, "Calibration", count)

        if count:
            try:
                _, current = _resolve_targets(model, layers)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "Selected linear layers changed during calibration"
                ) from error
            for (binding, layer), (current_binding, current_layer) in zip(
                targets, current
            ):
                if binding != current_binding or layer is not current_layer:
                    raise ValueError(
                        f"Layer {binding.name!r} changed during calibration"
                    )

    if count == 0:
        raise ValueError("Model calibration requires at least one batch")
    missing = [name for name, sample in capture.items() if sample.observed == 0]
    if missing:
        raise ValueError(
            f"No calibration input rows were observed for {', '.join(repr(name) for name in missing)}"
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


def _output_tensor(value, label):
    tensor = _dense_tensor(value, label, _CPU)
    if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError(f"{label} must be a finite floating-point tensor")
    return tensor.detach().double()


def _copy_evaluation_batch(batch, number):
    try:
        return batch.detach().clone() if torch.is_tensor(batch) else deepcopy(batch)
    except Exception as error:
        raise ValueError(f"Could not copy held-out inputs at batch {number}") from error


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
    absolute = squared = reference_squared = maximum = 0.0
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
        dense = _output_tensor(dense_result, f"Dense output at batch {count}")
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
        absolute += error.sum().item()
        squared += error.square().sum().item()
        reference_squared += dense.square().sum().item()
        maximum = max(maximum, error.amax().item())
        violations += (error > atol + dense.abs() * rtol).sum().item()
        values += dense.numel()

    if not values:
        raise ValueError("Held-out evaluation produced no output values")
    if not all(
        isfinite(value) for value in (absolute, squared, reference_squared, maximum)
    ):
        raise ValueError("Model error metrics exceed float64 range")
    report = {
        "workload": workload,
        "batches": count,
        "output_values": values,
        "error": {
            "mean_absolute_error": absolute / values,
            "mean_squared_error": squared / values,
            "max_absolute_error": maximum,
            "relative_l2_error": (
                sqrt(squared) / sqrt(reference_squared) if reference_squared else None
            ),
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
        try:
            packed = deepcopy(model)
        except Exception as error:
            raise ValueError(
                "Could not copy the dense model for packed evaluation"
            ) from error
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
