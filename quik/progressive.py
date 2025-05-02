"""Group-ordered model calibration against a private packed prefix."""

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import nn

from ._model_copy import _copy_model
from .budget import _bounded_batches
from .causal import _registered_payload
from .model import _projection_input, _resolve_targets, plan_projection_bindings
from .model_calibration import (
    LayerCalibrationReport,
    _calibration_settings,
    _capture_model_calibration,
    _copy_evaluation_batch,
    _fit_model_calibration,
    _packing_options,
    _run_batch,
)
from .projection import PackedProjection

_OPERATION = "Progressive calibration"


@dataclass(frozen=True)
class ActivationDrift:
    """Difference between aligned sampled dense and packed-prefix inputs."""

    paired_rows: int
    observed_calls: int
    mean_squared_error: float
    max_absolute_error: float


@dataclass(frozen=True)
class ProgressiveStageReport:
    group: tuple[str, ...]
    packed_prefix_groups: int
    drift: dict[str, ActivationDrift]


@dataclass(frozen=True)
class ProgressiveCalibrationResult:
    model: nn.Module
    projections: dict[str, PackedProjection]
    layers: dict[str, LayerCalibrationReport]
    batches: int
    seed: int
    stages: tuple[ProgressiveStageReport, ...]


class _TraceError(ValueError):
    """The observed graph differs from the required progressive execution order."""


def _group_order(layers, groups):
    if not isinstance(layers, Mapping) or not layers:
        raise ValueError("Progressive calibration requires named layer options")
    if isinstance(groups, (str, bytes)):
        raise ValueError("Progressive groups must be ordered sequences of layer paths")
    ordered = []
    stages = {}
    for index, members in enumerate(groups):
        if isinstance(members, (str, bytes)):
            raise ValueError(
                "Each progressive group must contain a sequence of layer paths"
            )
        group = []
        for name in members:
            if not isinstance(name, str) or name not in layers:
                raise ValueError(f"Unknown progressive layer {name!r}")
            if name in stages:
                raise ValueError(f"Progressive layer {name!r} appears more than once")
            stages[name] = index
            group.append(name)
        if not group:
            raise ValueError("Progressive groups cannot be empty")
        ordered.append(tuple(group))
    if stages.keys() != layers.keys():
        missing = [name for name in layers if name not in stages]
        raise ValueError(
            f"Progressive groups must include every selected layer; missing {missing!r}"
        )
    return tuple(ordered), stages


def _traced_forward(forward, stages, records, expected=None):
    def traced(model, batch):
        fingerprint = sha256()
        previous = None

        def observer(name, current):
            def record(module, args, kwargs):
                nonlocal previous
                if previous is not None and current < previous[0]:
                    raise _TraceError(
                        f"Progressive groups execute out of order: {name!r} ran after {previous[1]!r}"
                    )
                previous = current, name
                value = _projection_input(args, kwargs)
                shape = tuple(value.shape) if torch.is_tensor(value) else None
                fingerprint.update(repr((name, shape)).encode("utf-8") + b"\0")

            return record

        with ExitStack() as hooks:
            for name, stage in stages.items():
                handle = model.get_submodule(name).register_forward_pre_hook(
                    observer(name, stage),
                    with_kwargs=True,
                )
                hooks.callback(handle.remove)
            result = forward(model, batch)
        current = fingerprint.digest()
        if expected is not None and expected[len(records)] != current:
            raise _TraceError(
                f"Progressive call trace differs from the dense model at batch {len(records) + 1}"
            )
        records.append(current)
        return result

    return traced


def _private_model(model, projections):
    copy = _copy_model(model, operation=_OPERATION)
    if projections:
        plan_projection_bindings(copy, projections).apply()
    return copy


def _replay(batches):
    return (
        _copy_evaluation_batch(batch, number) for number, batch in enumerate(batches, 1)
    )


def _capture(
    model, options, batches, *, max_rows, seed, forward, stages, expected=None
):
    trace = []
    adapted = _traced_forward(forward, stages, trace, expected)
    try:
        data = _capture_model_calibration(
            model,
            options,
            _replay(batches),
            max_rows=max_rows,
            max_batches=len(batches),
            seed=seed,
            forward=adapted,
        )
    except RuntimeError as error:
        if isinstance(error.__cause__, _TraceError):
            raise ValueError(str(error.__cause__)) from error
        raise
    return data, tuple(trace)


def _activation_drift(dense, progressed):
    reports = {}
    for name, sample in dense.items():
        after = progressed[name]
        before_rows, after_rows = sample.samples(), after.samples()
        if (sample.observed, sample.calls, before_rows.shape) != (
            after.observed,
            after.calls,
            after_rows.shape,
        ):
            raise ValueError(
                f"Progressive calibration samples for {name!r} cannot be paired"
            )
        difference = after_rows.double() - before_rows.double()
        reports[name] = ActivationDrift(
            len(after_rows),
            after.calls,
            difference.square().mean().item(),
            difference.abs().amax().item(),
        )
    return reports


def _validate_packed_replay(candidate, batches, stages, expected, forward):
    replay = _traced_forward(forward, stages, [], expected)
    for number, batch in enumerate(_replay(batches), 1):
        try:
            output = _run_batch(
                candidate, batch, replay, "Packed progressive replay", number
            )
        except RuntimeError as error:
            if isinstance(error.__cause__, _TraceError):
                raise ValueError(str(error.__cause__)) from error
            raise
        if (
            torch.is_tensor(output)
            and output.is_floating_point()
            and not torch.isfinite(output).all()
        ):
            raise ValueError(
                f"Packed progressive replay produced non-finite output at batch {number}"
            )


@torch.no_grad()
def calibrate_model_progressively(
    model,
    layers,
    groups,
    calibration_batches,
    *,
    max_rows=128,
    max_batches=32,
    seed=0,
    batch_rows=256,
    forward=None,
):
    """Calibrate ordered layer groups on actual outputs from their packed prefix.

    Each layer name appears in one group. Group members are fitted together,
    and a layer shared across aliases is named once. Selected calls must
    follow the same order and input shapes after each replacement.
    Only isolated CPU model copies and replay snapshots are changed.
    """
    return _calibrate_stages(
        model,
        layers,
        groups,
        calibration_batches,
        owned_prefix=None,
        max_rows=max_rows,
        max_batches=max_batches,
        seed=seed,
        batch_rows=batch_rows,
        forward=forward,
    )


def _calibrate_stages(
    model,
    layers,
    groups,
    calibration_batches,
    *,
    owned_prefix,
    max_rows,
    max_batches,
    seed,
    batch_rows,
    forward,
):
    # Public callers may have stateful forward adapters. Only the local stock
    # importer owns both graphs and may reuse a prefix across stages.
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    ordered, group_stages = _group_order(layers, groups)
    layers = dict(layers)
    max_rows, max_batches, seed, batch_rows, forward = _calibration_settings(
        max_rows,
        max_batches,
        seed,
        batch_rows,
        forward,
    )
    if _registered_payload(model)["uninitialized_tensors"]:
        raise ValueError("Progressive calibration needs materialized CPU model tensors")
    initial = model if owned_prefix is not None else _private_model(model, {})
    paths, targets = _resolve_targets(initial, layers)
    for binding, _ in targets:
        _packing_options(binding, layers[binding.name])
    del paths, targets
    batches = _bounded_batches(
        calibration_batches, max_batches, "fit", operation=_OPERATION
    )

    projections = {}
    layer_reports = {}
    stage_reports = []
    trace = None
    for index, group in enumerate(ordered):
        options = {name: layers[name] for name in group}
        if index == 0:
            reference = initial
            del initial
        else:
            reference = model if owned_prefix is not None else _private_model(model, {})
        dense, trace = _capture(
            reference,
            options,
            batches,
            max_rows=max_rows,
            seed=seed,
            forward=forward,
            stages=group_stages,
            expected=trace,
        )
        del reference
        if projections:
            progressed, _ = _capture(
                owned_prefix
                if owned_prefix is not None
                else _private_model(model, projections),
                options,
                batches,
                max_rows=max_rows,
                seed=seed,
                forward=forward,
                stages=group_stages,
                expected=trace,
            )
        else:
            progressed = dense
        drift = _activation_drift(dense[2], progressed[2])
        fitted = _fit_model_calibration(*progressed, seed=seed, batch_rows=batch_rows)
        if owned_prefix is None:
            projections.update(fitted.projections)
        else:
            plan_projection_bindings(owned_prefix, fitted.projections).apply()
            projections.update(
                {name: owned_prefix.get_submodule(name) for name in group}
            )
        layer_reports.update(fitted.layers)
        stage_reports.append(ProgressiveStageReport(group, index, drift))
        del dense, progressed, fitted

    candidate = (
        owned_prefix if owned_prefix is not None else _private_model(model, projections)
    )
    _validate_packed_replay(candidate, batches, group_stages, trace, forward)
    del candidate
    # A user-supplied forward may mutate its input even in evaluation mode.
    packed = (
        owned_prefix if owned_prefix is not None else _private_model(model, projections)
    )
    return ProgressiveCalibrationResult(
        packed,
        projections,
        layer_reports,
        len(batches),
        seed,
        tuple(stage_reports),
    )
