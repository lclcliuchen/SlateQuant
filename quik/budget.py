"""Deterministic CPU precision selection under a checked model tensor budget."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain, islice
from math import isfinite, prod

import torch
from torch import nn

from .causal import _registered_payload
from .evaluation import _payload_bytes, _storage_report, _tolerance
from .model import _resolve_targets, plan_projection_bindings
from .model_calibration import (
    _copy_evaluation_batch,
    _forwards,
    _output_tensor,
    _packing_options,
    _positive_integer,
    _run_batch,
    calibrate_model,
    evaluate_calibrated_model,
)
from .projection import PackedProjection, ProjectionShape, _integer


@dataclass(frozen=True)
class PrecisionCandidate:
    option: str
    paths: tuple[str, ...]
    tensor_bytes: int
    isolated_ranking_mse: float
    fit_mse: float | None


@dataclass(frozen=True)
class PrecisionTrial:
    allocation: dict[str, str]
    estimated_tensor_bytes: int
    additive_ranking_mse: float
    model_ranking_mse: float


@dataclass(frozen=True)
class PrecisionBudgetResult:
    status: str
    feasible: bool
    max_model_bytes: int
    minimum_model_bytes: int
    fixed_model_bytes: int
    original_model_bytes: int
    measured_model_bytes: int | None = None
    allocation: dict[str, str] = field(default_factory=dict)
    candidates: dict[str, tuple[PrecisionCandidate, ...]] = field(default_factory=dict)
    trials: tuple[PrecisionTrial, ...] = ()
    frontier_size: int = 0
    ranking_report: dict | None = None
    held_out_report: dict | None = None
    projections: dict[str, PackedProjection] = field(default_factory=dict)
    model: nn.Module | None = None


@dataclass(frozen=True)
class _State:
    bytes: int
    score: float
    picks: tuple[str, ...]


def _pareto_frontier(groups, fixed_bytes, budget, limit):
    """Retain the exact nondominated additive states up to a checked limit."""
    remaining = sum(
        min(choice.tensor_bytes for choice in choices) for choices in groups
    )
    if fixed_bytes + remaining > budget:
        return []
    states = [_State(fixed_bytes, 0.0, ())]
    for choices in groups:
        remaining -= min(choice.tensor_bytes for choice in choices)
        by_bytes = {}
        for state in states:
            for choice in choices:
                size = state.bytes + choice.tensor_bytes
                if size + remaining > budget:
                    continue
                error = state.score + choice.isolated_ranking_mse
                if not isfinite(error):
                    raise ValueError(
                        "Additive precision ranking loss exceeds float64 range"
                    )
                candidate = _State(
                    size,
                    error,
                    state.picks + (choice.option,),
                )
                previous = by_bytes.get(size)
                if previous is None or (candidate.score, candidate.picks) < (
                    previous.score,
                    previous.picks,
                ):
                    by_bytes[size] = candidate
        states = []
        best = float("inf")
        for size in sorted(by_bytes):
            candidate = by_bytes[size]
            if candidate.score < best:
                states.append(candidate)
                best = candidate.score
        if len(states) > limit:
            raise ValueError(
                f"Precision budget Pareto frontier exceeded {limit} states"
            )
    return sorted(states, key=lambda value: (value.score, value.bytes, value.picks))


def _registered_tensors(model):
    return {id(tensor): tensor for tensor in chain(model.parameters(), model.buffers())}


def _copy_model(model):
    try:
        clone = deepcopy(model)
    except Exception as error:
        raise ValueError(
            "Could not isolate the CPU model for precision budgeting"
        ) from error
    original, copied = _registered_tensors(model), _registered_tensors(clone)
    if clone is model or original.keys() & copied.keys():
        raise ValueError(
            "Precision budget model copies must isolate registered tensors"
        )
    if {id(module) for module in model.modules()} & {
        id(module) for module in clone.modules()
    }:
        raise ValueError(
            "Precision budget model copies must isolate registered modules"
        )
    if any(nn.parameter.is_lazy(tensor) for tensor in copied.values()):
        raise ValueError("Precision budget model copies need materialized tensors")

    def storage_addresses(tensors):
        return {
            tensor.untyped_storage().data_ptr()
            for tensor in tensors.values()
            if tensor.layout == torch.strided and tensor.numel()
        }

    if storage_addresses(original) & storage_addresses(copied):
        raise ValueError("Precision budget model copies must isolate tensor storage")
    return clone.eval()


def _fixed_payload(model, targets):
    selected = {id(layer) for _, layer in targets}
    fixed = {}
    for module in model.modules():
        if id(module) not in selected:
            for tensor in chain(
                module.parameters(recurse=False), module.buffers(recurse=False)
            ):
                fixed[id(tensor)] = tensor
    for binding, layer in targets:
        if any(id(parameter) in fixed for parameter in layer.parameters(recurse=False)):
            raise ValueError(
                f"{binding.name!r} shares a registered tensor outside its layer; leave it dense"
            )
    return sum(_payload_bytes(tensor) for tensor in fixed.values())


def _estimated_payload(binding, layer, option):
    if option is None:
        return _payload_bytes(layer.weight) + _payload_bytes(layer.bias)
    keep, _ = _packing_options(binding, option)
    shape = ProjectionShape(
        binding.inputs,
        binding.outputs,
        bits=option.bits,
        group_size=option.group_size,
        sparsity=option.sparsity,
        activation_mode=option.activation_mode,
        activation_dtype=option.activation_dtype,
        activation_bits=option.activation_bits,
    )
    size = prod(shape.code_shape) + 4 * shape.outputs * shape.groups
    size += keep * (8 + 4 * shape.outputs) + _payload_bytes(layer.bias)
    if shape.sparsity == "2:4":
        size += prod(shape.mask_shape)
    return size


def _option_mapping(layer_options):
    if not isinstance(layer_options, Mapping) or not layer_options:
        raise ValueError("Precision budgeting requires named layer options")
    groups = {}
    for name, options in layer_options.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Precision budget layer paths must be nonempty strings")
        if not isinstance(options, Mapping) or not options:
            raise ValueError(f"{name!r} needs named precision choices")
        if any(not isinstance(label, str) or not label.strip() for label in options):
            raise ValueError(f"{name!r} precision choices must have nonempty names")
        groups[name] = dict(sorted(options.items()))
    return dict(sorted(groups.items()))


def _bounded_batches(batches, max_batches, phase):
    data = []
    for index, batch in enumerate(islice(batches, max_batches), 1):
        # Snapshot each batch before the caller's iterator can recycle its storage.
        pending = [batch]
        visited = set()
        while pending:
            value = pending.pop()
            if id(value) in visited:
                continue
            visited.add(id(value))
            if torch.is_tensor(value):
                if value.device.type != "cpu":
                    raise ValueError(
                        f"Precision budget {phase} batch {index} must use CPU tensors"
                    )
            elif isinstance(value, Mapping):
                pending.extend(value.values())
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
        data.append(_copy_evaluation_batch(batch, index))
    if not data:
        raise ValueError(f"Precision budgeting requires at least one {phase} batch")
    return tuple(data)


def _fit_candidates(model, groups, fit, max_rows, seed, forward):
    # Fit at most one choice per layer per replay, using the same seeded rows.
    packed = {name: {} for name in groups}
    fits = {name: {} for name in groups}
    choices = {
        name: [
            (label, option) for label, option in options.items() if option is not None
        ]
        for name, options in groups.items()
    }
    for index in range(max(len(values) for values in choices.values())):
        selected = {
            name: options[index]
            for name, options in choices.items()
            if index < len(options)
        }
        data = (_copy_evaluation_batch(value, i) for i, value in enumerate(fit, 1))
        result = calibrate_model(
            _copy_model(model),
            {name: option for name, (_, option) in selected.items()},
            data,
            max_rows=max_rows,
            max_batches=len(fit),
            seed=seed,
            forward=forward,
        )
        for name, (label, _) in selected.items():
            packed[name][label] = result.projections[name]
            fits[name][label] = result.layers[name].mean_squared_error
    return packed, fits


def _measure(model, projections, data, workload, forward, output):
    reference = _copy_model(model)
    if projections:
        return evaluate_calibrated_model(
            reference,
            projections,
            data,
            workload=workload,
            max_batches=len(data),
            forward=forward,
            output=output,
        )
    # A fully dense assignment is compared to itself, with real output counts.
    values = 0
    any_nonzero = False
    for count, batch in enumerate(data, 1):
        observed = _run_batch(
            reference,
            _copy_evaluation_batch(batch, count),
            forward,
            "Dense precision baseline",
            count,
            output,
        )
        tensor = _output_tensor(observed, "Dense precision output")
        values += tensor.numel()
        any_nonzero = any_nonzero or bool(tensor.any())
    if not values:
        raise ValueError("Precision evaluation produced no output values")
    return {
        "workload": workload,
        "batches": len(data),
        "output_values": values,
        "error": {
            "mean_absolute_error": 0.0,
            "mean_squared_error": 0.0,
            "max_absolute_error": 0.0,
            "relative_l2_error": 0.0 if any_nonzero else None,
            "tolerance": {"atol": 0.0, "rtol": 0.0},
            "violations": 0,
            "within_tolerance": True,
        },
    }


def _ranking_candidates(
    model, targets, groups, estimates, packed, fits, rank, workload, forward, output
):
    reports = {}
    for binding, layer in targets:
        name = binding.name
        candidates = []
        for label, option in groups[name].items():
            size = estimates[name][label]
            loss = 0.0
            if option is not None:
                projection = packed[name][label]
                measured = _storage_report(projection, layer.weight, layer.bias)[
                    "packed_payload_bytes"
                ]
                if measured != size:
                    raise RuntimeError(
                        f"Packed tensor byte accounting differs for {name!r}/{label!r}"
                    )
                metrics = _measure(
                    model, {name: projection}, rank, workload, forward, output
                )
                loss = metrics["error"]["mean_squared_error"]
            candidates.append(
                PrecisionCandidate(
                    label, binding.paths, size, loss, fits[name].get(label)
                )
            )
        reports[name] = tuple(candidates)
    return reports


@torch.no_grad()
def plan_precision_budget(
    model,
    layer_options,
    fit_batches,
    ranking_batches,
    *,
    max_model_bytes,
    workload,
    held_out_batches=None,
    max_held_out_mse=None,
    max_rows=128,
    max_batches=16,
    frontier_limit=512,
    max_trials=8,
    seed=0,
    forward=None,
    output=None,
):
    """Select and bind a CPU precision allocation under a logical tensor budget.

    Each named layer maps option labels to LayerCalibrationOptions or `None`
    to retain the dense layer. Isolated ranking losses drive the exact additive
    Pareto frontier, then a bounded set of combinations is ranked end to end.
    A separately supplied held-out stream can measure or gate the chosen model.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    if fit_batches is ranking_batches or (
        held_out_batches is not None
        and (held_out_batches is fit_batches or held_out_batches is ranking_batches)
    ):
        raise ValueError("Fit, ranking, and held-out inputs must be separate streams")
    if max_held_out_mse is not None:
        max_held_out_mse = _tolerance(max_held_out_mse, "Maximum held-out MSE")
        if held_out_batches is None:
            raise ValueError("A held-out MSE gate requires held-out inputs")
    forward = _forwards if forward is None else forward
    if not callable(forward) or (output is not None and not callable(output)):
        raise TypeError("Precision budget forward and output adapters must be callable")
    budget = _integer(max_model_bytes, "Model byte budget")
    if budget < 0:
        raise ValueError("Model byte budget must be nonnegative")
    max_rows = _positive_integer(max_rows, "Sample capacity")
    max_batches = _positive_integer(max_batches, "Batch limit")
    frontier_limit = _positive_integer(frontier_limit, "Frontier limit")
    max_trials = _positive_integer(max_trials, "Trial limit")
    seed = _integer(seed, "Calibration seed")
    if seed < 0:
        raise ValueError("Calibration seed must be nonnegative")

    groups = _option_mapping(layer_options)
    payload = _registered_payload(model)
    if payload["uninitialized_tensors"]:
        raise ValueError(
            "Precision budgeting needs materialized registered model tensors"
        )
    original = payload["logical_tensor_bytes"]
    reference = _copy_model(model)
    _, targets = _resolve_targets(reference, groups)
    fixed = _fixed_payload(reference, targets)
    estimates = {
        binding.name: {
            label: _estimated_payload(binding, layer, option)
            for label, option in groups[binding.name].items()
        }
        for binding, layer in targets
    }
    minimum = fixed + sum(min(choices.values()) for choices in estimates.values())
    if minimum > budget:
        return PrecisionBudgetResult(
            "infeasible", False, budget, minimum, fixed, original
        )

    fit = _bounded_batches(fit_batches, max_batches, "fit")
    rank = _bounded_batches(ranking_batches, max_batches, "ranking")
    packed, fits = _fit_candidates(reference, groups, fit, max_rows, seed, forward)
    reports = _ranking_candidates(
        reference,
        targets,
        groups,
        estimates,
        packed,
        fits,
        rank,
        f"{workload} ranking",
        forward,
        output,
    )
    frontier = _pareto_frontier(list(reports.values()), fixed, budget, frontier_limit)

    trials = []
    selected = None
    best_key = None
    for state in frontier[:max_trials]:
        allocation = dict(zip(reports, state.picks, strict=True))
        projections = {
            name: packed[name][label]
            for name, label in allocation.items()
            if label in packed[name]
        }
        ranking = _measure(
            reference, projections, rank, f"{workload} ranking", forward, output
        )
        loss = ranking["error"]["mean_squared_error"]
        trials.append(PrecisionTrial(allocation, state.bytes, state.score, loss))
        key = (loss, state.bytes, state.picks)
        if best_key is None or key < best_key:
            best_key = key
            selected = (state, allocation, projections, ranking)

    if selected is None:
        raise RuntimeError("No precision allocation remained under the checked budget")
    state, allocation, projections, ranking = selected
    bound = _copy_model(reference)
    if projections:
        plan_projection_bindings(bound, projections).apply()
    actual = _registered_payload(bound)
    if (
        actual["uninitialized_tensors"]
        or actual["logical_tensor_bytes"] != state.bytes
        or state.bytes > budget
    ):
        raise RuntimeError(
            "The bound model did not match the checked tensor byte budget"
        )

    held_out = None
    status = "selected"
    if held_out_batches is not None:
        data = _bounded_batches(held_out_batches, max_batches, "held-out")
        held_out = _measure(
            reference, projections, data, f"{workload} held-out", forward, output
        )
        if (
            max_held_out_mse is not None
            and held_out["error"]["mean_squared_error"] > max_held_out_mse
        ):
            status = "held_out_rejected"
            bound = None
            projections = {}
    return PrecisionBudgetResult(
        status=status,
        feasible=True,
        max_model_bytes=budget,
        minimum_model_bytes=minimum,
        fixed_model_bytes=fixed,
        original_model_bytes=original,
        measured_model_bytes=actual["logical_tensor_bytes"],
        allocation=allocation,
        candidates=reports,
        trials=tuple(trials),
        frontier_size=len(frontier),
        ranking_report=ranking,
        held_out_report=held_out,
        projections=projections,
        model=bound,
    )
