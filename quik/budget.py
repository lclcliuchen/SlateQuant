"""Deterministic CPU precision selection under a checked model tensor budget."""

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from heapq import heappop, heappush
from itertools import chain, islice
from math import isfinite, prod

import torch
from torch import nn

from ._model_copy import _copy_model
from .archive import _arrays
from .causal import _registered_payload
from .checkpoint_counts import CheckpointBudget, _suffix_prices
from .checkpoint_pricing import _checkpoint_menu
from .evaluation import _payload_bytes, _storage_report, _tolerance
from .model import _resolve_targets, plan_projection_bindings
from .model_calibration import (
    _compare_model_outputs,
    _copy_evaluation_batch,
    _forwards,
    _output_tensor,
    _packing_spec,
    _positive_integer,
    _run_batch,
    _sample_capacity,
    calibrate_model,
)
from .projection import PackedProjection, _integer


@dataclass(frozen=True)
class PrecisionBudgetEstimate:
    """Logical tensor bytes for each supported allocation before fitting."""

    original_model_bytes: int
    fixed_model_bytes: int
    minimum_model_bytes: int
    maximum_model_bytes: int
    layer_bytes: dict[str, dict[str, int]]
    fit_round_bytes: tuple[int, ...] = ()

    @property
    def sample_capacity_bytes(self):
        """Largest simultaneous activation reservoir allocation in any fit round."""
        return max(self.fit_round_bytes, default=0)

    def report(self):
        """Return an independent JSON-ready snapshot including peak sample capacity."""
        result = asdict(self)
        result["fit_round_bytes"] = list(self.fit_round_bytes)
        result["sample_capacity_bytes"] = self.sample_capacity_bytes
        return result


@dataclass(frozen=True)
class PrecisionCandidate:
    option: str
    paths: tuple[str, ...]
    tensor_bytes: int
    isolated_ranking_mse: float
    fit_mse: float | None

    @property
    def is_packed(self):
        """Dense references have no fit. An exactly fitted projection has zero MSE."""
        return self.fit_mse is not None


@dataclass(frozen=True)
class PrecisionTrial:
    allocation: dict[str, str]
    estimated_tensor_bytes: int
    additive_ranking_mse: float
    model_ranking_mse: float
    ranking_score: float | None = None
    checkpoint_bytes: int | None = None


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
    search: str = "pareto"
    ranking_metric: str = "mse"
    search_complete: bool = False
    allocations_considered: int = 0
    max_checkpoint_bytes: int | None = None
    measured_checkpoint_bytes: int | None = None
    require_checkpoint: bool = False

    def report(self):
        """Copy search diagnostics without traversing models or packed tensors."""
        result = asdict(replace(self, model=None, projections={}))
        del result["model"], result["projections"]
        return result


@dataclass(frozen=True)
class _State:
    bytes: int
    score: float
    picks: tuple[str, ...]
    needs_packed: bool = False
    entry_bytes: int = 0
    registered: bool = False


def _suffix_bounds(groups):
    """Return minimum payloads for every suffix, with and without a packed layer."""
    minimum = [0] * (len(groups) + 1)
    packed = [None] * (len(groups) + 1)
    for index in reversed(range(len(groups))):
        options = groups[index]
        minimum[index] = minimum[index + 1] + min(item.tensor_bytes for item in options)
        # Either pack the current layer or delegate that obligation to the suffix.
        costs = [
            item.tensor_bytes + minimum[index + 1] for item in options if item.is_packed
        ]
        if packed[index + 1] is not None:
            costs.extend(
                item.tensor_bytes + packed[index + 1]
                for item in options
                if not item.is_packed
            )
        packed[index] = min(costs, default=None)
    return minimum, packed


def _pareto_frontier(groups, fixed_bytes, budget, limit, *, require_packed=False):
    """Retain the exact nondominated additive states up to a checked limit."""
    bounds = _suffix_bounds(groups)
    minimum = bounds[require_packed][0]
    if minimum is None or fixed_bytes + minimum > budget:
        return []
    states = [_State(fixed_bytes, 0.0, (), require_packed)]
    for index, choices in enumerate(groups):
        by_bytes = {}
        for state in states:
            for choice in choices:
                size = state.bytes + choice.tensor_bytes
                needs_packed = state.needs_packed and not choice.is_packed
                remaining = bounds[needs_packed][index + 1]
                if remaining is None or size + remaining > budget:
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
                    needs_packed,
                )
                # A smaller all-dense prefix cannot displace a packed prefix
                # when only the latter can reach a publishable assignment.
                key = (needs_packed, size)
                previous = by_bytes.get(key)
                if previous is None or (candidate.score, candidate.picks) < (
                    previous.score,
                    previous.picks,
                ):
                    by_bytes[key] = candidate
        states = []
        best = {False: float("inf"), True: float("inf")}
        for key in sorted(by_bytes):
            candidate = by_bytes[key]
            if candidate.score < best[candidate.needs_packed]:
                states.append(candidate)
                best[candidate.needs_packed] = candidate.score
        if len(states) > limit:
            raise ValueError(
                f"Precision budget Pareto frontier exceeded {limit} states"
            )
    return sorted(states, key=lambda value: (value.score, value.bytes, value.picks))


def _joint_allocations(
    groups,
    fixed_bytes,
    budget,
    limit,
    *,
    require_packed=False,
    checkpoint_menu=None,
    max_checkpoint_bytes=None,
):
    choices = tuple(groups)
    entries, registered = 0, False
    if checkpoint_menu is not None:
        require_packed = True
        limits = CheckpointBudget(budget, max_checkpoint_bytes)
        prices = tuple(checkpoint_menu.choices.values())
        suffixes = _suffix_prices([row.values() for row in prices])
        entries = checkpoint_menu.fixed_entry_bytes
        registered = checkpoint_menu.fixed_records
        if not suffixes[0].allows(limits, fixed_bytes, entries, False, registered):
            return
    elif max_checkpoint_bytes is not None:
        raise ValueError("A checkpoint limit requires a checkpoint menu")
    bounds = _suffix_bounds(choices)
    minimum = bounds[require_packed][0]
    if minimum is None or fixed_bytes + minimum > budget:
        return
    minimum_loss = [0.0] * (len(choices) + 1)
    for index in reversed(range(len(choices))):
        minimum_loss[index] = minimum_loss[index + 1] + min(
            option.isolated_ranking_mse for option in choices[index]
        )
    if not isfinite(minimum_loss[0]):
        raise ValueError("Additive precision ranking loss exceeds float64 range")
    initial = _State(fixed_bytes, 0.0, (), require_packed, entries, registered)
    frontier = [(minimum_loss[0], 0, fixed_bytes + minimum, (), initial)]
    while frontier:
        *_, state = heappop(frontier)
        index = len(state.picks)
        if index == len(choices):
            yield state
            continue
        for choice in choices[index]:
            needs_packed = state.needs_packed and not choice.is_packed
            remaining = bounds[needs_packed][index + 1]
            if remaining is None:
                continue
            size = state.bytes + choice.tensor_bytes
            best_size = size + remaining
            if best_size > budget:
                continue
            if checkpoint_menu is not None:
                entries = state.entry_bytes + prices[index][choice.option].entry_bytes
                registered = state.registered or not choice.is_packed
                if not suffixes[index + 1].allows(
                    limits, size, entries, not needs_packed, registered
                ):
                    continue
            score = state.score + choice.isolated_ranking_mse
            best_score = score + minimum_loss[index + 1]
            if not isfinite(best_score):
                raise ValueError(
                    "Additive precision ranking loss exceeds float64 range"
                )
            picks = state.picks + (choice.option,)
            heappush(
                frontier,
                (
                    best_score,
                    -len(picks),
                    best_size,
                    picks,
                    _State(size, score, picks, needs_packed, entries, registered),
                ),
            )
            if len(frontier) > limit:
                raise ValueError(
                    f"Joint precision search frontier exceeded {limit} states"
                )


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


def _estimated_payload(binding, layer, option, max_rows):
    if option is None:
        return _payload_bytes(layer.weight) + _payload_bytes(layer.bias), 0
    shape, keep, _ = _packing_spec(binding, option)
    size = sum(
        prod(dimensions) * dtype.itemsize
        for _, dtype, dimensions in _arrays(shape, keep, binding.has_bias)
    )
    return size, _sample_capacity(binding, option, keep, max_rows)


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


def _precision_layout(model, groups, original, max_rows, *, metadata_only=False):
    _, targets = _resolve_targets(model, groups, metadata_only=metadata_only)
    fixed = _fixed_payload(model, targets)
    estimates, samples = {}, {}
    for binding, layer in targets:
        name = binding.name
        row = estimates[name] = {}
        for label, option in groups[name].items():
            row[label], samples[name, label] = _estimated_payload(
                binding, layer, option, max_rows
            )
    return targets, PrecisionBudgetEstimate(
        original_model_bytes=original,
        fixed_model_bytes=fixed,
        minimum_model_bytes=fixed
        + sum(min(row.values()) for row in estimates.values()),
        maximum_model_bytes=fixed
        + sum(max(row.values()) for row in estimates.values()),
        layer_bytes=estimates,
        fit_round_bytes=tuple(
            sum(samples[name, label] for name, (label, _) in selected.items())
            for selected in _fit_rounds(groups)
        ),
    )


def _original_payload(model):
    payload = _registered_payload(model)
    if payload["uninitialized_tensors"]:
        raise ValueError(
            "Precision budgeting needs materialized registered model tensors"
        )
    return payload["logical_tensor_bytes"]


def estimate_precision_budget(model, layer_options, *, max_rows=128):
    """Price named packing choices on an evaluation-mode CPU model.

    This inspects registered tensors and geometry without copying the model,
    running a forward pass or reading examples. Count a shared layer once by
    supplying any one of its registered paths. The bounds exclude checkpoint
    headers and runtime temporaries. Per-round calibration sample capacities
    count the FP32 rows and optional peak profiles separately.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    groups = _option_mapping(layer_options)
    max_rows = _positive_integer(max_rows, "Sample capacity")
    return _precision_layout(model, groups, _original_payload(model), max_rows)[1]


def _bounded_batches(batches, max_batches, phase, *, operation="Precision budget"):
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
                        f"{operation} {phase} batch {index} must use CPU tensors"
                    )
            elif isinstance(value, Mapping):
                pending.extend(value.values())
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
        data.append(_copy_evaluation_batch(batch, index))
    if not data:
        raise ValueError(f"{operation} requires at least one {phase} batch")
    return tuple(data)


def _fit_rounds(groups):
    # Fit at most one choice per layer per replay, using the same seeded rows.
    choices = {
        name: [
            (label, option) for label, option in options.items() if option is not None
        ]
        for name, options in groups.items()
    }
    for index in range(max(len(values) for values in choices.values())):
        yield {
            name: options[index]
            for name, options in choices.items()
            if index < len(options)
        }


@dataclass(frozen=True)
class _BudgetModels:
    """Create one private execution graph for each pass over the inputs."""

    reference: nn.Module
    clone: Callable[[nn.Module], nn.Module]

    def dense(self):
        return self.clone(self.reference)

    def bound(self, projections):
        model = self.dense()
        if projections:
            plan_projection_bindings(model, projections).apply()
        return model


def _fit_candidates(models, groups, fit, max_rows, seed, forward):
    packed = {name: {} for name in groups}
    fits = {name: {} for name in groups}
    for selected in _fit_rounds(groups):
        data = (_copy_evaluation_batch(value, i) for i, value in enumerate(fit, 1))
        result = calibrate_model(
            models.dense(),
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


def _measure(models, projections, data, workload, forward, output):
    reference = models.dense()
    if projections:
        return _compare_model_outputs(
            reference,
            models.bound(projections),
            data,
            workload=workload,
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
    models, targets, groups, estimates, packed, fits, rank, workload, forward, output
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
                    models, {name: projection}, rank, workload, forward, output
                )
                loss = metrics["error"]["mean_squared_error"]
            candidates.append(
                PrecisionCandidate(
                    label, binding.paths, size, loss, fits[name].get(label)
                )
            )
        reports[name] = tuple(candidates)
    return reports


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
    search="pareto",
    ranking_metric="mse",
    max_checkpoint_bytes=None,
    require_checkpoint=False,
):
    """Select and bind a CPU precision allocation under a logical tensor budget.

    Each named layer maps option labels to LayerCalibrationOptions or `None`
    to retain the dense layer. Isolated ranking losses drive the exact additive
    Pareto frontier by default. Joint search preserves distinct complete
    allocations, including equal-cost allocations with interacting errors.
    Use logit KL to rank complete predictive distributions. An optional
    checkpoint budget limits the exact serialized size of a packed model.
    Set require_checkpoint to exclude fully dense results and measure the
    serialized size even when there is no file byte cap.
    Use search="checkpoint" for joint search that spends trials only on
    assignments that can be exported within the model and file limits.
    A separately supplied held-out stream can measure or gate the chosen model.
    """
    return _plan_precision_budget(
        model,
        layer_options,
        fit_batches,
        ranking_batches,
        clone=_copy_model,
        max_model_bytes=max_model_bytes,
        workload=workload,
        held_out_batches=held_out_batches,
        max_held_out_mse=max_held_out_mse,
        max_rows=max_rows,
        max_batches=max_batches,
        frontier_limit=frontier_limit,
        max_trials=max_trials,
        seed=seed,
        forward=forward,
        output=output,
        search=search,
        ranking_metric=ranking_metric,
        max_checkpoint_bytes=max_checkpoint_bytes,
        require_checkpoint=require_checkpoint,
    )


@torch.no_grad()
def _plan_precision_budget(
    model,
    layer_options,
    fit_batches,
    ranking_batches,
    *,
    clone,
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
    search="pareto",
    ranking_metric="mse",
    max_checkpoint_bytes=None,
    require_checkpoint=False,
):
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    if search not in ("pareto", "joint", "checkpoint"):
        raise ValueError("Precision search must be 'pareto', 'joint' or 'checkpoint'")
    if ranking_metric not in ("mse", "logit_kl"):
        raise ValueError("Precision ranking metric must be 'mse' or 'logit_kl'")
    logit_metrics = ranking_metric == "logit_kl"
    if not isinstance(require_checkpoint, bool):
        raise TypeError("require_checkpoint must be a boolean")
    if search == "checkpoint":
        require_checkpoint = True
    if max_checkpoint_bytes is not None:
        max_checkpoint_bytes = _integer(max_checkpoint_bytes, "Checkpoint byte budget")
        if max_checkpoint_bytes < 0:
            raise ValueError("Checkpoint byte budget must be nonnegative")
        require_checkpoint = True
    if require_checkpoint:
        from .checkpoint import _model_checkpoint_bytes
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
    original = _original_payload(model)
    models = _BudgetModels(clone(model), clone)
    targets, layout = _precision_layout(models.reference, groups, original, max_rows)
    fixed, minimum = layout.fixed_model_bytes, layout.minimum_model_bytes
    checkpoint_menu = None
    infeasible = "infeasible" if minimum > budget else None
    if search == "checkpoint" and infeasible is None:
        checkpoint_menu = _checkpoint_menu(
            models.reference, groups, targets, layout, metadata_only=False
        )
        # A cheap lower bound can certify failure before reading any batches.
        lower = _suffix_prices(
            [row.values() for row in checkpoint_menu.choices.values()]
        )[0]
        if not lower.allows(
            CheckpointBudget(budget, max_checkpoint_bytes),
            fixed,
            checkpoint_menu.fixed_entry_bytes,
            False,
            checkpoint_menu.fixed_records,
        ):
            infeasible = "checkpoint_infeasible"
    if infeasible is not None:
        return PrecisionBudgetResult(
            infeasible,
            False,
            budget,
            minimum,
            fixed,
            original,
            search=search,
            ranking_metric=ranking_metric,
            search_complete=True,
            max_checkpoint_bytes=max_checkpoint_bytes,
            require_checkpoint=require_checkpoint,
        )

    fit = _bounded_batches(fit_batches, max_batches, "fit")
    rank = _bounded_batches(ranking_batches, max_batches, "ranking")
    packed, fits = _fit_candidates(models, groups, fit, max_rows, seed, forward)
    reports = _ranking_candidates(
        models,
        targets,
        groups,
        layout.layer_bytes,
        packed,
        fits,
        rank,
        f"{workload} ranking",
        forward,
        output,
    )
    if search in ("joint", "checkpoint"):
        available = list(
            islice(
                _joint_allocations(
                    reports.values(),
                    fixed,
                    budget,
                    frontier_limit,
                    require_packed=require_checkpoint,
                    checkpoint_menu=checkpoint_menu,
                    max_checkpoint_bytes=max_checkpoint_bytes
                    if checkpoint_menu is not None
                    else None,
                ),
                max_trials + 1,
            )
        )
        frontier_size = 0
        complete = len(available) <= max_trials
    else:
        available = _pareto_frontier(
            list(reports.values()),
            fixed,
            budget,
            frontier_limit,
            require_packed=require_checkpoint,
        )
        frontier_size = len(available)
        complete = False

    trials = []
    selected = None
    best_key = None
    considered = available[:max_trials]
    for state in considered:
        allocation = dict(zip(reports, state.picks, strict=True))
        projections = {
            name: packed[name][label]
            for name, label in allocation.items()
            if label in packed[name]
        }
        candidate = None
        checkpoint_bytes = None
        if require_checkpoint:
            candidate = models.bound(projections)
            checkpoint_bytes = _model_checkpoint_bytes(candidate)
            if checkpoint_menu is not None:
                predicted = checkpoint_menu.measure(allocation)
                if (
                    checkpoint_bytes != predicted["checkpoint_bytes"]
                    or state.bytes != predicted["tensor_bytes"]
                ):
                    raise RuntimeError(
                        "Bound model differs from its planned checkpoint price"
                    )
            if (
                max_checkpoint_bytes is not None
                and checkpoint_bytes > max_checkpoint_bytes
            ):
                del candidate
                continue
        if candidate is not None or logit_metrics:
            if candidate is None:
                candidate = models.bound(projections)
            ranking = _compare_model_outputs(
                models.dense(),
                candidate,
                rank,
                workload=f"{workload} ranking",
                forward=forward,
                output=output,
                logit_metrics=logit_metrics,
            )
        else:
            ranking = _measure(
                models, projections, rank, f"{workload} ranking", forward, output
            )
        # Keep only the measured price and metrics when rebinding the winner.
        del candidate
        loss = ranking["error"]["mean_squared_error"]
        score = ranking["logits"]["mean_kl_divergence"] if logit_metrics else loss
        trials.append(
            PrecisionTrial(
                allocation, state.bytes, state.score, loss, score, checkpoint_bytes
            )
        )
        key = (score, state.bytes, checkpoint_bytes or 0, state.picks)
        if best_key is None or key < best_key:
            best_key = key
            selected = (state, allocation, projections, ranking, checkpoint_bytes)

    selection_report = {
        "search": search,
        "ranking_metric": ranking_metric,
        "search_complete": complete,
        "allocations_considered": len(considered),
        "max_checkpoint_bytes": max_checkpoint_bytes,
        "require_checkpoint": require_checkpoint,
        "frontier_size": frontier_size,
        "candidates": reports,
    }
    if selected is None:
        status = "checkpoint_infeasible" if complete else "search_exhausted"
        return PrecisionBudgetResult(
            status, False, budget, minimum, fixed, original, **selection_report
        )
    state, allocation, projections, ranking, checkpoint_bytes = selected
    bound = models.bound(projections)
    actual = _registered_payload(bound)
    if (
        actual["uninitialized_tensors"]
        or actual["logical_tensor_bytes"] != state.bytes
        or state.bytes > budget
    ):
        raise RuntimeError(
            "The bound model did not match the checked tensor byte budget"
        )
    if (
        checkpoint_bytes is not None
        and _model_checkpoint_bytes(bound) != checkpoint_bytes
    ):
        raise RuntimeError(
            "The bound model did not match the checked checkpoint byte budget"
        )

    held_out = None
    status = "selected"
    if held_out_batches is not None:
        data = _bounded_batches(held_out_batches, max_batches, "held-out")
        if logit_metrics:
            held_out = _compare_model_outputs(
                models.dense(),
                models.bound(projections),
                data,
                workload=f"{workload} held-out",
                forward=forward,
                output=output,
                logit_metrics=True,
            )
        else:
            held_out = _measure(
                models, projections, data, f"{workload} held-out", forward, output
            )
        # A zero limit requires an exact match even if a squared error rounds to zero.
        gate_metric = (
            "max_absolute_error" if max_held_out_mse == 0 else "mean_squared_error"
        )
        if (
            max_held_out_mse is not None
            and held_out["error"][gate_metric] > max_held_out_mse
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
        trials=tuple(trials),
        ranking_report=ranking,
        held_out_report=held_out,
        projections=projections,
        model=bound,
        measured_checkpoint_bytes=checkpoint_bytes,
        **selection_report,
    )
