import json
from copy import deepcopy
from itertools import chain, product

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    PrecisionBudgetEstimate,
    estimate_precision_budget,
    load_bundle,
    plan_projection_bindings,
    save_bundle,
)
from slatequant.budget import (
    PrecisionCandidate,
    _bounded_batches,
    _joint_allocations,
    _pareto_frontier,
    _suffix_bounds,
    plan_precision_budget,
)


def _candidate(label, size, error):
    return PrecisionCandidate(label, ("unused",), size, error, None)


def _brute_force(groups, fixed, budget, require_packed=False):
    explicit = []
    for choice in product(*groups):
        if require_packed and not any(item.fit_mse is not None for item in choice):
            continue
        size = fixed + sum(item.tensor_bytes for item in choice)
        if size <= budget:
            explicit.append(
                (
                    size,
                    sum(item.isolated_ranking_mse for item in choice),
                    tuple(item.option for item in choice),
                )
            )
    minimal = {}
    for size, error, labels in explicit:
        minimal[size] = min(minimal.get(size, (float("inf"), ())), (error, labels))
    frontier = [
        (size, score, labels)
        for size, (score, labels) in minimal.items()
        if not any(
            other_size < size and other_score <= score
            for other_size, (other_score, _) in minimal.items()
        )
    ]
    return sorted(frontier, key=lambda item: (item[1], item[0], item[2]))


def test_checkpoint_only_frontiers_match_exhaustive_allocations_under_every_budget():
    groups = [
        [
            _candidate("dense", 1, 0),
            PrecisionCandidate("packed", ("p",), 2, 1, 0.0),
        ],
        [
            _candidate("dense", 3, 0),
            PrecisionCandidate("small", ("q",), 1, 8, 0.3),
            PrecisionCandidate("equal", ("q",), 3, 2, 0.1),
        ],
        [_candidate("last", 1, 0)],
    ]
    assert _suffix_bounds(groups) == ([3, 2, 1, 0], [3, 2, None, None])
    for budget in range(1, 12):
        frontier = _pareto_frontier(groups, 2, budget, 32, require_packed=True)
        actual = [(s.bytes, s.score, s.picks) for s in frontier]
        assert actual == _brute_force(groups, 2, budget, require_packed=True)
        joint = _joint_allocations(groups, 2, budget, 32, require_packed=True)
        assert {state.picks for state in joint} == {
            tuple(choice.option for choice in row)
            for row in product(*groups)
            if any(choice.fit_mse is not None for choice in row)
            and 2 + sum(choice.tensor_bytes for choice in row) <= budget
        }


@pytest.mark.parametrize("search", [_joint_allocations, _pareto_frontier])
def test_unaffordable_suffix_is_pruned_before_frontier_limit(search):
    groups = [
        [_candidate("dense", 1, 0), PrecisionCandidate("first", ("p",), 2, 0.7, 0.0)],
        [_candidate("dense", 1, 0), PrecisionCandidate("second", ("q",), 20, 0.1, 0.0)],
    ]
    assert _suffix_bounds(groups) == ([2, 1, 0], [3, 20, None])
    exact = list(search(groups, 0, 3, 1, require_packed=True))
    assert [s.picks for s in exact] == [("first", "dense")]
    assert not list(search(groups, 0, 2, 1, require_packed=True))
    assert not list(search([[_candidate("dense", 1, 0)]], 0, 3, 1, require_packed=True))


@pytest.mark.parametrize("search", ["pareto", "joint"])
def test_checkpoint_search_skips_dense_baseline_before_counting_trials(search):
    model = nn.Sequential(nn.Linear(1, 1, bias=False))
    options = {"0": {"dense": None, "packed": LayerCalibrationOptions(group_size=1)}}
    result = plan_precision_budget(
        model,
        options,
        [torch.ones(1, 1)],
        [torch.full((2, 1), 1.5)],
        max_model_bytes=5,
        max_checkpoint_bytes=4096,
        search=search,
        max_trials=1,
        workload="one publishable assignment",
    )
    assert result.allocation == {"0": "packed"}
    assert result.measured_model_bytes == 5
    assert result.allocations_considered == 1
    assert result.measured_checkpoint_bytes == result.trials[0].checkpoint_bytes
    assert result.measured_checkpoint_bytes < 4096


@pytest.mark.parametrize("budget", range(2, 19))
def test_exact_pareto_frontier_matches_independent_cartesian_search(budget):
    groups = [
        [_candidate("a", 2, 6), _candidate("b", 4, 4), _candidate("c", 7, 0)],
        [_candidate("a", 1, 6), _candidate("b", 3, 2), _candidate("c", 3, 2)],
        [_candidate("a", 2, 7), _candidate("b", 5, 3), _candidate("c", 6, 0)],
    ]
    result = _pareto_frontier(groups, fixed_bytes=2, budget=budget, limit=128)
    assert [
        (state.bytes, state.score, state.picks) for state in result
    ] == _brute_force(
        groups,
        2,
        budget,
    )


def test_frontier_cap_fails_instead_of_approximating_the_reported_optimum():
    groups = [
        [
            _candidate("small", 1, 2),
            _candidate("medium", 2, 1),
            _candidate("large", 3, 0),
        ]
    ]
    with pytest.raises(ValueError, match="Pareto frontier exceeded 2 states"):
        _pareto_frontier(groups, fixed_bytes=0, budget=3, limit=2)


class TinyBudgetBlock(nn.Module):
    def __init__(self, seed=1010):
        super().__init__()
        self.first = nn.Linear(8, 8)
        self.alias = self.first
        self.second = nn.Linear(8, 4)
        self.skip = nn.Linear(8, 4, bias=False)
        self.other_skip = nn.Linear(8, 4, bias=False)
        self.other_skip.weight = self.skip.weight
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.uniform_(-0.4, 0.4, generator=rng)

    def forward(self, inputs):
        active = (self.first(inputs) + self.alias(input=inputs * 0.25)).tanh()
        return {
            "prediction": self.second(active)
            + 0.1 * self.skip(inputs)
            + 0.05 * self.other_skip(inputs)
        }


def _fixtures():
    rng = torch.Generator().manual_seed(20)
    fit, rank, held = [[torch.randn(7, 8, generator=rng)] for _ in range(3)]
    groups = {
        name: {
            "w4a8": LayerCalibrationOptions(group_size=8),
            "w8a4": LayerCalibrationOptions(bits=8, group_size=8, activation_bits=4),
        }
        for name in ("first", "second")
    }
    return groups, fit, rank, held


def _tensor_bytes(model):
    tensors = {
        id(tensor): tensor for tensor in chain(model.parameters(), model.buffers())
    }
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


def _prediction(result):
    return result["prediction"]


def test_layout_prices_dense_aliases_without_copy_or_forward(monkeypatch):
    model = TinyBudgetBlock().eval()
    groups, *_ = _fixtures()
    groups["first"]["full"] = groups["second"]["full"] = None
    versions = [tensor._version for tensor in model.parameters()]

    def unexpected(*args, **kwargs):
        pytest.fail("Estimation must only inspect the model layout")

    monkeypatch.setattr(TinyBudgetBlock, "forward", unexpected)
    monkeypatch.setattr(TinyBudgetBlock, "__deepcopy__", unexpected, raising=False)
    assert estimate_precision_budget(model, groups) == PrecisionBudgetEstimate(
        original_model_bytes=560,
        fixed_model_bytes=128,
        minimum_model_bytes=272,
        maximum_model_bytes=560,
        fit_round_bytes=(8192, 8192),
        layer_bytes={
            "first": {"full": 288, "w4a8": 96, "w8a4": 128},
            "second": {"full": 144, "w4a8": 48, "w8a4": 64},
        },
    )
    assert versions == [tensor._version for tensor in model.parameters()]
    assert model.first is model.alias


def test_round_costs_follow_actual_reservoir_allocations(monkeypatch):
    from slatequant import model_calibration

    groups, fit, rank, _ = _fixtures()
    groups["second"] = {
        "dense": None,
        "peaks": LayerCalibrationOptions(
            keep=1, group_size=8, residual_selection="activation-peak"
        ),
    }
    model = TinyBudgetBlock().eval()
    estimate = estimate_precision_budget(model, groups, max_rows=9)
    assert estimate.fit_round_bytes == (32 * 19, 32 * 9)
    assert estimate.sample_capacity_bytes == 32 * 19
    observed = []
    original = model_calibration._ActivationReservoir

    def measure(*args, **kwargs):
        reservoir = original(*args, **kwargs)
        peaks = 0 if reservoir.peaks is None else reservoir.peaks.nbytes
        observed.append(reservoir.values.nbytes + peaks)
        return reservoir

    monkeypatch.setattr(model_calibration, "_ActivationReservoir", measure)
    plan_precision_budget(
        model,
        groups,
        fit,
        rank,
        max_model_bytes=estimate.maximum_model_bytes,
        max_rows=9,
        workload="row storage",
        output=_prediction,
    )
    assert (sum(observed[:2]), *observed[2:]) == estimate.fit_round_bytes


def test_dense_only_layout_needs_no_fit_reservoir():
    model = TinyBudgetBlock().eval()
    layout = estimate_precision_budget(model, {"second": {"full": None}})
    assert layout.fit_round_bytes == ()
    assert layout.sample_capacity_bytes == 0
    assert layout.minimum_model_bytes == layout.original_model_bytes
    with pytest.raises(ValueError, match="Sample capacity"):
        estimate_precision_budget(model, {"second": {"full": None}}, max_rows=0)


@pytest.mark.parametrize("limit", [0, 304])
def test_search_report_is_independent_without_copying_model_storage(monkeypatch, limit):
    groups, fit, rank, held = _fixtures()
    result = plan_precision_budget(
        TinyBudgetBlock(),
        groups,
        fit,
        rank,
        max_model_bytes=limit,
        workload="export",
        output=_prediction,
        held_out_batches=held,
    )

    def unexpected(*args):
        pytest.fail("Report serialization must not copy model weights")

    monkeypatch.setattr(torch.Tensor, "__deepcopy__", unexpected)
    monkeypatch.setattr(TinyBudgetBlock, "__deepcopy__", unexpected, raising=False)
    report = result.report()
    assert "model" not in report and "projections" not in report
    assert report["status"] == ("selected" if limit else "infeasible")
    snapshot = json.loads(json.dumps(report, allow_nan=False))
    if limit:
        assert snapshot["candidates"]["first"][0]["paths"] == ["alias", "first"]
        assert snapshot["trials"][0]["allocation"] == result.trials[0].allocation
        report["allocation"].clear()
        report["ranking_report"]["error"].clear()
        assert result.allocation
        assert result.ranking_report["error"]
    else:
        assert not snapshot["trials"]


@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
@pytest.mark.parametrize("bits", [4, 8])
def test_layout_matches_fitted_storage_for_padded_residual_weights(bits, sparsity):
    model = nn.Sequential(nn.Linear(11, 5, bias=False)).eval()
    option = LayerCalibrationOptions(
        bits=bits, group_size=8, sparsity=sparsity, keep=2, activation_bits=4
    )
    groups = {"0": {"compressed": option}}
    estimate = estimate_precision_budget(model, groups)
    data = torch.arange(22).float().reshape(2, 11)
    result = plan_precision_budget(
        model,
        groups,
        [data],
        [data.flip(0)],
        max_model_bytes=estimate.minimum_model_bytes,
        workload="planned tensor bytes",
    )
    assert estimate.maximum_model_bytes == estimate.minimum_model_bytes
    assert estimate.original_model_bytes == 11 * 5 * 4
    assert estimate.layer_bytes["0"]["compressed"] == _tensor_bytes(result.model)
    assert result.measured_model_bytes == estimate.minimum_model_bytes


def test_layout_rejects_mutable_training_state_and_ambiguous_layer_paths():
    model = TinyBudgetBlock()
    groups, *_ = _fixtures()
    with pytest.raises(ValueError, match="evaluation mode"):
        estimate_precision_budget(model, groups)
    assert model.training
    with pytest.raises(ValueError, match="tied module"):
        estimate_precision_budget(model.eval(), {**groups, "alias": groups["first"]})
    with pytest.raises(ValueError, match="shares a parameter"):
        estimate_precision_budget(model, {"skip": groups["first"]})


def test_real_budget_allocation_counts_aliases_and_unselected_ties_once(tmp_path):
    model = TinyBudgetBlock()
    model.alias.eval()
    modes = [module.training for module in model.modules()]
    snapshot = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    groups, fit, rank, held = _fixtures()
    result = plan_precision_budget(
        model,
        groups,
        fit,
        rank,
        max_model_bytes=304,
        workload="tiny",
        held_out_batches=held,
        output=_prediction,
        seed=55,
    )
    assert result.feasible and result.status == "selected"
    assert result.minimum_model_bytes == 272
    assert result.fixed_model_bytes == 128
    assert result.measured_model_bytes == _tensor_bytes(result.model) <= 304
    assert result.original_model_bytes == _tensor_bytes(model)
    assert result.model.first is result.model.alias
    assert result.model.skip.weight is result.model.other_skip.weight
    assert result.candidates["first"][0].paths == ("alias", "first")
    assert (
        min(trial.model_ranking_mse for trial in result.trials)
        == result.ranking_report["error"]["mean_squared_error"]
    )
    assert [module.training for module in model.modules()] == modes
    assert isinstance(model.first, nn.Linear)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, snapshot[name], atol=0, rtol=0)

    path = tmp_path / "budget.sqpack"
    save_bundle(path, result.projections)
    restored = load_bundle(path)
    bound = deepcopy(model).eval()
    plan_projection_bindings(bound, restored).apply()
    assert _tensor_bytes(bound) == result.measured_model_bytes
    with torch.no_grad():
        expected = _prediction(model(held[0])).numpy().astype(np.float64)
        actual = _prediction(bound(held[0])).numpy().astype(np.float64)
        torch.testing.assert_close(
            _prediction(bound(held[0])), _prediction(result.model(held[0]))
        )
    assert result.held_out_report["error"]["mean_squared_error"] == pytest.approx(
        np.square(actual - expected).mean()
    )


def test_budget_oracle_impossible_without_reading_data_and_gate_withholds_model():
    groups, fit, rank, held = _fixtures()
    model = TinyBudgetBlock()

    def invalid_stream():
        raise AssertionError(
            "A known impossible budget should never consume this stream"
        )
        yield

    impossible = plan_precision_budget(
        model,
        groups,
        invalid_stream(),
        invalid_stream(),
        max_model_bytes=271,
        workload="tiny",
        output=_prediction,
    )
    assert impossible.status == "infeasible" and impossible.feasible is False
    assert (
        impossible.minimum_model_bytes == 272
        and impossible.measured_model_bytes is None
    )
    assert (
        impossible.model is None
        and not impossible.projections
        and not impossible.trials
    )

    rejected = plan_precision_budget(
        model,
        groups,
        fit,
        rank,
        max_model_bytes=304,
        workload="tiny",
        held_out_batches=held,
        max_held_out_mse=0.0,
        output=_prediction,
    )
    assert rejected.status == "held_out_rejected" and rejected.feasible
    assert rejected.held_out_report["error"]["mean_squared_error"] > 0.0
    assert rejected.measured_model_bytes <= 304
    assert rejected.model is None and not rejected.projections


def test_retained_dense_option_and_fit_rank_held_out_use_distinct_bounded_streams():
    model = TinyBudgetBlock()
    groups, fit, rank, held = _fixtures()
    pinned = {"first": {"retain": None}, "second": {"retain": None}}

    def exactly_one(items):
        yield items[0]
        raise AssertionError("A bounded stream should end after one batch")

    result = plan_precision_budget(
        model,
        pinned,
        exactly_one(fit),
        exactly_one(rank),
        max_model_bytes=_tensor_bytes(model),
        max_batches=1,
        workload="retained",
        held_out_batches=exactly_one(held),
        output=_prediction,
    )
    assert result.allocation == {"first": "retain", "second": "retain"}
    assert result.measured_model_bytes == result.original_model_bytes
    assert result.model is not model and not result.projections
    assert result.held_out_report["output_values"] == 7 * 4
    assert result.held_out_report["error"]["mean_squared_error"] == 0.0

    with pytest.raises(ValueError, match="separate streams"):
        plan_precision_budget(
            model, groups, fit, fit, max_model_bytes=999, workload="same"
        )


def test_shared_layer_and_parameter_conflicts_are_rejected_before_any_forward():
    model = TinyBudgetBlock()
    groups, fit, rank, _ = _fixtures()
    with pytest.raises(ValueError, match="tied module"):
        plan_precision_budget(
            model,
            {**groups, "alias": groups["first"]},
            fit,
            rank,
            max_model_bytes=500,
            workload="duplicate",
        )
    with pytest.raises(ValueError, match="shares a parameter"):
        plan_precision_budget(
            model,
            {"skip": groups["first"]},
            fit,
            rank,
            max_model_bytes=500,
            workload="tied weight",
        )
    model.register_buffer("mirrored_selected_weight", model.first.weight)
    with pytest.raises(ValueError, match="shares a registered tensor"):
        plan_precision_budget(
            model,
            groups,
            fit,
            rank,
            max_model_bytes=500,
            workload="registered alias",
        )


class AliasedDeepcopy(TinyBudgetBlock):
    def __deepcopy__(self, memo):
        return self


def test_model_copy_that_weakens_isolation_is_rejected():
    model = AliasedDeepcopy()
    groups, fit, rank, _ = _fixtures()
    with pytest.raises(ValueError, match="isolate registered tensors"):
        plan_precision_budget(
            model, groups, fit, rank, max_model_bytes=500, workload="aliased copy"
        )
    assert model.training and isinstance(model.first, nn.Linear)


def test_stream_snapshots_recycled_batches_and_rejects_non_cpu_values():
    reusable = torch.zeros(1, 8)

    def rows():
        for value in (1, 2):
            reusable.fill_(value)
            yield {"features": reusable}

    first, second = _bounded_batches(rows(), 2, "fit")
    torch.testing.assert_close(first["features"], torch.ones_like(reusable))
    torch.testing.assert_close(second["features"], torch.full_like(reusable, 2))
    assert first["features"].data_ptr() != reusable.data_ptr()
    with pytest.raises(ValueError, match="ranking batch 1 must use CPU tensors"):
        _bounded_batches([{"nested": [torch.ones(1, device="meta")]}], 1, "ranking")


def test_sparse_budget_counts_masks_scales_codes_and_bias():
    random = torch.Generator().manual_seed(928)
    model = nn.Sequential(nn.Linear(8, 4))
    fit, rank, held = ([torch.randn(6, 8, generator=random)] for _ in range(3))
    options = LayerCalibrationOptions(bits=4, group_size=8, sparsity="2:4")
    result = plan_precision_budget(
        model,
        {"0": {"2:4": options}},
        fit,
        rank,
        max_model_bytes=44,
        workload="sparse accounting",
        held_out_batches=held,
    )
    assert result.status == "selected"
    assert result.measured_model_bytes == result.minimum_model_bytes == 44
    assert result.model is not None
    assert _tensor_bytes(result.model) == 44
    assert result.held_out_report["output_values"] == 24


@pytest.mark.parametrize(
    ("overrides", "message", "expected"),
    [
        ({"max_model_bytes": -1}, "budget must be nonnegative", ValueError),
        ({"max_held_out_mse": 0.1}, "gate requires held-out inputs", ValueError),
        ({"output": "output"}, "adapters must be callable", TypeError),
        ({"seed": -1}, "seed must be nonnegative", ValueError),
    ],
)
def test_budget_configuration_errors_precede_calibration(overrides, message, expected):
    model = nn.Sequential(nn.Linear(8, 4))

    def never_read():
        raise AssertionError("invalid configurations must not consume input batches")
        yield

    arguments = {"max_model_bytes": 100, "workload": "validation", **overrides}
    with pytest.raises(expected, match=message):
        plan_precision_budget(
            model, {"0": {"dense": None}}, never_read(), never_read(), **arguments
        )


class SharedStatelessModule(nn.Identity):
    def __deepcopy__(self, memo):
        return self


class SharedParameterStorage(nn.Sequential):
    def __deepcopy__(self, memo):
        layer = nn.Linear(8, 4)
        layer.weight = nn.Parameter(self[0].weight.detach())
        return nn.Sequential(layer)


@pytest.mark.parametrize(
    ("model", "resource"),
    [
        (nn.Sequential(nn.Linear(8, 4), SharedStatelessModule()), "registered modules"),
        (SharedParameterStorage(nn.Linear(8, 4)), "tensor storage"),
    ],
)
def test_budget_rejects_shared_state_between_original_and_its_copy(model, resource):
    was_training = tuple(module.training for module in model.modules())
    with pytest.raises(ValueError, match=f"must isolate {resource}"):
        plan_precision_budget(
            model,
            {"0": {"dense": None}},
            [],
            [],
            max_model_bytes=1024,
            workload="copy isolation",
        )
    assert tuple(module.training for module in model.modules()) == was_training
