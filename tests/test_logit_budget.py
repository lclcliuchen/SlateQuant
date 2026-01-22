from copy import deepcopy
from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    calibrate_projection,
    load_model_checkpoint,
    plan_precision_budget,
    plan_projection_bindings,
    save_model_checkpoint,
)
from slatequant.budget import PrecisionCandidate, _joint_allocations


class CoupledLogits(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.primary = nn.Linear(8, 4)
        self.primary_alias = self.primary
        self.parallel = nn.Linear(8, 4)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.primary.weight.uniform_(-0.75, 0.75, generator=generator)
            self.primary.bias.uniform_(-0.25, 0.25, generator=generator)
            self.parallel.load_state_dict(self.primary.state_dict())

    def forward(self, rows):
        return rows[..., :4] + (self.primary_alias(rows) - self.parallel(rows))


def options():
    return {
        "primary": {
            "a4": LayerCalibrationOptions(group_size=8, activation_bits=4),
            "a8": LayerCalibrationOptions(group_size=8, activation_bits=8),
        },
        "parallel": {"a4": LayerCalibrationOptions(group_size=8, activation_bits=4)},
    }


def rows():
    generator = torch.Generator().manual_seed(8309)
    return [torch.randn(13, 8, generator=generator) for _ in range(3)]


def score(dense, packed):
    left, right = dense.detach().double().numpy(), packed.detach().double().numpy()
    left = left - left.max(-1, keepdims=True)
    right = right - right.max(-1, keepdims=True)
    left -= np.log(np.exp(left).sum(-1, keepdims=True))
    right -= np.log(np.exp(right).sum(-1, keepdims=True))
    return np.mean(np.sum(np.exp(left) * (left - right), axis=-1))


def test_joint_precision_finds_exact_cancellation_with_an_actual_file_budget(tmp_path):
    model = CoupledLogits(201)
    fit, ranking, held = rows()
    layer_options = options()
    source = model.primary.weight.detach().clone()
    candidate_scores = {}
    measured_bytes = set()
    for label, precision in layer_options["primary"].items():
        allocation = deepcopy(model).eval()
        projections = {
            name: calibrate_projection(
                allocation.get_submodule(name).weight,
                fit,
                bias=allocation.get_submodule(name).bias,
                group_size=8,
                activation_bits=selected.activation_bits,
            ).projection
            for name, selected in (
                ("primary", precision),
                ("parallel", layer_options["parallel"]["a4"]),
            )
        }
        plan_projection_bindings(allocation, projections).apply()
        archive = tmp_path / f"{label}.qmc"
        save_model_checkpoint(archive, allocation)
        measured_bytes.add(archive.stat().st_size)
        candidate_scores[label] = score(model(ranking), allocation(ranking))
    assert len(measured_bytes) == 1
    cap = measured_bytes.pop()
    assert candidate_scores["a4"] == 0 < candidate_scores["a8"]
    parameters = {
        "max_model_bytes": 96,
        "max_checkpoint_bytes": cap,
        "workload": "controlled-logits",
        "held_out_batches": [held],
    }
    pareto = plan_precision_budget(model, layer_options, [fit], [ranking], **parameters)
    joint = plan_precision_budget(
        model,
        layer_options,
        [fit],
        [ranking],
        search="joint",
        ranking_metric="logit_kl",
        **parameters,
    )
    assert pareto.allocation == {"parallel": "a4", "primary": "a8"}
    assert joint.allocation == {"parallel": "a4", "primary": "a4"}
    assert (
        joint.search_complete and joint.allocations_considered == len(joint.trials) == 2
    )
    assert joint.trials[0].ranking_score == pytest.approx(
        candidate_scores["a8"], abs=2e-16
    )
    assert joint.ranking_report["logits"] == {
        "mean_kl_divergence": 0.0,
        "rows": 13,
        "top1_agreement": 1.0,
    }
    assert joint.held_out_report["error"]["mean_squared_error"] == 0
    assert pareto.held_out_report["error"]["mean_squared_error"] > 0
    path = tmp_path / "selected.qmc"
    save_model_checkpoint(path, joint.model)
    assert path.stat().st_size == joint.measured_checkpoint_bytes == cap
    restored = load_model_checkpoint(path, CoupledLogits(909))
    assert restored.primary is restored.primary_alias
    torch.testing.assert_close(restored(held), model(held), atol=0, rtol=0)
    torch.testing.assert_close(model.primary.weight, source, atol=0, rtol=0)
    assert model.training and isinstance(model.primary, nn.Linear)

    reversed_options = {
        name: dict(reversed(tuple(group.items())))
        for name, group in reversed(tuple(layer_options.items()))
    }
    repeat = plan_precision_budget(
        model,
        reversed_options,
        [fit],
        [ranking],
        search="joint",
        ranking_metric="logit_kl",
        **parameters,
    )
    assert repeat.allocation == joint.allocation and repeat.trials == joint.trials
    repeat_path = tmp_path / "repeated.qmc"
    save_model_checkpoint(repeat_path, repeat.model)
    assert repeat_path.read_bytes() == path.read_bytes()


def test_file_cap_exhaustion_distinguishes_a_truncated_search(tmp_path):
    fit, ranking, _ = rows()
    source = CoupledLogits(201)
    parameters = {
        "max_model_bytes": 96,
        "max_checkpoint_bytes": 1,
        "workload": "checked-file",
        "search": "joint",
    }
    exhausted = plan_precision_budget(
        source,
        options(),
        [fit],
        [ranking],
        max_trials=1,
        **parameters,
    )
    impossible = plan_precision_budget(
        source, options(), [fit], [ranking], **parameters
    )
    assert exhausted.status == "search_exhausted" and not exhausted.search_complete
    assert impossible.status == "checkpoint_infeasible" and impossible.search_complete
    assert (
        impossible.allocations_considered == 2 and exhausted.allocations_considered == 1
    )
    assert exhausted.model is impossible.model is None
    assert not list(tmp_path.iterdir())


def test_joint_search_preserves_every_tensor_feasible_equal_cost_choice():
    groups = [
        (
            PrecisionCandidate("a", ("first",), 4, 0.7, None),
            PrecisionCandidate("b", ("first",), 4, 0.2, None),
            PrecisionCandidate("c", ("first",), 8, 0.0, None),
        ),
        (
            PrecisionCandidate("d", ("second",), 3, 0.5, None),
            PrecisionCandidate("e", ("second",), 7, 0.1, None),
        ),
    ]
    expected = {
        tuple(choice.option for choice in picks): (
            2 + sum(choice.tensor_bytes for choice in picks)
        )
        for picks in product(*groups)
        if 2 + sum(choice.tensor_bytes for choice in picks) <= 13
    }
    checked = list(_joint_allocations(groups, 2, 13, 10))
    assert {row.picks: row.bytes for row in checked} == expected
    assert len(expected) == len(checked) == 5
    with pytest.raises(ValueError, match="frontier exceeded"):
        list(_joint_allocations(groups, 2, 13, 1))


def test_logit_ranking_requires_multiple_finite_classes():
    fit, ranking, _ = rows()
    with pytest.raises(ValueError, match="at least two classes"):
        plan_precision_budget(
            CoupledLogits(201),
            options(),
            [fit],
            [ranking],
            max_model_bytes=96,
            workload="scalar",
            search="joint",
            ranking_metric="logit_kl",
            output=lambda actual: actual[..., :1],
        )
