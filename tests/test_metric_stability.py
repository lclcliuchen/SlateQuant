from copy import deepcopy
from decimal import Decimal, localcontext

import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    PackedProjection,
    evaluate_calibrated_model,
    plan_precision_budget,
    plan_projection_bindings,
)


class ScaledLinear(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.projection = nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            self.projection.weight.copy_(torch.tensor([[0.13, 0.37, 0.64, 1.0]]))
        self.scale = scale

    def forward(self, rows):
        return self.projection(rows).double() * self.scale


@pytest.fixture
def rows():
    return torch.tensor(
        [[1.0, 1.0, 1.0, 1.0], [1.0, 0.5, -0.8, -0.2], [0.3, 0.4, 0.5, 0.6]]
    )


def packed_projections(model):
    projection = PackedProjection.from_weight(model.projection.weight, group_size=4)
    return {"projection": projection}


def expected_errors(model, projections, batches):
    candidate = deepcopy(model).eval()
    plan_projection_bindings(candidate, projections).apply()
    with torch.no_grad():
        expected = torch.cat([model(batch) for batch in batches]).flatten().tolist()
        actual = torch.cat([candidate(batch) for batch in batches]).flatten().tolist()
    with localcontext() as context:
        context.prec = 80
        reference = [Decimal.from_float(value) for value in expected]
        delta = [
            abs(Decimal.from_float(value) - target)
            for value, target in zip(actual, reference, strict=True)
        ]
        squared = sum(value * value for value in delta)
        reference_squared = sum(value * value for value in reference)
        return {
            "mean_absolute_error": float(sum(delta) / len(delta)),
            "mean_squared_error": float(squared / len(delta)),
            "max_absolute_error": float(max(delta)),
            "relative_l2_error": float((squared / reference_squared).sqrt()),
        }


@pytest.mark.parametrize("scale", [1.0, 1e-159, 1e-170, 1e-310, 1e154, 2e155])
def test_model_error_matches_decimal_reference_across_scales(rows, scale):
    model = ScaledLinear(scale).eval()
    projections = packed_projections(model)
    batches = [rows[:1], rows[2:], rows[1:2]]
    expected = expected_errors(model, projections, batches)

    for ordered in (batches, batches[::-1]):
        report = evaluate_calibrated_model(
            model, projections, ordered, workload="scale"
        )
        assert report["batches"] == report["output_values"] == 3
        assert report["error"]["violations"] == 3
        for key, value in expected.items():
            assert report["error"][key] == pytest.approx(value, rel=1e-12, abs=0.0)


def test_model_error_rejects_unrepresentable_mse(rows):
    model = ScaledLinear(2e156).eval()
    with pytest.raises(ValueError, match="Model error metrics exceed float64 range"):
        evaluate_calibrated_model(
            model, packed_projections(model), [rows], workload="overflow"
        )


def budget_result(model, rows, threshold, output=None):
    return plan_precision_budget(
        model,
        {"projection": {"w4": LayerCalibrationOptions(group_size=4)}},
        [rows * 0.7],
        [rows * 1.3],
        max_model_bytes=1024,
        workload="buffer isolation",
        held_out_batches=[rows],
        max_held_out_mse=threshold,
        output=output,
    )


@pytest.mark.parametrize(
    ("threshold", "status"),
    [(0.0, "held_out_rejected"), (0.001, "held_out_rejected"), (0.01, "selected")],
)
def test_reused_output_buffer_preserves_budget_metrics_and_gate(
    rows, threshold, status
):
    model = ScaledLinear(1.0).eval()
    scratch = torch.empty((len(rows), 1), dtype=torch.float64)
    fresh = budget_result(model, rows, threshold, output=lambda output: output.clone())
    reused = budget_result(model, rows, threshold, output=scratch.copy_)
    assert fresh.held_out_report["error"]["mean_squared_error"] > 0.0
    assert reused.ranking_report == fresh.ranking_report
    assert reused.held_out_report == fresh.held_out_report
    assert reused.status == fresh.status == status
    assert (reused.model is not None) == (status == "selected")


def test_zero_mse_gate_checks_nonzero_errors_when_squaring_rounds_to_zero(rows):
    result = budget_result(ScaledLinear(1e-170).eval(), rows, 0.0)
    error = result.held_out_report["error"]
    assert error["mean_squared_error"] == 0.0
    assert error["max_absolute_error"] > 0.0
    assert result.status == "held_out_rejected"
    assert result.model is None and not result.projections


def test_zero_mse_gate_accepts_exact_zero_outputs(rows):
    result = budget_result(ScaledLinear(1.0).eval(), torch.zeros_like(rows), 0.0)
    error = result.held_out_report["error"]
    assert result.status == "selected"
    assert result.model is not None
    assert error["mean_squared_error"] == error["max_absolute_error"] == 0.0
    assert error["relative_l2_error"] is None
