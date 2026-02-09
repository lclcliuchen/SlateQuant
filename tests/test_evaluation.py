import pytest
import torch
from torch.nn import functional as F

from slatequant import PackedProjection, evaluate_projection


def test_evaluation_measures_actual_errors_across_batches_and_reports_payload():
    weights = torch.tensor([[7.0, 3.4, -1.2]])
    inputs = torch.eye(3).unsqueeze(0)
    projection = PackedProjection.from_weight(weights, group_size=3)
    report = evaluate_projection(
        projection, weights, inputs, workload="basis", atol=0.25, batch_rows=1
    )
    reference = F.linear(inputs.double(), weights.double())
    error = (projection(inputs).double() - reference).abs()

    assert report["workload"] == "basis"
    assert report["input_rows"] == 3
    assert report["output_values"] == 3
    assert report["error"]["mean_absolute_error"] == pytest.approx(error.mean().item())
    assert report["error"]["mean_squared_error"] == pytest.approx(
        error.square().mean().item()
    )
    assert report["error"]["max_absolute_error"] == pytest.approx(error.max().item())
    assert report["error"]["relative_l2_error"] == pytest.approx(
        (error.norm() / reference.norm()).item(),
    )
    assert report["error"]["violations"] == 1
    assert report["error"]["within_tolerance"] is False
    assert report["error"]["tolerance_bands"] == {
        "up_to_0.25x": 1,
        "0.25x_to_0.5x": 0,
        "0.5x_to_1x": 1,
        "1x_to_2x": 1,
        "over_2x": 0,
    }
    assert report["storage"]["packed_payload_bytes"] == 6
    assert report["storage"]["dense_float32_payload_bytes"] == 12
    assert report["storage"]["packed_to_dense_ratio"] == 0.5


def test_evaluation_can_report_row_and_output_error_diagnostics():
    weights = torch.tensor([[7.0, 3.4], [-1.2, 2.5]])
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]])
    projection = PackedProjection.from_weight(weights, group_size=2)
    report = evaluate_projection(
        projection,
        weights,
        inputs,
        workload="diagnostics",
        batch_rows=2,
        diagnostics=True,
    )
    reference = F.linear(inputs.double(), weights.double())
    error = (projection(inputs).double() - reference).abs()
    row_errors = error.amax(dim=1)
    output_errors = error.mean(dim=0)
    output_maxima = error.amax(dim=0)
    diagnostics = report["diagnostics"]
    quantiles = {"p50": 0.5, "p90": 0.9, "p95": 0.95, "p99": 0.99}
    assert diagnostics["row_max_absolute_error_quantiles"] == pytest.approx(
        {
            name: torch.quantile(row_errors, value).item()
            for name, value in quantiles.items()
        }
    )
    assert diagnostics["output_mean_absolute_error_quantiles"] == pytest.approx(
        {
            name: torch.quantile(output_errors, value).item()
            for name, value in quantiles.items()
        }
    )
    row_order = torch.argsort(row_errors, descending=True, stable=True)[:5]
    assert [item["row"] for item in diagnostics["worst_rows"]] == [
        int(index) for index in row_order
    ]
    for item, index in zip(diagnostics["worst_rows"], row_order, strict=True):
        assert item["max_absolute_error"] == pytest.approx(row_errors[index].item())
    output_order = torch.argsort(output_errors, descending=True, stable=True)[:5]
    assert [item["output"] for item in diagnostics["worst_outputs"]] == [
        int(index) for index in output_order
    ]
    for item, index in zip(diagnostics["worst_outputs"], output_order, strict=True):
        assert item["mean_absolute_error"] == pytest.approx(output_errors[index].item())
        assert item["max_absolute_error"] == pytest.approx(
            output_maxima[index].item()
        )
    assert "diagnostics" not in evaluate_projection(
        projection, weights, inputs, workload="diagnostics"
    )


def test_evaluation_rejects_non_boolean_diagnostics():
    weights = torch.ones(2, 2)
    projection = PackedProjection.from_weight(weights)
    with pytest.raises(TypeError, match="diagnostics"):
        evaluate_projection(
            projection,
            weights,
            torch.ones(1, 2),
            workload="diagnostics",
            diagnostics=1,
        )


def test_evaluation_handles_stored_and_reference_bias_and_counts_residual_bytes():
    weights = torch.tensor([[7.0, 1.0]])
    projection = PackedProjection.from_weight(
        weights,
        residual_columns=(1,),
        bias=torch.ones(1),
        group_size=2,
    )
    inputs = torch.tensor([[0.0, 1.0]])
    stored = evaluate_projection(projection, weights, inputs, workload="stored")
    override = evaluate_projection(
        projection, weights, inputs, workload="override", bias=torch.zeros(1), rtol=0.5
    )

    assert stored["error"]["mean_squared_error"] == 0.0
    assert override["error"]["mean_squared_error"] == 1.0
    assert override["error"]["tolerance_bands"]["1x_to_2x"] == 1
    assert override["storage"]["packed_breakdown_bytes"] == {
        "codes": 1,
        "scales": 4,
        "residual_indices": 8,
        "residual_weights": 4,
        "bias": 4,
    }
    assert override["storage"]["packed_payload_bytes"] == 21
    assert override["storage"]["dense_float32_payload_bytes"] == 12


def test_zero_reference_has_an_undefined_relative_error_and_an_exact_tolerance():
    weights = torch.zeros(2, 3)
    projection = PackedProjection.from_weight(weights)
    report = evaluate_projection(projection, weights, torch.ones(4, 3), workload="zero")

    assert report["error"]["relative_l2_error"] is None
    assert report["error"]["tolerance"] == {"atol": 0.0, "rtol": 0.0}
    assert report["error"]["within_tolerance"] is True
    assert report["error"]["tolerance_bands"]["up_to_0.25x"] == 8


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"workload": " "}, "nonempty name"),
        ({"atol": float("inf")}, "Absolute tolerance"),
        ({"rtol": -1}, "Relative tolerance"),
        ({"batch_rows": 0}, "batch size must be positive"),
        ({"bias": torch.zeros(2)}, "one value per projection output"),
    ],
)
def test_evaluation_rejects_invalid_workload_options(options, message):
    weights = torch.ones(1, 2)
    projection = PackedProjection.from_weight(weights)
    default_options = {"workload": "test"}
    with pytest.raises(ValueError, match=message):
        evaluate_projection(
            projection, weights, torch.ones(1, 2), **(default_options | options)
        )


def test_evaluation_rejects_nonfinite_output_and_reference_shape_mismatch():
    weights = torch.tensor([[1e38, 1e38]])
    projection = PackedProjection.from_weight(weights)
    with pytest.raises(ValueError, match="Reference weight"):
        evaluate_projection(projection, weights.T, weights, workload="mismatch")
    with pytest.raises(ValueError, match="non-finite output"):
        evaluate_projection(projection, weights, weights, workload="overflow")


@pytest.mark.parametrize(
    "name", ["cuda_quantize", "cuda_tiled", "cuda_mma", "fuse_cuda_epilogue"]
)
def test_evaluate_rejects_cuda_switches_on_cpu_and_non_boolean_arguments(name):
    weights = torch.ones(3, 8)
    projection = PackedProjection.from_weight(weights)
    x = torch.randn(5, 8)
    with pytest.raises(ValueError, match=f"{name} requires a CUDA projection"):
        evaluate_projection(projection, weights, x, workload="cpu", **{name: True})
    with pytest.raises(TypeError, match=name):
        evaluate_projection(projection, weights, x, workload="cpu", **{name: 1})
    assert "requested_cuda_options" not in evaluate_projection(
        projection, weights, x, workload="cpu", **{name: False}
    )
