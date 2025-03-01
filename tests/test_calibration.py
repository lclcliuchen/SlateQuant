import pytest
import torch
from torch.nn import functional as F

from quik import PackedProjection, calibrate_projection


def test_clipping_recovers_useful_small_weights_on_calibration_and_held_out_rows():
    weights = torch.tensor([[14.0, 1.0, 1.0, 1.0, 1.0]])
    samples = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]])
    held_out = torch.tensor([[0.0, 2.0, -2.0, 2.0, 2.0]])

    fitted = calibrate_projection(weights, samples, bits=4, group_size=5)

    assert fitted.weight_clip == 0.5
    assert fitted.baseline_mean_squared_error == 16.0
    assert fitted.mean_squared_error == 0.0
    assert fitted.projection.codes.numel() == 3
    torch.testing.assert_close(
        fitted.projection(held_out), F.linear(held_out, weights), atol=0, rtol=0
    )


def test_clipping_keeps_max_abs_when_the_calibration_signal_depends_on_the_peak():
    weights = torch.tensor([[14.0, 1.0, 1.0]])
    samples = torch.tensor([[[2.0, 0.0, 0.0], [-3.0, 0.0, 0.0]]])

    fitted = calibrate_projection(weights, samples, group_size=3, batch_rows=1)

    assert fitted.weight_clip == 1.0
    assert fitted.baseline_mean_squared_error == fitted.mean_squared_error == 0.0
    torch.testing.assert_close(
        fitted.projection(samples), F.linear(samples, weights), atol=0, rtol=0
    )


def test_reported_error_includes_quantized_activation_bias_and_residual_output():
    weights = torch.tensor([[3.0, 1.2, 700.0, 0.8], [-2.6, 2.1, -300.0, 0.6]])
    samples = torch.tensor([[2.0, -0.3, 4.0, 0.1], [1.0, 0.7, -2.3, 1.5]])
    bias = torch.tensor([1.5, -2.0])

    fitted = calibrate_projection(
        weights,
        samples,
        bias=bias,
        group_size=3,
        residual_columns=iter((2,)),
        batch_rows=1,
    )
    prediction = fitted.projection(samples).double()
    dense = F.linear(samples.double(), weights.double(), bias.double())

    assert fitted.projection.residual_columns.tolist() == [2]
    assert fitted.mean_squared_error == pytest.approx(
        (prediction - dense).square().mean().item()
    )
    assert fitted.mean_squared_error <= fitted.baseline_mean_squared_error


@pytest.mark.parametrize("clip", (0, -0.5, 1.1, float("nan"), True, "0.5"))
def test_pack_rejects_invalid_clipping(clip):
    with pytest.raises(ValueError, match="Weight clip"):
        PackedProjection.from_weight(torch.ones(1, 3), weight_clip=clip)


def test_calibration_validates_batch_size_shape_and_finite_outputs():
    weights = torch.tensor([[1e38, 1e38]])
    with pytest.raises(ValueError, match="batch size must be positive"):
        calibrate_projection(weights, torch.ones(1, 2), batch_rows=0)
    with pytest.raises(ValueError, match="nonempty row matching"):
        calibrate_projection(weights, torch.empty(0, 2))
    with pytest.raises(ValueError, match="No clipping candidate"):
        calibrate_projection(weights, torch.tensor([[1e38, 1e38]]))
