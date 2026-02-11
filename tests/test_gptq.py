import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from slatequant import (
    PackedProjection,
    _gptq,
    calibrate_projection,
    load_bundle,
    save_bundle,
)
from slatequant._gptq import _gptq_projection
from slatequant.model_calibration import LayerCalibrationOptions, calibrate_model


def decode_dense(layer):
    parts = []
    for group in range(layer.shape.groups):
        span = layer.shape.span(group)
        raw = layer.codes[:, group].numpy()
        if layer.shape.bits == 4:
            unsigned = np.stack((raw % 16, raw // 16), axis=-1).reshape(len(raw), -1)
        else:
            unsigned = raw
        unsigned = unsigned.astype(np.int64)
        shift = 1 << (layer.shape.bits - 1)
        signed = np.where(unsigned >= shift, unsigned - 2 * shift, unsigned)
        parts.append(signed[:, : span.stop - span.start])
        assert not signed[:, span.stop - span.start :].any()
    return np.concatenate(parts, axis=1)


def independent_codes(weight, activations, packed, damping, block_size):
    """Compute each constrained correction by solving the remaining Hessian."""
    codes = decode_dense(packed)
    features = [
        i
        for i in range(packed.shape.inputs)
        if i not in packed.residual_columns.tolist()
    ]
    scales = packed.scales.numpy()
    limit = (1 << (packed.shape.bits - 1)) - 1
    for start in range(0, len(features), block_size):
        block = features[start : start + block_size]
        live = [i for i in block if np.any(activations[:, i])]
        if len(live) < 2:
            continue
        samples = activations[:, live]
        moment = samples.T @ samples / len(samples)
        diagonal = np.diag(moment).mean()
        moment += np.eye(len(live)) * (damping * diagonal)
        adjusted = weight[:, live].copy()
        for index, feature in enumerate(live):
            step = scales[:, feature // packed.shape.group_size].astype(np.float64)
            rounded = np.clip(np.rint(adjusted[:, index] / step), -limit, limit)
            codes[:, feature] = rounded.astype(np.int64)
            following = index + 1
            if following < len(live):
                response = np.linalg.solve(
                    moment[following:, following:], moment[following:, index]
                )
                adjusted[:, following:] += np.outer(
                    adjusted[:, index] - rounded * step, response
                )
    return codes


@pytest.mark.parametrize("limit", [7, 127])
@pytest.mark.parametrize("mask_updates", [False, True])
def test_feature_major_feedback_matches_row_major_updates_bitwise(limit, mask_updates):
    generator = torch.Generator().manual_seed(9028)
    outputs, features = 13, 17
    expected = torch.randn(outputs, features, dtype=torch.float64, generator=generator)
    expected[0, :5] = torch.tensor([0.5, -0.5, 1.5, -1.5, -0.0], dtype=torch.float64)
    expected[1] *= 128
    updated = expected.T.contiguous()
    factor = (
        torch.randn(features, features, dtype=torch.float64, generator=generator).triu(
            1
        )
        / 16
    )
    factor.diagonal().copy_(torch.linspace(0.25, 3.25, features, dtype=torch.float64))
    scales = torch.linspace(1.0, 0.125, outputs, dtype=torch.float64)

    for column in range(features):
        keep = ((torch.arange(outputs) + column) % 3 != 0) if mask_updates else None
        value = expected[:, column]
        code = (value / scales).round().clamp(-limit, limit)
        if keep is not None:
            code.masked_fill_(~keep, 0)
        if column + 1 < features:
            correction = (value - code * scales) / factor[column, column]
            expected[:, column + 1 :].sub_(
                correction[:, None] * factor[column, column + 1 :]
            )

        actual = _gptq._feedback_column(updated, scales, factor, limit, column, keep)
        assert torch.equal(actual, code.to(torch.int8))
        assert torch.equal(
            updated.T.contiguous().view(torch.int64), expected.view(torch.int64)
        )


@pytest.mark.parametrize("bits", [4, 8])
def test_feedback_codes_match_independent_schur_solve_and_keep_packed_lattice(
    bits, tmp_path
):
    rng = torch.Generator().manual_seed(707)
    weight = torch.randn(3, 8, generator=rng) * 3
    inputs = torch.randn(17, 8, generator=rng)
    inputs[:, 3].add_(inputs[:, 2])
    inputs[:, 4].zero_()
    bias = torch.randn(3, generator=rng)
    original = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=3,
        weight_clip=0.75,
        bias=bias,
        residual_columns=(1, 5),
        activation_mode="affine",
    )
    before = original.codes.clone()

    fitted = _gptq_projection(
        weight, inputs, original, block_size=3, damping=0.02, batch_rows=4
    )
    expected = independent_codes(
        weight.numpy().astype(np.float64),
        inputs.numpy().astype(np.float64),
        original,
        0.02,
        3,
    )

    np.testing.assert_array_equal(decode_dense(fitted), expected)
    np.testing.assert_array_equal(
        decode_dense(fitted)[:, 4], decode_dense(original)[:, 4]
    )
    assert not decode_dense(fitted)[:, (1, 5)].any()
    torch.testing.assert_close(original.codes, before)
    torch.testing.assert_close(fitted.scales, original.scales, atol=0, rtol=0)
    torch.testing.assert_close(fitted.bias, bias, atol=0, rtol=0)
    torch.testing.assert_close(
        fitted.residual_weight, weight[:, [1, 5]], atol=0, rtol=0
    )
    bundle = tmp_path / "gptq.sqpack"
    save_bundle(bundle, {"head": fitted})
    restored = load_bundle(bundle)["head"]
    torch.testing.assert_close(restored.codes, fitted.codes, atol=0, rtol=0)
    torch.testing.assert_close(restored(inputs), fitted(inputs), atol=0, rtol=0)


@pytest.mark.parametrize("bits", [4, 8])
def test_feedback_compacts_scale_groups_across_a_gap(monkeypatch, bits):
    rng = torch.Generator().manual_seed(2807)
    weights = torch.randn(7, 133, generator=rng)
    rows = torch.randn(19, 133, generator=rng)
    active = {0, 1, 2, 3, 64, 128, 129, 132}
    rows[:, 64] = 0.0
    residual = tuple(i for i in range(133) if i not in active)
    original = PackedProjection.from_weight(
        weights, group_size=4, bits=bits, residual_columns=residual, weight_clip=0.875
    )
    fit = _gptq._fit_block
    calls = []

    def check_scales(source, steps, step_groups, inverse, limit):
        assert steps.is_contiguous() and steps.dtype == torch.float64
        torch.testing.assert_close(
            steps, original.scales.T[[0, 32, 33]].double(), rtol=0, atol=0
        )
        calls.append(step_groups)
        return fit(source, steps, step_groups, inverse, limit)

    monkeypatch.setattr(_gptq, "_fit_block", check_scales)
    result = _gptq_projection(
        weights, rows, original, block_size=8, damping=0.02, batch_rows=4
    )
    expected = independent_codes(
        weights.numpy().astype(np.float64),
        rows.numpy().astype(np.float64),
        original,
        0.02,
        8,
    )
    np.testing.assert_array_equal(decode_dense(result), expected)
    assert calls == [[0, 0, 0, 0, 1, 1, 2]]


@pytest.mark.parametrize(
    ("bits", "peak", "small", "expected_code"),
    [
        (4, 7.0, 2.4, 3),
        (8, 127.0, 31.4, 32),
    ],
)
def test_actual_calibration_improves_on_correlated_rows_and_can_regress_when_flipped(
    bits,
    peak,
    small,
    expected_code,
):
    weight = torch.tensor([[peak, small, small]])
    calibration = torch.tensor(
        [[-3.0, 1.0, 1.0], [3.0, 1.0, 1.0], [-3.0, -1.0, -1.0], [3.0, -1.0, -1.0]]
    )
    holdout = calibration.clone()
    holdout[:, 2].neg_()
    clip = calibrate_projection(weight, calibration, bits=bits, group_size=3)
    fitted = calibrate_projection(
        weight, calibration, bits=bits, group_size=3, weight_method="gptq"
    )
    assert fitted.weight_method == "gptq"
    assert (
        fitted.gptq_mean_squared_error
        == fitted.mean_squared_error
        < clip.mean_squared_error
    )
    assert fitted.clip_mean_squared_error == clip.mean_squared_error
    assert fitted.projection.scales.item() == clip.projection.scales.item() == 1.0
    assert decode_dense(fitted.projection)[0, 2] == expected_code
    target = F.linear(holdout, weight)
    assert (clip.projection(holdout) - target).square().mean().item() == 0.0
    assert (fitted.projection(holdout) - target).square().mean().item() > 0.9


def test_held_in_regression_selects_unchanged_clip_artifact():
    rng = torch.Generator().manual_seed(23)
    weight = torch.randn(2, 7, generator=rng) * 3
    inputs = torch.randn(5, 7, generator=rng)
    inputs[:, 3:].add_(inputs[:, :4].clone())
    clip = calibrate_projection(weight, inputs, group_size=4)
    result = calibrate_projection(weight, inputs, group_size=4, weight_method="gptq")
    assert result.weight_method == "clip"
    assert (
        result.mean_squared_error
        == result.clip_mean_squared_error
        == clip.mean_squared_error
    )
    assert result.gptq_mean_squared_error > result.clip_mean_squared_error
    torch.testing.assert_close(result.projection.codes, clip.projection.codes)


def test_zero_and_singular_hessian_paths_are_explicit():
    weight = torch.ones(1, 3)
    all_zero = calibrate_projection(
        weight, torch.zeros(4, 3), group_size=3, weight_method="gptq"
    )
    assert all_zero.weight_method == "clip"
    assert all_zero.gptq_mean_squared_error == all_zero.clip_mean_squared_error == 0.0

    singleton = calibrate_projection(
        weight,
        torch.ones(4, 3),
        group_size=3,
        weight_method="gptq",
        gptq_block_size=1,
    )
    assert singleton.weight_method == "clip"
    assert singleton.gptq_mean_squared_error == singleton.clip_mean_squared_error

    with pytest.raises(
        ValueError, match="GPTQ block beginning at input 0.*increase damping"
    ):
        calibrate_projection(
            weight,
            torch.ones(4, 3),
            group_size=3,
            weight_method="gptq",
            gptq_damping=1e-100,
        )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"weight_method": "random"}, "Weight method"),
        ({"weight_method": "gptq", "gptq_block_size": 513}, "GPTQ block size"),
        ({"weight_method": "gptq", "gptq_block_size": True}, "GPTQ block size"),
        ({"weight_method": "gptq", "gptq_damping": 0.0}, "GPTQ damping"),
        ({"weight_method": "gptq", "gptq_damping": float("nan")}, "GPTQ damping"),
        ({"weight_method": "gptq", "sparsity": "2:4"}, "requires dense weights"),
        ({"gptq_damping": 0.02}, "require the 'gptq'"),
    ],
)
def test_gptq_options_are_validated_without_changing_sparse_clipping(options, message):
    weight = torch.ones(1, 4)
    rows = torch.ones(1, 4)
    with pytest.raises(ValueError, match=message):
        calibrate_projection(weight, rows, group_size=4, **options)
    default = calibrate_projection(weight, rows, group_size=4, sparsity="2:4")
    assert default.weight_method == "clip"
    assert default.projection.masks is not None
    assert default.gptq_mean_squared_error is None


def test_model_options_and_reports_cover_gptq_selection():
    model = nn.Sequential(nn.Linear(3, 1, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[7.0, 2.4, 2.4]]))
    rows = torch.tensor(
        [[-3.0, 1.0, 1.0], [3.0, 1.0, 1.0], [-3.0, -1.0, -1.0], [3.0, -1.0, -1.0]]
    )
    options = {
        "0": LayerCalibrationOptions(
            group_size=3, weight_method="gptq", gptq_block_size=3
        )
    }
    result = calibrate_model(model, options, [rows], max_rows=4)
    assert result.layers["0"].weight_method == "gptq"
    assert (
        result.layers["0"].clip_mean_squared_error
        > result.layers["0"].gptq_mean_squared_error
    )
    assert decode_dense(result.projections["0"]).tolist() == [[7, 2, 3]]
    assert isinstance(model[0], nn.Linear) and model.training


def test_fit_block_matches_column_feedback_updates():
    rng = torch.Generator().manual_seed(9917)
    source = torch.randn(17, 33, generator=rng).double()
    steps = torch.linspace(1.0, 0.25, 2, dtype=torch.float64)
    step_groups = [index // 32 for index in range(33)]
    factor = torch.triu(
        torch.randn(33, 33, generator=rng, dtype=torch.float64)
    )
    factor.diagonal().add_(1.0)
    actual = _gptq._fit_block(source, steps, step_groups, factor, 7)
    updated = source.T.to(dtype=torch.float64, copy=True).contiguous()
    expected = torch.empty_like(updated, dtype=torch.int8)
    for column, group in enumerate(step_groups):
        expected[column] = _gptq._feedback_column(
            updated, steps[group], factor, 7, column
        )
    assert torch.equal(actual, expected.T)
