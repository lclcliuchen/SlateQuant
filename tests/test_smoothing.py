import json
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import LayerCalibrationOptions, PackedProjection, save_bundle
from slatequant.smoothing import (
    SmoothedProjection,
    calibrate_smoothed_projection,
    evaluate_smoothed_projection,
    load_smoothed_projection,
    save_smoothed_projection,
    smoothing_factors,
)


def test_smoothing_factors_match_independent_diagonal_formula_and_exact_algebra():
    weight = torch.tensor([[1.0, 4.0, 0.0, 8.0], [0.5, 2.0, 0.0, 4.0]])
    fit = torch.tensor([[16.0, 1.0, 4.0, 0.0], [-4.0, 0.5, -1.0, 0.0]])
    factors = smoothing_factors(weight, fit, alpha=0.5)
    a_peak = np.abs(fit.numpy()).max(0).astype(np.float64)
    w_peak = np.abs(weight.numpy()).max(0).astype(np.float64)
    live = (a_peak > 0) & (w_peak > 0)
    independent = np.ones(len(a_peak))
    independent[live] = np.sqrt(a_peak[live]) / np.sqrt(w_peak[live])
    np.testing.assert_array_equal(factors.numpy(), independent)
    assert factors.tolist() == [4.0, 0.5, 1.0, 1.0]

    held_out = torch.tensor([[-8.0, 2.0, 7.0, 4.0], [16.0, -2.0, 1.0, 0.5]]).double()
    bias = torch.tensor([0.25, -0.5], dtype=torch.float64)
    before = held_out @ weight.double().T + bias
    after = (held_out / factors.double()) @ (
        weight.double() * factors.double()
    ).T + bias
    torch.testing.assert_close(before, after, atol=0, rtol=0)


def test_scale_bound_handles_large_and_subnormal_nonzero_values():
    fp32 = torch.finfo(torch.float32)
    smallest = fp32.tiny * fp32.eps
    weight = torch.tensor([[fp32.max, smallest, 1.0, 0.0], [1.0, 1.0, smallest, 0.0]])
    fit = torch.tensor([[fp32.max, 1.0, smallest, 0.5], [1.0, fp32.max, 1.0, 1.0]])
    factors = smoothing_factors(weight, fit, alpha=0.0, max_factor=256)
    assert ((factors >= 1 / 256) & (factors <= 256)).all()
    assert factors[0] == factors[3] == 1
    system = [
        (weight, (weight.double() * factors.double()).float()),
        (fit, (fit.double() / factors.double()).float()),
    ]
    for original, scaled in system:
        assert torch.isfinite(scaled).all()
        assert scaled[original != 0].ne(0).all()
    cap = 1.00000006
    bounded = smoothing_factors(
        torch.ones(1, 2), torch.full((1, 2), 8.0), alpha=1, max_factor=cap
    )
    assert ((bounded.double() <= cap) & (bounded.double() >= 1 / cap)).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"alpha": float("nan")}, "Smoothing alpha"),
        ({"alpha": True}, "Smoothing alpha"),
        ({"max_factor": 0.9}, "Maximum smoothing factor"),
        ({"max_factor": 257}, "Maximum smoothing factor"),
    ],
)
def test_factor_hyperparameters_are_checked(kwargs, message):
    with pytest.raises(ValueError, match=message):
        smoothing_factors(torch.ones(1, 2), torch.ones(2, 2), **kwargs)


@pytest.mark.parametrize(
    ("factors", "message"),
    [
        (torch.ones(1), "match the packed input width"),
        (torch.ones(1, 2), "match the packed input width"),
        (torch.tensor([1, 2]), "real floating-point tensor"),
        (torch.tensor([1.0, 257.0]), "outside"),
        (torch.tensor([1.0, 1 / 512]), "outside"),
    ],
)
def test_constructor_rejects_invalid_caller_factor_vectors(factors, message):
    packed = PackedProjection.from_weight(torch.ones(1, 2))
    with pytest.raises(ValueError, match=message):
        SmoothedProjection(packed, factors)


def test_wrapper_rejects_non_cpu_projection_and_unrepresentable_runtime_input():
    packed = PackedProjection.from_weight(torch.ones(1, 2))
    wrapped = SmoothedProjection(packed, torch.full((2,), 2.0))
    smallest = torch.finfo(torch.float32).tiny * torch.finfo(torch.float32).eps
    with pytest.raises(ValueError, match="underflowed nonzero values"):
        wrapped(torch.tensor([[smallest, 0.0]]))
    with pytest.raises(ValueError, match="trailing width of 2"):
        wrapped(torch.ones(1, 3))
    with pytest.raises(ValueError, match="requires a CPU packed projection"):
        SmoothedProjection(packed.to("meta"), torch.ones(2))


def _outlier_fixture():
    generator = torch.Generator().manual_seed(1111)
    weight = torch.randn(4, 8, generator=generator) * 0.4
    weight[:, 0] *= 0.015

    def sample(rows, outlier):
        values = torch.randn(rows, 8, generator=generator)
        values[:, 0] *= outlier
        return values

    fit, selection, matched = sample(32, 96), sample(24, 96), sample(32, 96)
    shifted = sample(32, 0.01)
    shifted[:, 1] *= 30
    return weight, fit, selection, matched, shifted


def test_real_tuning_uses_fit_factors_and_exposes_held_out_distribution_regression():
    weight, fit, selection, matched, shifted = _outlier_fixture()
    options = LayerCalibrationOptions(group_size=8, activation_bits=8)
    result = calibrate_smoothed_projection(
        weight,
        fit,
        selection,
        options=options,
        batch_rows=5,
    )
    assert result.alpha == 0.25
    assert (
        result.selection_mean_squared_error
        < result.unsmoothed_mean_squared_error * 0.04
    )
    independently_fitted = smoothing_factors(weight, fit, alpha=result.alpha)
    torch.testing.assert_close(
        result.projection.factors, independently_fitted, atol=0, rtol=0
    )
    baseline = SmoothedProjection(result.unsmoothed_projection, torch.ones(8))
    measurements = {}
    for name, rows in (
        ("selection", selection),
        ("matched", matched),
        ("shifted", shifted),
    ):
        smooth = evaluate_smoothed_projection(
            result.projection, weight, rows, workload=name
        )
        plain = evaluate_smoothed_projection(baseline, weight, rows, workload=name)
        expected = rows.numpy().astype(np.float64) @ weight.numpy().astype(np.float64).T
        actual = result.projection(rows).numpy().astype(np.float64)
        assert smooth["error"]["mean_squared_error"] == pytest.approx(
            np.square(actual - expected).mean()
        )
        measurements[name] = (
            smooth["error"]["mean_squared_error"],
            plain["error"]["mean_squared_error"],
        )
    assert measurements["selection"][0] == pytest.approx(
        result.selection_mean_squared_error
    )
    assert measurements["matched"][0] < measurements["matched"][1] * 0.1
    assert measurements["shifted"][0] > measurements["shifted"][1]
    with pytest.raises(ValueError, match="separate fitting and selection"):
        calibrate_smoothed_projection(weight, fit, fit, options=options)


def test_ties_and_unrepresentable_selection_keep_the_unsmoothed_candidate():
    zeros = torch.zeros(1, 2)
    rows = torch.ones(2, 2)
    identity = calibrate_smoothed_projection(
        zeros, rows, rows.clone(), bias=torch.tensor([0.5])
    )
    assert identity.alpha is None
    assert (
        identity.selection_mean_squared_error
        == identity.unsmoothed_mean_squared_error
        == 0
    )
    assert all(trial.selection_mean_squared_error == 0 for trial in identity.trials)
    assert identity.projection.factors.tolist() == [1, 1]

    weight = torch.tensor([[1e-20, 1.0]])
    finite = torch.tensor([[0.005, 1.0], [-0.01, 1.0]])
    large = torch.tensor([[torch.finfo(torch.float32).max, 1.0]])
    fallback = calibrate_smoothed_projection(weight, finite, large, alphas=(1.0,))
    assert fallback.alpha is None
    assert "finite float32 range" in fallback.trials[1].failure
    assert fallback.trials[1].selection_mean_squared_error is None


@pytest.mark.parametrize("activation_bits", [4, 8])
def test_sparse_residual_archive_roundtrip_and_module_binding(
    activation_bits, tmp_path
):
    weight, fit, selection, rows, _ = _outlier_fixture()
    bias = torch.arange(4, dtype=torch.float32) / 8
    options = LayerCalibrationOptions(
        group_size=8, sparsity="2:4", activation_bits=activation_bits
    )
    fitted = calibrate_smoothed_projection(
        weight,
        fit,
        selection,
        options=options,
        residual_columns=(2,),
        bias=bias,
    )
    wrapped = fitted.projection
    assert wrapped.factors[2].item() == 1
    assert wrapped.projection.masks is not None
    torch.testing.assert_close(
        wrapped.projection.residual_weight[:, 0], weight[:, 2], atol=0, rtol=0
    )
    assert wrapped.projection.shape.activation_bits == activation_bits
    archive = tmp_path / "layer.smoothed"
    save_smoothed_projection(archive, wrapped)
    restored = load_smoothed_projection(archive)
    assert restored.projection.shape == wrapped.projection.shape
    torch.testing.assert_close(restored.factors, wrapped.factors, atol=0, rtol=0)
    torch.testing.assert_close(restored.projection.codes, wrapped.projection.codes)
    torch.testing.assert_close(restored.projection.masks, wrapped.projection.masks)
    model = nn.Sequential(restored, nn.Tanh())
    torch.testing.assert_close(model(rows), wrapped(input=rows).tanh(), atol=0, rtol=0)
    with pytest.raises(TypeError, match="either activations or input"):
        restored(rows, input=rows)
    with pytest.raises(ValueError, match="explicit residual"):
        calibrate_smoothed_projection(
            weight,
            fit,
            selection,
            options=LayerCalibrationOptions(keep=1),
            residual_columns=(2,),
        )


def _entries(path):
    with ZipFile(path, "r") as storage:
        return {name: storage.read(name) for name in storage.namelist()}


@pytest.mark.parametrize(
    "fault",
    ["nan", "zero", "width", "schema", "dtype", "oversized", "member", "compressed"],
)
def test_smoothing_archive_validates_schema_factors_and_members(fault, tmp_path):
    projection = PackedProjection.from_weight(torch.ones(1, 2))
    path = tmp_path / "valid.sqpack"
    save_smoothed_projection(
        path, SmoothedProjection(projection, torch.tensor([2.0, 0.5]))
    )
    entries = _entries(path)
    expected = "smoothing"
    if fault in {"nan", "zero"}:
        entries["input_factors.bin"] = np.asarray(
            [np.nan if fault == "nan" else 0.0, 1.0], dtype="<f4"
        ).tobytes()
    if fault in {"width", "schema"}:
        manifest = json.loads(entries["manifest.json"])
        manifest.update({"inputs": 3} if fault == "width" else {"schema": "invalid"})
        entries["manifest.json"] = json.dumps(manifest).encode()
    if fault == "dtype":
        manifest = json.loads(entries["manifest.json"])
        manifest["factor_dtype"] = ">f4"
        entries["manifest.json"] = json.dumps(manifest).encode()
    if fault == "oversized":
        entries["manifest.json"] = b" " * 4097
    if fault == "member":
        del entries["projection.sqpack"]
    invalid = tmp_path / "invalid.sqpack"
    with ZipFile(
        invalid, "w", **({"compression": ZIP_DEFLATED} if fault == "compressed" else {})
    ) as sink:
        for name, value in entries.items():
            sink.writestr(name, value)
    with pytest.raises(ValueError, match=f"(?i){expected}"):
        load_smoothed_projection(invalid)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("name", "does not match the native packed projection"),
        ("width", "does not match the native packed projection"),
        ("schema", "Unsupported SlateQuant bundle schema"),
        ("codes", "Invalid size for packed tensor"),
        ("compression", "Nested packed entries must use uncompressed storage"),
    ],
)
def test_smoothing_archive_validates_the_native_bundle_independently(
    fault, message, tmp_path
):
    packed = PackedProjection.from_weight(torch.ones(1, 2))
    original = tmp_path / "valid.sqpack"
    save_smoothed_projection(original, SmoothedProjection(packed, torch.ones(2)))
    outer = _entries(original)
    if fault in {"name", "width"}:
        native = tmp_path / "foreign.sqpack"
        name = "other" if fault == "name" else "projection"
        replacement = (
            PackedProjection.from_weight(torch.ones(1, 3))
            if fault == "width"
            else packed
        )
        save_bundle(native, {name: replacement})
        outer["projection.sqpack"] = native.read_bytes()
    else:
        entries = _entries(BytesIO(outer["projection.sqpack"]))
        if fault == "schema":
            manifest = json.loads(entries["manifest.json"])
            manifest["schema"] = "invalid"
            entries["manifest.json"] = json.dumps(manifest).encode()
        if fault == "codes":
            entries["projections/0/codes.bin"] = b""
        rewritten = BytesIO()
        with ZipFile(
            rewritten,
            "w",
            **({"compression": ZIP_DEFLATED} if fault == "compression" else {}),
        ) as inner:
            for name, value in entries.items():
                inner.writestr(name, value)
        outer["projection.sqpack"] = rewritten.getvalue()
    invalid = tmp_path / "invalid.sqpack"
    with ZipFile(invalid, "w") as archive:
        for name, value in outer.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match=message):
        load_smoothed_projection(invalid)


def test_archive_write_is_atomic_if_wrapping_the_packed_bundle_fails(
    tmp_path, monkeypatch
):
    layer = SmoothedProjection(
        PackedProjection.from_weight(torch.ones(1, 2)), torch.ones(2)
    )
    path = tmp_path / "artifact.sqpack"
    save_smoothed_projection(path, layer)
    original = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("interrupted outer archive")

    monkeypatch.setattr(ZipFile, "write", fail)
    with pytest.raises(OSError, match="interrupted outer archive"):
        save_smoothed_projection(path, layer)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_extra_divisor_bound_preserves_normalization_coefficient_range():
    from slatequant.smoothing import _factors, _smoothing_statistics

    peak = torch.tensor([1 / 64, 1 / 64], dtype=torch.float64)
    weight = torch.full_like(peak, 2)
    limit = torch.finfo(torch.float32).max
    norm = torch.tensor([1.0, limit], dtype=torch.float64)
    stats = _smoothing_statistics(peak, peak, weight, weight, 64, divisor_peak=norm)
    factors = _factors(stats, 1.0)
    torch.testing.assert_close(factors, torch.tensor([1 / 64, 1.0]))
    assert torch.isfinite((norm / factors).float()).all()
