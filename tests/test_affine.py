import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    evaluate_projection,
    load_bundle,
    plan_projection_bindings,
    save_bundle,
)
from slatequant.cli import main
from slatequant.projection import _quantize_activations


def _scale(peak, limit):
    return float(np.float32(max(peak / limit, 2.0**-126))) if peak else 1.0


def _reference(weight, inputs, bias, group_size, bits, sparsity, residual_columns):
    limit = (1 << (bits - 1)) - 1
    results = []
    for values in inputs.tolist():
        output = []
        for output_index, weights in enumerate(weight.tolist()):
            projected = 0.0
            for start in range(0, len(values), group_size):
                columns = range(start, min(start + group_size, len(values)))
                x = [0.0 if i in residual_columns else values[i] for i in columns]
                w = [0.0 if i in residual_columns else weights[i] for i in columns]
                if sparsity == "2:4":
                    for block in range(0, len(w), 4):
                        lanes = sorted(
                            range(block, min(block + 4, len(w))),
                            key=lambda i: -abs(w[i]),
                        )
                        for lane in lanes[2:]:
                            w[lane] = 0.0
                low, high = min([0.0, *x]), max([0.0, *x])
                a_scale = _scale(high - low, 255)
                zero = min(255, max(0, round(-low / a_scale)))
                w_scale = _scale(max(map(abs, w)), limit)
                dot = 0
                for a, b in zip(x, w, strict=True):
                    q = max(0, min(255, round(a / a_scale) + zero))
                    k = max(-limit, min(limit, round(b / w_scale)))
                    dot += (q - zero) * k
                projected += dot * a_scale * w_scale
            projected += sum(values[i] * weights[i] for i in residual_columns)
            projected += bias[output_index].item()
            output.append(projected)
        results.append(output)
    return torch.tensor(results, dtype=torch.float32)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
def test_affine_matches_independent_centered_integer_products(bits, sparsity):
    generator = torch.Generator().manual_seed(824)
    weight = torch.randn(3, 11, generator=generator)
    values = torch.randn(7, 22, generator=generator)[:, ::2]
    values[0].add_(6)
    values[1].sub_(6)
    values[2].zero_()
    residual = (1, 9)
    bias = torch.tensor([0.25, -0.25, 0.5])
    layer = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=8,
        sparsity=sparsity,
        activation_mode="affine",
        bias=bias,
        residual_columns=residual,
    )
    expected = _reference(weight, values, bias, 8, bits, sparsity, residual)
    torch.testing.assert_close(layer(values), expected, atol=0, rtol=0)
    assert layer(torch.empty(0, 11)).shape == (0, 3)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_affine_rounds_half_even_before_the_odd_zero_point_shift(bits, dtype):
    shift = 1 << (bits - 1)
    storage = torch.full((2, 12), 17.0, dtype=dtype)
    values = storage[:, ::2]
    values[0] = torch.tensor([1.0 - shift, -1.5, -0.5, 0.5, 1.5, float(shift)])
    values[1].zero_()
    original = storage.clone()
    codes, scales, zeros = _quantize_activations(values, "affine", bits)

    assert zeros.tolist() == [[-1], [0]]
    assert scales.tolist() == [[1.0], [1.0]]
    assert (codes.to(torch.int32) - zeros).tolist() == [
        [1 - shift, -2, 0, 0, 2, shift],
        [0] * 6,
    ]
    assert torch.equal(storage, original)


def test_affine_widens_correction_beyond_int32():
    width = 131_072
    weights = torch.full((1, width), 127.0)
    values = torch.stack((torch.full((width,), 255.0), torch.full((width,), -255.0)))
    layer = PackedProjection.from_weight(
        weights, bits=8, group_size=width, activation_mode="affine"
    )
    expected = 255 * 127 * width
    assert expected > 2**31
    torch.testing.assert_close(
        layer(values),
        torch.tensor([[expected], [-expected]], dtype=torch.float32),
        atol=0,
        rtol=0,
    )


def test_affine_scales_stay_finite_over_the_float32_range():
    maximum = torch.finfo(torch.float32).max
    values = torch.tensor([[-maximum, maximum]])
    weight = torch.tensor([[-1e-30, 1e-30]])
    layer = PackedProjection.from_weight(weight, bits=8, activation_mode="affine")
    expected = _reference(weight, values, torch.zeros(1), 128, 8, "dense", ())

    assert torch.isfinite(layer(values)).all()
    torch.testing.assert_close(layer(values), expected, atol=0, rtol=0)


@pytest.mark.parametrize("shift", [10.0, -10.0])
def test_affine_reduces_error_on_separately_seeded_shifted_rows(shift):
    weight = torch.tensor([[127.0, -95.0, 20.0, -7.0, 47.0, 50.0, -13.0, 27.0]])
    fitting = torch.randn(128, 8, generator=torch.Generator().manual_seed(229)) + shift
    held_out = torch.randn(256, 8, generator=torch.Generator().manual_seed(230)) + shift
    layers = {
        mode: PackedProjection.from_weight(weight, bits=8, activation_mode=mode)
        for mode in ("symmetric", "affine")
    }
    for rows in (fitting, held_out):
        errors = {
            mode: evaluate_projection(layer, weight, rows, workload="shifted")["error"][
                "mean_squared_error"
            ]
            for mode, layer in layers.items()
        }
        assert errors["affine"] < errors["symmetric"] * 0.45
    torch.testing.assert_close(
        layers["affine"].codes, layers["symmetric"].codes, atol=0, rtol=0
    )


def test_affine_archive_preserves_each_mode_and_historical_symmetry(tmp_path):
    weights = torch.tensor([[7.0, 6.0, -3.0, 2.0]])
    layers = {
        "dense": PackedProjection.from_weight(weights),
        "sparse": PackedProjection.from_weight(weights, sparsity="2:4"),
        "affine": PackedProjection.from_weight(
            weights, sparsity="2:4", activation_mode="affine"
        ),
    }
    inputs = torch.tensor([[4.0, 4.5, 5.0, 5.5]])
    for version, names in (
        (2, ("dense",)),
        (3, ("dense", "sparse")),
        (4, tuple(layers)),
    ):
        path = tmp_path / f"bundle-{version}.sqpack"
        save_bundle(path, {name: layers[name] for name in names})
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schema"] == f"slatequant-packed/{version}"
        assert all(
            ("activation_mode" in item["shape"]) == (version == 4)
            for item in manifest["projections"]
        )
        restored = load_bundle(path)
        for name in names:
            assert restored[name].shape.activation_mode == (
                "affine" if name == "affine" else "symmetric"
            )
            torch.testing.assert_close(
                restored[name](inputs), layers[name](inputs), atol=0, rtol=0
            )


def test_affine_archive_rejects_invalid_activation_mode(tmp_path):
    valid, invalid = tmp_path / "valid.sqpack", tmp_path / "invalid.sqpack"
    layer = PackedProjection.from_weight(torch.ones(1, 4), activation_mode="affine")
    save_bundle(valid, {"projection": layer})
    with ZipFile(valid) as source, ZipFile(invalid, "w") as target:
        manifest = json.loads(source.read("manifest.json"))
        manifest["projections"][0]["shape"]["activation_mode"] = "unknown"
        target.writestr("manifest.json", json.dumps(manifest))
        for name in source.namelist():
            if name != "manifest.json":
                target.writestr(name, source.read(name))
    with pytest.raises(ValueError, match="Activation mode must be"):
        load_bundle(invalid)


def test_affine_mode_is_validated_and_survives_model_binding():
    model = nn.Sequential(nn.Linear(4, 2)).eval()
    with pytest.raises(ValueError, match="Activation mode must be"):
        PackedProjection.from_linear(model[0], activation_mode="invalid")
    layer = PackedProjection.from_linear(model[0], activation_mode="affine")
    data = torch.tensor([[1.1, 1.9, 3.2, 4.7]])
    expected = layer(data)
    plan_projection_bindings(model, {"0": layer}).apply()

    assert model[0].shape.activation_mode == "affine"
    torch.testing.assert_close(model(data), expected, atol=0, rtol=0)


def test_affine_cli_uses_stored_mode_for_fit_run_and_evaluate(tmp_path, capsys):
    w, x, bundle, target = (
        tmp_path / name for name in ("w.npy", "x.npy", "affine.sqpack", "y.npy")
    )
    np.save(w, np.array([[7.0, -6.0, 4.0, 2.0]], dtype=np.float32))
    np.save(x, np.array([[3.0, 4.0, 5.0, 5.5], [2.0, 3.0, 5.0, 6.0]], dtype=np.float32))
    assert (
        main(
            [
                "pack",
                str(w),
                str(bundle),
                "--activation-mode",
                "affine",
                "--calibration",
                str(x),
                "--fit-scales",
            ]
        )
        == 0
    )
    assert main(["run", str(bundle), str(x), str(target)]) == 0
    loaded = load_bundle(bundle)["projection"]
    assert loaded.shape.activation_mode == "affine"
    np.testing.assert_array_equal(
        np.load(target), loaded(torch.from_numpy(np.load(x))).numpy()
    )

    assert main(["inspect", str(bundle)]) == 0
    assert (
        json.loads(capsys.readouterr().out)["projection"]["activation_mode"] == "affine"
    )
    assert (
        main(["evaluate", str(bundle), str(w), str(x), "--workload", "affine CLI"]) == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["projection"]["activation_mode"] == "affine"
    )
