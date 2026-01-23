import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    load_bundle,
    plan_projection_bindings,
    save_bundle,
)
from slatequant.cli import main
from slatequant.projection import _grouped_activation_codes


def _round_precision(values, precision):
    fp32 = np.asarray(values, dtype=np.float32)
    if precision == "float16":
        return fp32.astype(np.float16).astype(np.float32)
    bits = fp32.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return ((bits + rounding) & np.uint32(0xFFFF0000)).view(np.float32)


def _indexed_codes(values, lanes, bits, precision):
    """Emulate the pinned indexed CUDA quantizer with independent IEEE rounding."""
    shift = 1 << (bits - 1)
    limit = 2 * shift - 1
    source = _round_precision(values[lanes], precision)
    lower = source.min() if source.size else np.float32(0)
    width = source.max() - lower if source.size else np.float32(0)
    step = float(_round_precision(max(width / np.float32(limit), 1e-6), precision))
    centered = _round_precision(source - lower, precision)
    quotient = _round_precision(centered / np.float32(step), precision)
    codes = np.full(values.shape, -shift, dtype=np.int8)
    codes[lanes] = [
        min(limit, max(0, round(float(value)))) - shift for value in quotient
    ]
    return codes, step, -shift, float(lower)


def _weight_codes(layer, group):
    """Decode the same persisted integer weights without using runtime helpers."""
    bits, width = layer.shape.bits, layer.shape.stored_width
    codes_per_byte = 8 // bits
    limit, shift = (1 << bits) - 1, 1 << (bits - 1)
    dense = np.zeros((layer.shape.outputs, width), dtype=np.int64)
    for out, packed in enumerate(layer.codes[:, group].tolist()):
        if layer.masks is None:
            positions = range(width)
        else:
            masks = layer.masks[out, group].tolist()
            positions = [
                4 * block + lane
                for block in range((width + 3) // 4)
                for lane in range(4)
                if masks[block // 2] & (1 << (4 * (block % 2) + lane))
            ]
        for index, lane in enumerate(positions):
            if lane < width:
                code = (
                    packed[index // codes_per_byte] >> (bits * (index % codes_per_byte))
                ) & limit
                dense[out, lane] = code if code < shift else code - 2 * shift
    return dense


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_minimum_offset_matches_indexed_cuda_emulator(bits, sparsity, precision):
    generator = torch.Generator().manual_seed(10677)
    weights = torch.randn(4, 13, generator=generator)
    bias = torch.randn(4, generator=generator)
    layer = PackedProjection.from_weight(
        weights,
        group_size=8,
        bits=bits,
        sparsity=sparsity,
        residual_columns=(1, 11, 12),
        bias=bias,
        activation_mode="min-offset",
        activation_dtype=precision,
    )
    limit = (1 << bits) - 1
    values = torch.tensor(
        [
            [10, 70000, 10.5, 11.5, 10 + limit, 10.25, 13.625, 18, 6, 8, 7, -70000, 0],
            [
                -10,
                0,
                -10.5,
                -11.5,
                -10 - limit,
                -10.25,
                -13.625,
                -18,
                -8,
                -9,
                -10,
                7,
                -12,
            ],
            [0, 3, 127, 0.125, 255, 126.625, 250, 1, 15, 15, 15, 2, 4],
            [0] * 13,
            [2.0**-18, 0, 0, 0, 0, 0, 0, 0, 2.0**-21, 2.0**-21, 2.0**-20, 0, 0],
        ],
        dtype=torch.float32,
    )
    residual = layer.residual_columns.tolist()
    included = torch.ones(layer.shape.inputs, dtype=torch.bool)
    included[residual] = False
    metadata = _grouped_activation_codes(values, layer.shape, included)
    expected_outputs = np.zeros((len(values), layer.shape.outputs), dtype=np.float64)
    for group in range(layer.shape.groups):
        span = layer.shape.span(group)
        active_width = span.stop - span.start
        tail = layer.shape.stored_width - active_width
        selected = np.pad(included[span].numpy(), (0, tail))
        decoded = _weight_codes(layer, group)
        scales = layer.scales[:, group].numpy().astype(np.float64)
        for row in range(len(values)):
            inputs = np.pad(values[row, span].numpy(), (0, tail))
            expected_codes, step, signed_zero, lower = _indexed_codes(
                inputs, selected, bits, precision
            )
            actual_codes, actual_scale, actual_zero, actual_min = (
                entry[row, group] for entry in metadata
            )
            np.testing.assert_array_equal(actual_codes.numpy(), expected_codes)
            assert (actual_scale.item(), actual_zero.item(), actual_min.item()) == (
                step,
                signed_zero,
                lower,
            )
            # Dequantize lane-by-lane using the floating offset before the dot.
            represented = (
                lower + (expected_codes.astype(np.float64) - signed_zero) * step
            )
            expected_outputs[row] += (decoded * scales[:, None]) @ represented
    expected_outputs += (
        values[:, residual].numpy().astype(np.float64) @ weights[:, residual].numpy().T
    )
    expected_outputs += bias.numpy()
    np.testing.assert_array_equal(
        layer(values).numpy(), expected_outputs.astype(np.float32)
    )
    prepared = layer.prepare_activations(values)
    np.testing.assert_array_equal(
        layer(prepared).numpy(), expected_outputs.astype(np.float32)
    )


def test_minimum_offset_preserves_ties_and_selected_dtype():
    w4 = PackedProjection.from_weight(
        7 * torch.eye(4), bits=4, activation_mode="min-offset"
    )
    torch.testing.assert_close(
        w4(torch.tensor([10, 10.5, 11.5, 25.0])),
        7 * torch.tensor([10.0, 10.0, 12.0, 25.0]),
        rtol=0,
        atol=0,
    )
    w8 = PackedProjection.from_weight(
        torch.eye(6), bits=8, activation_mode="min-offset"
    )
    torch.testing.assert_close(
        w8(torch.tensor([-127, -1.5, -0.5, 0.5, 1.5, 128])),
        torch.tensor([-127, -1.0, -1.0, 1.0, 1.0, 128]),
        rtol=0,
        atol=0,
    )
    for dtype, middle in (("float16", 127), ("bfloat16", 126)):
        layer = PackedProjection.from_weight(
            torch.eye(3), bits=8, activation_mode="min-offset", activation_dtype=dtype
        )
        torch.testing.assert_close(
            layer(torch.tensor([0.0, 126.625, 255])),
            torch.tensor([0.0, middle, 255]),
            rtol=0,
            atol=0,
        )


def test_minimum_offset_widens_the_largest_group_dot():
    width = 131_072
    layer = PackedProjection.from_weight(
        torch.full((1, width), 127.0),
        bits=8,
        group_size=width,
        activation_mode="min-offset",
    )
    values = torch.full((1, width), 128.0)
    values[0, 0] = -127
    assert 255 * 127 * (width - 1) > np.iinfo(np.int32).max
    expected = np.float32(127 * (128 * (width - 1) - 127))
    assert layer(values).item() == expected


def test_minimum_offset_checks_low_precision_overflow_only_on_integer_lanes():
    layer = PackedProjection.from_weight(
        torch.tensor([[1.0, 2.0]]),
        group_size=1,
        residual_columns=(1,),
        activation_mode="min-offset",
    )
    assert layer(torch.tensor([12.0, 70000.0])).item() == 140012.0
    assert layer(torch.empty(0, 2)).shape == (0, 1)
    with pytest.raises(ValueError, match="finite in float16"):
        layer(torch.tensor([70000.0, 0]))
    for precision, peak in (("float16", 60000.0), ("bfloat16", 3e38)):
        layer = PackedProjection.from_weight(
            torch.ones(1, 2), activation_mode="min-offset", activation_dtype=precision
        )
        with pytest.raises(ValueError, match=f"finite in {precision}"):
            layer(torch.tensor([-peak, peak]))


def test_minimum_offset_bundle_round_trip_and_model_alias(tmp_path):
    model = nn.Sequential(nn.Linear(4, 2)).eval()
    layers = {
        mode: PackedProjection.from_linear(model[0], activation_mode=mode)
        for mode in ("symmetric", "affine", "min-offset")
    }
    layers["bf16"] = PackedProjection.from_linear(
        model[0],
        activation_mode="min-offset",
        activation_dtype="bfloat16",
        sparsity="2:4",
    )
    path = tmp_path / "mixed.sqpack"
    save_bundle(path, layers)
    values = torch.tensor([[4.0, 4.5, 5.0, 5.5]])
    restored = load_bundle(path)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["schema"] == "slatequant-packed/5"
    assert [
        entry["shape"]["activation_dtype"] for entry in manifest["projections"]
    ] == [None, None, "float16", "bfloat16"]
    for name, layer in layers.items():
        assert restored[name].shape == layer.shape
        torch.testing.assert_close(
            restored[name](values), layer(values), atol=0, rtol=0
        )

    plan_projection_bindings(model, {"0": restored["bf16"]}).apply()
    torch.testing.assert_close(
        model[0](input=values), model[0](activations=values), atol=0, rtol=0
    )
    with pytest.raises(TypeError, match="single argument"):
        model[0](values, input=values)


@pytest.mark.parametrize("dtype", [None, [], "float32", "inherit"])
def test_minimum_offset_archive_requires_an_explicit_supported_dtype(tmp_path, dtype):
    valid, invalid = tmp_path / "valid.sqpack", tmp_path / "invalid.sqpack"
    layer = PackedProjection.from_weight(torch.ones(1, 4), activation_mode="min-offset")
    save_bundle(valid, {"projection": layer})
    with ZipFile(valid) as source, ZipFile(invalid, "w") as target:
        manifest = json.loads(source.read("manifest.json"))
        manifest["projections"][0]["shape"]["activation_dtype"] = dtype
        target.writestr("manifest.json", json.dumps(manifest))
        for name in source.namelist():
            if name != "manifest.json":
                target.writestr(name, source.read(name))
    with pytest.raises(ValueError, match="activation dtype"):
        load_bundle(invalid)


def test_minimum_offset_cli_persists_layout_for_fit_and_evaluate(tmp_path, capsys):
    w, x, bundle, target = (
        tmp_path / name for name in ("w.npy", "x.npy", "bundle.sqpack", "y.npy")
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
                "min-offset",
                "--activation-dtype",
                "bfloat16",
                "--calibration",
                str(x),
                "--fit-scales",
                "--keep",
                "1",
                "--sparsity",
                "2:4",
                "--sparsity-selection",
                "activation",
            ]
        )
        == 0
    )
    assert main(["inspect", str(bundle)]) == 0
    layout = json.loads(capsys.readouterr().out)["projection"]
    assert layout["activation_mode"] == "min-offset"
    assert layout["activation_dtype"] == "bfloat16"
    assert layout["sparsity"] == "2:4"
    assert main(["run", str(bundle), str(x), str(target)]) == 0
    layer = load_bundle(bundle)["projection"]
    np.testing.assert_array_equal(
        np.load(target), layer(torch.from_numpy(np.load(x))).numpy()
    )
    assert (
        main(["evaluate", str(bundle), str(w), str(x), "--workload", "offset fixture"])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["projection"]["activation_dtype"] == "bfloat16"
    with pytest.raises(SystemExit) as error:
        main(["pack", str(w), str(bundle), "--activation-dtype", "bfloat16"])
    assert error.value.code == 2
    assert "Activation dtype requires min-offset" in capsys.readouterr().err
