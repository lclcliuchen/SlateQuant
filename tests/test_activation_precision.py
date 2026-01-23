import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    PackedProjection,
    ProjectionShape,
    calibrate_model,
    calibrate_projection,
    load_bundle,
    save_bundle,
)
from slatequant.projection import _grouped_activation_codes


def _activation_reference(values, bits, mode):
    lo, hi = np.min(values), np.max(values)
    tiny = np.finfo(np.float32).tiny
    shift = 1 << (bits - 1)
    if mode == "symmetric":
        bound = shift - 1
        peak = max(-lo, hi)
        scale = (
            np.float32(max(peak / np.float32(bound), tiny)) if peak else np.float32(1)
        )
        return (
            np.rint(values / scale).clip(-bound, bound).astype(np.int64),
            float(scale),
            0,
        )

    bound = 2 * shift - 1
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    scale = float(np.float32(max((hi - lo) / bound, float(tiny)))) if hi != lo else 1.0
    zero = min(bound, max(0, round(-lo / scale))) if hi != lo else shift
    codes = (np.rint(values.astype(np.float64) / scale) + zero).clip(0, bound)
    return codes.astype(np.int64) - shift, scale, zero - shift


def _read_packed_codes(layer, group):
    """Decode weight bytes independently of the projection runtime."""
    bits = layer.shape.bits
    width = layer.shape.stored_width
    payload = layer.codes[:, group].numpy()
    if bits == 4:
        payload = np.column_stack(
            (payload.ravel() % 16, payload.ravel() // 16)
        ).reshape(layer.shape.outputs, -1)
    codes = payload.astype(np.int64)
    codes[codes >= (1 << (bits - 1))] -= 1 << bits
    if layer.masks is None:
        return codes[:, :width]

    expanded = np.zeros((layer.shape.outputs, width), dtype=np.int64)
    for output, mask_entries in enumerate(layer.masks[:, group].tolist()):
        offset = 0
        for block in range(layer.shape.blocks):
            mask = (mask_entries[block // 2] >> (4 * (block % 2))) & 15
            for lane in range(4):
                if mask & (1 << lane):
                    column = 4 * block + lane
                    if column < width:
                        expanded[output, column] = codes[output, offset]
                    offset += 1
    return expanded


@pytest.mark.parametrize("weight_bits", (4, 8))
@pytest.mark.parametrize("activation_bits", (4, 8))
@pytest.mark.parametrize("sparsity", ("dense", "2:4"))
@pytest.mark.parametrize("mode", ("symmetric", "affine"))
def test_independent_activation_precision_matches_integer_reference(
    weight_bits, activation_bits, sparsity, mode
):
    generator = torch.Generator().manual_seed(91803)
    weight = torch.randn(3, 13, generator=generator)
    bias = torch.tensor([0.25, -0.5, 0.125])
    residual = (1, 12)
    layer = PackedProjection.from_weight(
        weight,
        bits=weight_bits,
        group_size=8,
        sparsity=sparsity,
        activation_mode=mode,
        activation_bits=activation_bits,
        residual_columns=residual,
        bias=bias,
    )
    top = (1 << (activation_bits - 1)) - 1
    values = torch.tensor(
        [
            [-top, 4096, 0, -1.5, 0.5, 1.5, -0.5, top, 1, 2, 1.125, 1.5, -2048],
            [0, 3, 5, 6.5, 7, 6, 5.5, 2, 0, 2, 0.375, 1.75, 4],
            [-7, 3, -5, -6.5, 0, -6, -5.5, -2, -1, -2, -0.375, -1.75, -4],
            [0] * 13,
        ],
        dtype=torch.float32,
    )
    packed_rows = values.clone()
    packed_rows[:, residual] = 0
    codes, scales, zero_points, minimums = _grouped_activation_codes(
        packed_rows, layer.shape
    )
    assert codes.dtype == torch.int8 and minimums is None
    expected = np.zeros((len(values), layer.shape.outputs), dtype=np.float64)
    for group in range(layer.shape.groups):
        span = layer.shape.span(group)
        padded = np.pad(
            packed_rows[:, span].numpy(), ((0, 0), (0, 8 - (span.stop - span.start)))
        )
        weights = _read_packed_codes(layer, group)
        weight_scales = layer.scales[:, group].numpy().astype(np.float64)
        for row, data in enumerate(padded):
            activation, scale, zero = _activation_reference(data, activation_bits, mode)
            np.testing.assert_array_equal(codes[row, group].numpy(), activation)
            assert scales[row, group].item() == scale
            assert (
                zero_points[row, group].item() if zero_points is not None else 0
            ) == zero
            expected[row] += (
                ((activation - zero) @ weights.T).astype(np.float64)
                * scale
                * weight_scales
            )
    expected += (
        values[:, residual].double().numpy() @ weight[:, residual].double().numpy().T
    )
    expected += bias.numpy()
    expected = torch.from_numpy(expected.astype(np.float32))
    torch.testing.assert_close(layer(values), expected, atol=0, rtol=0)
    torch.testing.assert_close(
        layer(layer.prepare_activations(values)), expected, atol=0, rtol=0
    )


@pytest.mark.parametrize("mode", ("symmetric", "affine"))
def test_a4_dtype_limits_ties_and_scale_bounds(mode):
    layer = PackedProjection.from_weight(
        torch.tensor([[1e-30, -1e-30, 0.0, 0.0, 0.0, 0.0]]),
        bits=8,
        activation_mode=mode,
        activation_bits=4,
    )
    half_ties = torch.tensor(
        [[-7.0, -1.5, -0.5, 0.5, 1.5, 8.0 if mode == "affine" else 7.0]]
    )
    codes, scales, zeros, _ = _grouped_activation_codes(half_ties, layer.shape)
    assert scales.item() == 1
    centered = codes.int() - zeros[..., None] if zeros is not None else codes.int()
    assert centered.flatten().tolist() == [
        -7,
        -2,
        0,
        0,
        2,
        8 if mode == "affine" else 7,
    ]
    assert int(codes.amin()) == (-8 if mode == "affine" else -7)
    assert int(codes.amax()) == 7

    maximum = torch.finfo(torch.float32).max
    tiny = torch.finfo(torch.float32).tiny
    extrema = torch.tensor(
        [[-maximum, maximum, 0, 0, 0, 0], [tiny / 4, -tiny / 4, 0, 0, 0, 0]]
    )
    codes, scales, zeros, _ = _grouped_activation_codes(extrema, layer.shape)
    assert torch.isfinite(scales).all() and scales[1, 0].item() == tiny
    centered = codes.int() - zeros[..., None] if zeros is not None else codes.int()
    assert centered[1].eq(0).all()
    assert torch.isfinite(layer(extrema)).all()


@pytest.mark.parametrize("mode", ("symmetric", "affine"))
def test_prepared_activation_compatibility_is_based_on_a_bits(mode):
    weight = torch.arange(22.0).reshape(2, 11) - 11
    values = torch.linspace(-6.0, 6.0, 22).reshape(2, 11)
    first = PackedProjection.from_weight(
        weight, activation_mode=mode, activation_bits=4, group_size=8
    )
    target = PackedProjection.from_weight(
        weight,
        bits=8,
        activation_mode=mode,
        activation_bits=4,
        group_size=8,
        sparsity="2:4",
    )
    other = PackedProjection.from_weight(weight, activation_mode=mode, group_size=8)
    prepared = first.prepare_activations(values)
    torch.testing.assert_close(target(prepared), target(values), atol=0, rtol=0)
    with pytest.raises(ValueError, match="layout does not match"):
        other(prepared)


@pytest.mark.parametrize("bits", (0, 3, 16, True, 4.0, "4"))
def test_activation_precision_rejects_invalid_values(bits):
    with pytest.raises(ValueError, match="Activation precision"):
        ProjectionShape(5, 2, 8, 8, activation_bits=bits)


def test_min_offset_precision_remains_tied_to_the_weight_bits():
    assert (
        ProjectionShape(5, 2, 4, 8, activation_mode="min-offset").activation_bits == 4
    )
    assert (
        ProjectionShape(5, 2, 8, 8, activation_mode="min-offset").activation_bits == 8
    )
    with pytest.raises(ValueError, match="must equal weight precision"):
        ProjectionShape(5, 2, 4, 8, activation_mode="min-offset", activation_bits=8)


def test_bundle_persists_activation_precision_and_older_layouts(tmp_path):
    weight = torch.tensor([[7.0, 2.0, -3.0, 1.0]])
    layouts = {
        "symmetric": {},
        "sparse": {"sparsity": "2:4"},
        "affine": {"activation_mode": "affine"},
        "minimum": {"activation_mode": "min-offset", "activation_dtype": "bfloat16"},
        "a4": {"activation_mode": "affine", "activation_bits": 4, "bits": 8},
    }
    bundle = {}
    values = torch.tensor([[8.0, 1.2, 2.4, -3.0]])
    for version, (name, kwargs) in enumerate(layouts.items(), 2):
        bundle[name] = PackedProjection.from_weight(weight, **kwargs)
        path = tmp_path / f"version-{version}.sqpack"
        save_bundle(path, bundle)
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schema"] == f"slatequant-packed/{version}"
        for entry in manifest["projections"]:
            assert ("activation_bits" in entry["shape"]) == (version == 6)
        loaded = load_bundle(path)
        for key, layer in bundle.items():
            assert loaded[key].shape == layer.shape
            torch.testing.assert_close(
                loaded[key](values), layer(values), rtol=0, atol=0
            )


@pytest.mark.parametrize("invalid_bits", (None, True, 3, "4"))
def test_schema_6_rejects_null_or_invalid_precision(tmp_path, invalid_bits):
    valid, invalid = tmp_path / "valid.sqpack", tmp_path / "invalid.sqpack"
    layer = PackedProjection.from_weight(torch.ones(2, 5), activation_bits=4)
    save_bundle(valid, {"layer": layer})
    with ZipFile(valid) as original, ZipFile(invalid, "w") as replacement:
        manifest = json.loads(original.read("manifest.json"))
        manifest["projections"][0]["shape"]["activation_bits"] = invalid_bits
        replacement.writestr("manifest.json", json.dumps(manifest))
        for entry in original.namelist():
            if entry != "manifest.json":
                replacement.writestr(entry, original.read(entry))
    with pytest.raises(ValueError, match="Activation precision"):
        load_bundle(invalid)


def test_projection_and_model_calibration_keep_independent_activation_precision():
    model = nn.Sequential(nn.Linear(4, 3)).eval()
    values = torch.tensor([[1.0, 2.2, 6.1, 7.0], [-2.0, 0.0, -9.0, 1.4]])
    options = {"bits": 8, "activation_bits": 4, "activation_mode": "affine"}
    direct = calibrate_projection(
        model[0].weight, values, bias=model[0].bias, **options
    ).projection
    fitted = calibrate_model(model, {"0": LayerCalibrationOptions(**options)}, [values])
    assert fitted.projections["0"].shape.activation_bits == 4
    torch.testing.assert_close(
        fitted.projections["0"](values), direct(values), rtol=0, atol=0
    )
