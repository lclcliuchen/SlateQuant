import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    _cpu,
    calibrate_projection,
    evaluate_projection,
    load_bundle,
    plan_projection_bindings,
    save_bundle,
)
from slatequant._packing import sparse_positions
from slatequant.cli import main


def _pruned_reference(weight, residual_columns):
    result = torch.zeros_like(weight)
    for row in range(weight.shape[0]):
        for start in range(0, weight.shape[1], 4):
            columns = range(start, min(start + 4, weight.shape[1]))
            ranked = sorted(
                columns,
                key=lambda col: (
                    (-abs(float(weight[row, col])), col)
                    if col not in residual_columns
                    else (0, col)
                ),
            )
            for column in ranked[:2]:
                result[row, column] = weight[row, column]
    result[:, list(residual_columns)] = weight[:, list(residual_columns)]
    return result


def _reconstruct(layer, *, codes=None, masks=None):
    return PackedProjection(
        layer.shape,
        layer.codes if codes is None else codes,
        layer.scales,
        layer.residual_columns,
        layer.residual_weight,
        layer.bias,
        masks=layer.masks if masks is None else masks,
    )


def test_sparse_positions_matches_scalar_lanes_for_every_packed_byte():
    storage = torch.zeros(256, 2, dtype=torch.uint8)
    storage[:, 0] = torch.arange(256, dtype=torch.uint8)
    rows = storage[:, ::2]
    expected = []
    for byte in range(256):
        positions = []
        for index, nibble in enumerate((byte % 16, byte // 16)):
            lanes = [lane for lane in range(4) if nibble & (1 << lane)]
            if len(lanes) != 2:
                lanes = (0, 0)
            positions.extend(4 * index + lane for lane in lanes)
        expected.append(positions)
    assert not rows.is_contiguous()
    assert sparse_positions(rows, 2).tolist() == expected


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([0x53, 0x06, 0x00], None),
        ([0x53, 0x16], "padding must be zero"),
        ([0x53, 0x06, 0x80], "padding must be zero"),
        ([0x73, 0x06], "must select two lanes"),
        ([0x53, 0x00], "must select two lanes"),
    ],
)
def test_sparse_mask_validation_retains_padding_and_lane_checks(payload, message):
    masks = torch.tensor([[payload]], dtype=torch.uint8)
    if message is None:
        assert sparse_positions(masks, 3, validate=True).tolist() == [
            [[0, 1, 4, 6, 9, 10]]
        ]
    else:
        with pytest.raises(ValueError, match=message):
            sparse_positions(masks, 3, validate=True)


def test_sparse_int4_codes_and_masks_keep_magnitude_ties_in_input_order():
    weight = torch.tensor([[-7.0, 2.0, 6.0, -6.0, 2.0, -5.0, 4.0, -7.0]])
    layer = PackedProjection.from_weight(weight, sparsity="2:4", group_size=8)

    assert layer.codes.tolist() == [[[0x69, 0x9B]]]
    assert layer.masks.tolist() == [[[0xA5]]]
    torch.testing.assert_close(
        layer.dequantized_weight(),
        torch.tensor([[-7.0, 0.0, 6.0, 0.0, 0.0, -5.0, 0.0, -7.0]]),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("bits", "shape", "group_size"),
    [
        (4, (5, 11), 8),
        (8, (6, 23), 12),
        (4, (70, 32), 8),
        (8, (3, 1), 4),
    ],
)
def test_sparse_cpu_matches_independently_pruned_dense_integer_reference(
    bits, shape, group_size, monkeypatch
):
    generator = torch.Generator().manual_seed(454)
    outputs, inputs = shape
    if outputs == 70:
        monkeypatch.setattr("slatequant.projection._SPARSE_TILE_ELEMENTS", 128)
    residual = (0, inputs - 1) if inputs > 1 else ()
    weight = torch.randn(shape, generator=generator)
    values = torch.randn(2, 37, inputs * 2, generator=generator)[..., ::2]
    bias = torch.randn(outputs, generator=generator)
    actual = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=group_size,
        residual_columns=residual,
        bias=bias,
        sparsity="2:4",
    )
    reference = PackedProjection.from_weight(
        _pruned_reference(weight, residual),
        bits=bits,
        group_size=group_size,
        residual_columns=residual,
        bias=bias,
    )

    torch.testing.assert_close(actual(values), reference(values), atol=0, rtol=0)
    torch.testing.assert_close(
        actual.dequantized_weight(), reference.dequantized_weight(), atol=0, rtol=0
    )
    assert actual(torch.empty(0, inputs)).shape == (0, outputs)


@pytest.mark.parametrize(("bits", "expected"), [(4, 3328), (8, 5376)])
def test_sparse_payload_bytes_include_masks_and_scales(bits, expected):
    weights = torch.ones(64, 128)
    values = torch.ones(1, 128)
    sparse = PackedProjection.from_weight(weights, bits=bits, sparsity="2:4")
    dense = PackedProjection.from_weight(weights, bits=bits)
    report = evaluate_projection(sparse, weights, values, workload="structured one-row")
    dense_report = evaluate_projection(dense, weights, values, workload="dense one-row")

    assert sparse.masks.numel() == 1024
    assert report["storage"]["packed_breakdown_bytes"]["masks"] == 1024
    assert report["storage"]["packed_payload_bytes"] == expected
    assert dense_report["storage"]["packed_payload_bytes"] == (
        4352 if bits == 4 else 8448
    )
    assert torch.count_nonzero(sparse.dequantized_weight()).item() == 4096
    torch.testing.assert_close(sparse(values), torch.full((1, 64), 64.0))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (0x0, "mask must select two lanes"),
        (0x7, "mask must select two lanes"),
        (0x13, "mask padding must be zero"),
    ],
)
def test_sparse_masks_reject_invalid_lane_counts_and_unused_nibbles(value, message):
    layer = PackedProjection.from_weight(torch.ones(1, 4), sparsity="2:4", group_size=4)
    mask = layer.masks.clone().fill_(value)
    with pytest.raises(ValueError, match=message):
        _reconstruct(layer, masks=mask)


def test_sparse_rejects_nonzero_codes_in_padded_and_residual_lanes():
    tail = PackedProjection.from_weight(torch.ones(1, 1), sparsity="2:4", group_size=4)
    with pytest.raises(ValueError, match="weight padding must be zero"):
        _reconstruct(tail, codes=tail.codes.clone().fill_(0x17))

    residual = PackedProjection.from_weight(
        torch.zeros(1, 4), sparsity="2:4", group_size=4, residual_columns=(0,)
    )
    with pytest.raises(ValueError, match="Residual inputs must be zero"):
        _reconstruct(residual, codes=residual.codes.clone().fill_(0x01))


def test_sparse_requires_group_alignment_and_layout_matches_mask_buffer():
    with pytest.raises(ValueError, match="multiple of four"):
        PackedProjection.from_weight(torch.ones(1, 5), group_size=5, sparsity="2:4")
    layer = PackedProjection.from_weight(torch.ones(1, 4))
    with pytest.raises(ValueError, match="Dense projections do not use sparse masks"):
        _reconstruct(layer, masks=torch.full((1, 1, 1), 3, dtype=torch.uint8))
    sparse = PackedProjection.from_weight(torch.ones(1, 4), sparsity="2:4")
    with pytest.raises(ValueError, match="Sparse masks have an invalid dtype or shape"):
        _reconstruct(sparse, masks=sparse.masks.long())


def test_mixed_bundle_roundtrip_and_corrupt_sparse_mask_is_rejected_on_load(tmp_path):
    original = tmp_path / "mixed.sqpack"
    dense = PackedProjection.from_weight(torch.ones(2, 8))
    sparse = PackedProjection.from_weight(torch.ones(2, 8), sparsity="2:4")
    save_bundle(original, {"dense": dense, "sparse": sparse})
    with ZipFile(original) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["schema"] == "slatequant-packed/3"
        assert [entry["shape"]["sparsity"] for entry in manifest["projections"]] == [
            "dense",
            "2:4",
        ]
        assert "projections/0/masks.bin" not in bundle.namelist()
        entries = {name: bundle.read(name) for name in bundle.namelist()}
    restored = load_bundle(original)
    assert restored["dense"].masks is None
    torch.testing.assert_close(restored["sparse"].masks, sparse.masks)
    torch.testing.assert_close(
        restored["sparse"](torch.ones(2, 8)), sparse(torch.ones(2, 8))
    )

    corrupt = tmp_path / "corrupt.sqpack"
    with ZipFile(corrupt, "w") as bundle:
        for name, payload in entries.items():
            if name == "projections/1/masks.bin":
                payload = b"\x00" + payload[1:]
            bundle.writestr(name, payload)
    with pytest.raises(ValueError, match="mask must select two lanes"):
        load_bundle(corrupt)


def test_legacy_dense_manifest_without_sparsity_still_loads(tmp_path):
    legacy = tmp_path / "dense-v2.sqpack"
    manifest = {
        "schema": "slatequant-packed/2",
        "projections": [
            {
                "name": "projection",
                "shape": {"inputs": 2, "outputs": 1, "bits": 4, "group_size": 4},
                "residual_count": 0,
                "bias": False,
            }
        ],
    }
    with ZipFile(legacy, "w") as bundle:
        bundle.writestr("manifest.json", json.dumps(manifest))
        bundle.writestr("projections/0/codes.bin", b"\x97")
        bundle.writestr(
            "projections/0/scales.bin", np.array([1.0], dtype="<f4").tobytes()
        )
    restored = load_bundle(legacy)["projection"]
    assert restored.shape.sparsity == "dense"
    assert restored.masks is None
    torch.testing.assert_close(
        restored(torch.tensor([[127.0, 0.0]])), torch.tensor([[889.0]])
    )


def test_sparse_model_binding_and_calibration_keep_masks():
    model = nn.Sequential(nn.Linear(8, 3, bias=False)).eval()
    inputs = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    fit = calibrate_projection(model[0].weight, inputs, sparsity="2:4")
    layer = fit.projection
    assert layer.masks is not None
    assert fit.mean_squared_error <= fit.baseline_mean_squared_error
    expected = layer(inputs)
    plan = plan_projection_bindings(model, {"0": layer})
    layer.masks.zero_()
    plan.apply()
    torch.testing.assert_close(model(inputs), expected, atol=0, rtol=0)


def test_sparse_cli_packs_runs_and_reports_pruning_error(tmp_path, capsys):
    weight = tmp_path / "weights.npy"
    activation = tmp_path / "inputs.npy"
    bundle = tmp_path / "projection.sqpack"
    output = tmp_path / "output.npy"
    np.save(weight, np.array([[7.0, 6.0, 1.0, 1.0]], dtype=np.float32))
    np.save(activation, np.full((1, 4), 127.0, dtype=np.float32))
    assert main(["pack", str(weight), str(bundle), "--sparsity", "2:4"]) == 0
    assert main(["run", str(bundle), str(activation), str(output)]) == 0
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), [[1651.0]])
    assert main(["inspect", str(bundle)]) == 0
    layout = json.loads(capsys.readouterr().out)["projection"]
    assert layout["sparsity"] == "2:4"
    assert layout["mask_bytes"] == 1
    assert (
        main(
            [
                "evaluate",
                str(bundle),
                str(weight),
                str(activation),
                "--workload",
                "pruned",
                "--require-within-tolerance",
            ]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["mean_squared_error"] == 254.0**2
    assert report["storage"]["packed_payload_bytes"] == 6


def test_sparse_group_cache_reuses_weights_and_tracks_updates(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    monkeypatch.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
    rng = torch.Generator().manual_seed(3923)
    layer = PackedProjection.from_weight(
        torch.randn(17, 35, generator=rng),
        bits=4,
        group_size=16,
        sparsity="2:4",
    )
    values = torch.randn(3, 35, generator=rng)
    first = layer(values)
    cache = layer.__dict__.get("_sparse_group_cache")
    assert cache is not None
    second = layer(values)
    assert layer.__dict__["_sparse_group_cache"] is cache
    torch.testing.assert_close(second, first, atol=0, rtol=0)
    layer._apply(lambda tensor: tensor.clone())
    assert "_sparse_group_cache" not in layer.__dict__
    torch.testing.assert_close(layer(values), first, atol=0, rtol=0)
