import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    ProjectionShape,
    calibrate_projection,
    load_bundle,
    save_bundle,
)
from slatequant._sparsegpt import _sparsegpt_projection
from slatequant.model_calibration import LayerCalibrationOptions, calibrate_model


def _decode_pairs(packed):
    shape = packed.shape
    raw_masks = packed.masks.numpy().astype(np.int64)
    masks = np.stack((raw_masks % 16, raw_masks // 16), axis=-1).reshape(
        shape.outputs, shape.groups, -1
    )
    assert not masks[..., shape.blocks :].any()
    masks = masks[..., : shape.blocks]
    raw_codes = packed.codes.numpy().astype(np.int64)
    if shape.bits == 4:
        raw_codes = np.stack((raw_codes % 16, raw_codes // 16), axis=-1)
    raw_codes = raw_codes.reshape(*masks.shape, 2)
    shift = 1 << (shape.bits - 1)
    codes = np.where(raw_codes >= shift, raw_codes - 2 * shift, raw_codes)
    assert (codes != -shift).all()
    return masks, codes


def _oracle(weight, rows, packed, block_size, damping):
    """Use conditional Hessian solves for both salience and error compensation."""
    masks, codes = _decode_pairs(packed)
    masks, codes = masks.copy(), codes.copy()
    shape = packed.shape
    residual = set(packed.residual_columns.tolist())
    step = packed.scales.numpy().astype(np.float64)
    limit = (1 << (shape.bits - 1)) - 1
    for start in range(0, shape.inputs, block_size):
        stop = min(start + block_size, shape.inputs)
        active = [i for i in range(start, stop) if i not in residual]
        live = [i for i in active if np.any(rows[:, i])]
        if not live:
            continue
        dormant = set(active) - set(live)
        samples = rows[:, live]
        gram = samples.T @ samples / len(samples)
        gram += np.eye(len(live)) * (np.diag(gram).mean() * damping)
        response = [
            np.linalg.solve(gram[i + 1 :, i + 1 :], gram[i + 1 :, i])
            for i in range(len(live))
        ]
        leverage = [
            gram[i, i] - gram[i, i + 1 :] @ response[i] for i in range(len(live))
        ]
        for row in range(shape.outputs):
            updated = weight[row, live].copy()
            for feature in range(start, stop, 4):
                group, group_feature = divmod(feature, shape.group_size)
                tile = group_feature // 4
                prior = [
                    lane for lane in range(4) if masks[row, group, tile] & (1 << lane)
                ]
                scores = [-1.0] * 4
                quartet = dict(zip(prior, codes[row, group, tile], strict=True))
                observed = []
                for lane in range(4):
                    col = feature + lane
                    if col in live:
                        offset = live.index(col)
                        scores[lane] = updated[offset] ** 2 * leverage[offset]
                        observed.append((lane, offset))
                    elif col in dormant:
                        scores[lane] = np.inf if lane in prior else -np.inf
                if not observed:
                    continue
                kept = sorted(
                    sorted(range(4), key=lambda i: (-scores[i], i not in prior, i))[:2]
                )
                for lane, offset in observed:
                    scale = step[row, group]
                    q = (
                        int(np.clip(np.rint(updated[offset] / scale), -limit, limit))
                        if lane in kept
                        else 0
                    )
                    quartet[lane] = q
                    updated[offset + 1 :] += (updated[offset] - q * scale) * response[
                        offset
                    ]
                masks[row, group, tile] = sum(1 << lane for lane in kept)
                codes[row, group, tile] = [quartet.get(lane, 0) for lane in kept]
    return masks, codes


@pytest.mark.parametrize("bits", [4, 8])
def test_sparse_feedback_matches_conditional_solve_with_dormant_residual_and_padding(
    bits, tmp_path
):
    rng = torch.Generator().manual_seed(806)
    weight = torch.randn(3, 11, generator=rng)
    rows = torch.randn(17, 11, generator=rng)
    rows[:, 1] = 0
    rows[:, 9] = 0
    rows[:, 6] += rows[:, 4]
    bias = torch.randn(3, generator=rng)
    lattice = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=8,
        sparsity="2:4",
        residual_columns=(3, 10),
        bias=bias,
        weight_clip=0.875,
        activation_mode="affine",
    )
    original_masks, original_codes = lattice.masks.clone(), lattice.codes.clone()
    candidate = _sparsegpt_projection(
        weight, rows, lattice, block_size=8, damping=0.02, batch_rows=4
    )
    expected_masks, expected_codes = _oracle(
        weight.numpy().astype(np.float64),
        rows.numpy().astype(np.float64),
        lattice,
        8,
        0.02,
    )
    masks, codes = _decode_pairs(candidate)

    np.testing.assert_array_equal(masks, expected_masks)
    np.testing.assert_array_equal(codes, expected_codes)
    assert set(masks.ravel()).issubset({3, 5, 6, 9, 10, 12})
    for out in range(candidate.shape.outputs):
        for group in range(candidate.shape.groups):
            for tile in range(candidate.shape.blocks):
                pair = [
                    lane for lane in range(4) if masks[out, group, tile] & (1 << lane)
                ]
                features = [
                    group * candidate.shape.group_size + tile * 4 + lane
                    for lane in pair
                ]
                assert all(
                    code == 0
                    for code, index in zip(
                        codes[out, group, tile], features, strict=True
                    )
                    if index in (3, 10) or index >= candidate.shape.inputs
                )
    torch.testing.assert_close(candidate.scales, lattice.scales, atol=0, rtol=0)
    torch.testing.assert_close(
        candidate.residual_weight, weight[:, (3, 10)], atol=0, rtol=0
    )
    torch.testing.assert_close(candidate.bias, bias, atol=0, rtol=0)
    torch.testing.assert_close(lattice.masks, original_masks)
    torch.testing.assert_close(lattice.codes, original_codes)

    archive = tmp_path / "sparsegpt.sqpack"
    save_bundle(archive, {"right": candidate})
    restored = load_bundle(archive)["right"]
    torch.testing.assert_close(restored.masks, candidate.masks)
    torch.testing.assert_close(restored.codes, candidate.codes)
    torch.testing.assert_close(restored(rows), candidate(rows), atol=0, rtol=0)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("with_dormant_lanes", [False, True])
def test_sparse_feedback_ties_preserve_all_baseline_mask_pairs(
    bits, with_dormant_lanes
):
    masks = torch.tensor([3, 5, 6, 9, 10, 12], dtype=torch.uint8)
    packed_masks = (masks | (masks.flip(0) << 4)).reshape(6, 1, 1)
    shape = ProjectionShape(8, 6, bits, 8, "2:4")
    codes = torch.full(shape.code_shape, 0x11 if bits == 4 else 1, dtype=torch.uint8)
    weight = torch.ones(6, 8)
    rows = torch.eye(8)
    if with_dormant_lanes:
        rows[:, (1, 6)] = 0
    lattice = PackedProjection(
        shape,
        codes,
        torch.ones(6, 1),
        torch.empty(0, dtype=torch.int64),
        torch.empty(6, 0),
        masks=packed_masks,
    )
    original_mask = lattice.masks.clone()
    original_codes = lattice.codes.clone()
    candidate = _sparsegpt_projection(
        weight, rows, lattice, block_size=8, damping=0.01, batch_rows=4
    )
    assert torch.equal(candidate.masks, original_mask)
    assert torch.equal(candidate.codes, original_codes)
    assert torch.equal(lattice.masks, original_mask)
    assert torch.equal(lattice.codes, original_codes)


@pytest.mark.parametrize("bits", [4, 8])
def test_sparse_feedback_uses_each_groups_scale_within_a_block(bits):
    generator = torch.Generator().manual_seed(11205)
    weights = torch.randn(5, 13, generator=generator)
    weights[:, :4] *= 4.0
    weights[:, 8:12] *= 0.125
    rows = torch.randn(17, 13, generator=generator)
    rows[:, 5] = 0.0
    layer = PackedProjection.from_weight(
        weights, bits=bits, group_size=4, sparsity="2:4", residual_columns=(2, 11)
    )
    result = _sparsegpt_projection(
        weights, rows, layer, block_size=12, damping=0.01, batch_rows=7
    )
    masks, codes = _decode_pairs(result)
    expected_masks, expected_codes = _oracle(
        weights.numpy().astype(np.float64),
        rows.numpy().astype(np.float64),
        layer,
        12,
        0.01,
    )
    np.testing.assert_array_equal(masks, expected_masks)
    np.testing.assert_array_equal(codes, expected_codes)


def _correlated_fixture(seed):
    rng = torch.Generator().manual_seed(seed)
    weight = torch.randn(2, 8, generator=rng)
    rows = torch.randn(19, 8, generator=rng)
    for target, source, factor in ((2, 0, 1.1), (3, 1, 0.8), (6, 4, 1.4), (7, 5, 0.7)):
        rows[:, target] += rows[:, source] * factor
    return weight, rows


def test_public_sparsegpt_can_change_masks_and_is_scored_with_the_actual_runtime():
    weight, rows = _correlated_fixture(2)
    clip = calibrate_projection(weight, rows, group_size=4, sparsity="2:4")
    result = calibrate_projection(
        weight,
        rows,
        group_size=4,
        sparsity="2:4",
        weight_method="sparsegpt",
        gptq_block_size=8,
    )
    assert result.weight_method == "sparsegpt"
    assert result.sparsegpt_mean_squared_error == result.mean_squared_error
    assert result.gptq_mean_squared_error is None
    assert result.clip_mean_squared_error == clip.mean_squared_error
    assert result.mean_squared_error < clip.mean_squared_error * 0.8
    assert not torch.equal(result.projection.masks, clip.projection.masks)
    expected = (
        (rows.double() @ weight.double().T - result.projection(rows).double())
        .square()
        .mean()
    )
    assert result.mean_squared_error == pytest.approx(expected.item())


def test_regressing_or_unobserved_sparse_candidate_keeps_the_clip_archive():
    weight, rows = _correlated_fixture(13)
    options = {"group_size": 4, "sparsity": "2:4"}
    clip = calibrate_projection(weight, rows, **options)
    result = calibrate_projection(
        weight,
        rows,
        weight_method="sparsegpt",
        gptq_block_size=8,
        **options,
    )
    assert result.weight_method == "clip"
    assert (
        result.sparsegpt_mean_squared_error
        > result.mean_squared_error
        == clip.mean_squared_error
    )
    torch.testing.assert_close(result.projection.masks, clip.projection.masks)
    torch.testing.assert_close(result.projection.codes, clip.projection.codes)

    empty = calibrate_projection(
        weight, torch.zeros_like(rows), weight_method="sparsegpt", **options
    )
    assert empty.weight_method == "clip"
    assert empty.sparsegpt_mean_squared_error == empty.mean_squared_error == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"sparsity": "dense"}, "requires 2:4"),
        ({"sparsity": "2:4", "gptq_block_size": 7}, "multiple of four"),
        ({"sparsity": "2:4", "gptq_block_size": 516}, "GPTQ block size"),
    ],
)
def test_sparsegpt_rejects_unaligned_and_dense_configs(options, message):
    with pytest.raises(ValueError, match=message):
        calibrate_projection(
            torch.ones(1, 4),
            torch.ones(4, 4),
            group_size=4,
            weight_method="sparsegpt",
            **options,
        )


def test_rank_deficient_sparse_block_requires_resolvable_damping():
    with pytest.raises(
        ValueError, match="SparseGPT block beginning at input 0.*increase damping"
    ):
        calibrate_projection(
            torch.ones(1, 4),
            torch.ones(4, 4),
            group_size=4,
            sparsity="2:4",
            weight_method="sparsegpt",
            gptq_damping=1e-100,
        )


def test_sparse_model_calibration_reports_the_method_and_leaves_dense_model_intact():
    weight, rows = _correlated_fixture(2)
    model = nn.Sequential(nn.Linear(8, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(weight)
    options = {
        "0": LayerCalibrationOptions(
            group_size=4,
            sparsity="2:4",
            weight_method="sparsegpt",
            gptq_block_size=8,
        )
    }
    result = calibrate_model(model, options, [rows])
    assert result.layers["0"].weight_method == "sparsegpt"
    assert (
        result.layers["0"].sparsegpt_mean_squared_error
        == result.layers["0"].mean_squared_error
    )
    assert result.projections["0"].shape.sparsity == "2:4"
    assert isinstance(model[0], nn.Linear) and model.training
    torch.testing.assert_close(model[0].weight, weight)
