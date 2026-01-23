import json
from itertools import combinations

import numpy as np
import pytest
import torch

from slatequant import (
    PackedProjection,
    calibrate_projection,
    evaluate_projection,
    load_bundle,
)
from slatequant._packing import activation_gram
from slatequant.cli import main


def _samples(rows, seed, workload):
    values = torch.randn(rows, 4, generator=torch.Generator().manual_seed(seed))
    if workload == "correlated":
        values[:, 1] = values[:, 0]
    else:
        values.mul_(torch.tensor([0.05, 0.02, 5.0, 4.0]))
    return values


@pytest.mark.parametrize(
    ("workload", "weights"),
    [
        ("correlated", [7.0, -7.0, 4.0, -3.0]),
        ("anisotropic", [7.0, -6.0, 2.0, 1.0]),
    ],
)
@pytest.mark.parametrize("bits", [4, 8])
def test_activation_selection_improves_on_independent_held_out_rows(
    workload, weights, bits
):
    weight = torch.tensor([weights])
    calibration = _samples(128, 9021, workload)
    held_out = _samples(192, 9022, workload)
    magnitude = PackedProjection.from_weight(weight, bits=bits, sparsity="2:4")
    activated = PackedProjection.from_weight(
        weight,
        bits=bits,
        sparsity="2:4",
        sparsity_selection="activation",
        calibration=calibration,
    )

    assert magnitude.masks.item() == 0b0011
    assert activated.masks.item() == 0b1100
    error_magnitude = evaluate_projection(
        magnitude, weight, held_out, workload=workload
    )["error"]
    error_activated = evaluate_projection(
        activated, weight, held_out, workload=workload
    )["error"]
    assert (
        error_activated["mean_squared_error"]
        < error_magnitude["mean_squared_error"] * 0.01
    )
    assert magnitude.codes.numel() == activated.codes.numel()


def _direct_mask(weight, data):
    options = tuple(combinations(range(4), 2))
    magnitude = tuple(
        sorted(sorted(range(4), key=lambda lane: -abs(float(weight[lane])))[:2])
    )

    def objective(kept):
        omitted = [lane for lane in range(4) if lane not in kept]
        error = data[:, omitted].double() @ weight[omitted].double()
        return error.square().mean().item(), kept != magnitude, kept

    return sum(1 << lane for lane in min(options, key=objective))


def test_activation_mask_scores_match_direct_errors_across_groups_and_padding(
    monkeypatch,
):
    rng = torch.Generator().manual_seed(631)
    weights = torch.randn(3, 11, generator=rng)
    data = torch.randn(25, 22, generator=rng)[:, ::2]
    residual = (4, 10)
    monkeypatch.setattr("slatequant._packing._GRAM_BATCH_ELEMENTS", 48)
    layer = PackedProjection.from_weight(
        weights,
        group_size=8,
        sparsity="2:4",
        sparsity_selection="activation",
        calibration=data,
        residual_columns=residual,
    )
    dense_weights = torch.nn.functional.pad(weights, (0, 1))
    dense_weights[:, list(residual)] = 0
    full_data = torch.nn.functional.pad(data, (0, 1))
    for row, (first, second) in enumerate(layer.masks.reshape(3, 2).tolist()):
        assert [first & 15, first >> 4, second & 15] == [
            _direct_mask(
                dense_weights[row, start : start + 4], full_data[:, start : start + 4]
            )
            for start in (0, 4, 8)
        ]
    torch.testing.assert_close(
        layer.residual_weight, weights[:, list(residual)], atol=0, rtol=0
    )


def test_zero_second_moments_preserve_magnitude_ties():
    weight = torch.tensor([[2.0, -4.0, 7.0, 1.0]])
    magnitude = PackedProjection.from_weight(weight, sparsity="2:4")
    activated = PackedProjection.from_weight(
        weight,
        sparsity="2:4",
        sparsity_selection="activation",
        calibration=torch.zeros(7, 4),
    )
    assert magnitude.masks.item() == 0b0110
    torch.testing.assert_close(activated.masks, magnitude.masks)
    torch.testing.assert_close(activated.codes, magnitude.codes)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"sparsity": "2:4", "sparsity_selection": "unknown"},
            "Sparsity selection must be",
        ),
        ({"sparsity_selection": "activation"}, "requires 2:4 sparsity"),
        (
            {"sparsity": "2:4", "sparsity_selection": "activation"},
            "requires calibration activations",
        ),
        (
            {
                "sparsity": "2:4",
                "sparsity_selection": "activation",
                "calibration": torch.empty(0, 4),
            },
            "nonempty row",
        ),
        (
            {
                "sparsity": "2:4",
                "sparsity_selection": "activation",
                "calibration": torch.full((5, 4), torch.nan),
            },
            "must be finite",
        ),
    ],
)
def test_activation_selection_validates_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        PackedProjection.from_weight(torch.ones(1, 4), **options)


def test_clipping_fit_reuses_the_activation_second_moments(monkeypatch):
    activations = _samples(128, 9021, "correlated")
    weight = torch.tensor([[7.0, -7.0, 4.0, -3.0]])
    calls = []

    def measure(rows):
        calls.append(rows.shape)
        return activation_gram(rows)

    monkeypatch.setattr("slatequant.projection.activation_gram", measure)
    result = calibrate_projection(
        weight, activations, sparsity="2:4", sparsity_selection="activation"
    )

    assert calls == [(128, 4)]
    assert result.projection.masks.item() == 0b1100
    assert result.mean_squared_error <= result.baseline_mean_squared_error


def test_command_line_fits_activation_masks_and_reports_held_out_error(
    tmp_path, capsys
):
    weight, calibration, held_out = (
        tmp_path / f"{name}.npy" for name in ("w", "cal", "held")
    )
    bundle = tmp_path / "weights.sqpack"
    np.save(weight, np.array([[7.0, -7.0, 4.0, -3.0]], dtype=np.float32))
    np.save(calibration, _samples(128, 9021, "correlated").numpy())
    np.save(held_out, _samples(192, 9022, "correlated").numpy())
    assert (
        main(
            [
                "pack",
                str(weight),
                str(bundle),
                "--sparsity",
                "2:4",
                "--calibration",
                str(calibration),
                "--sparsity-selection",
                "activation",
            ]
        )
        == 0
    )
    assert load_bundle(bundle)["projection"].masks.item() == 0b1100
    assert (
        main(
            [
                "evaluate",
                str(bundle),
                str(weight),
                str(held_out),
                "--workload",
                "separate",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["mean_squared_error"] < 0.1
