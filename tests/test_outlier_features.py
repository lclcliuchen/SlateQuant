from random import Random

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from quik import (
    LayerCalibrationOptions,
    calibrate_model,
    calibrate_projection,
    load_bundle,
    load_model_checkpoint,
    plan_precision_budget,
    rank_residual_columns,
    save_model_checkpoint,
)
from quik.cli import main


class SharedOutlierProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Linear(9, 3)
        self.alias = self.path

    def forward(self, rows):
        return self.path(rows) + self.alias(input=rows * 0.5)


def test_activation_peaks_include_every_fit_row_when_the_reservoir_misses_them():
    source = SharedOutlierProjection()
    generator = torch.Generator().manual_seed(444)
    rows = torch.randn(3, 5, 9, generator=generator).transpose(0, 1)
    assert not rows.is_contiguous()
    dims = rows.shape[:2]
    observed = dims[0] * dims[1]
    random = Random("785:alias")
    retained_index = 0
    for index in range(1, 2 * observed):
        if random.randrange(index + 1) == 0:
            retained_index = index % observed
    omitted = (retained_index + 7) % observed
    rows[omitted // dims[1], omitted % dims[1], 2] = 43
    rows[omitted // dims[1], omitted % dims[1], 8] = -51
    options = LayerCalibrationOptions(
        group_size=4,
        keep=1,
        keep_fraction=0.250,
        residual_selection="activation-peak",
    )
    fitted = calibrate_model(source, {"path": options}, [rows], max_rows=1, seed=785)
    report = fitted.layers["path"]
    assert report.residual_columns == (2, 8)
    assert report.observed_rows == report.peak_profile_rows == 2 * observed
    assert report.sampled_rows == 1 and report.calls == 2
    assert report.binding.paths == ("alias", "path")
    assert source.training and source.path is source.alias

    one = torch.zeros(18)[::2]
    one[6] = -100
    assert one.ndim == 1 and not one.is_contiguous()
    isolated = calibrate_model(
        source,
        {
            "path": LayerCalibrationOptions(
                group_size=4,
                keep=1,
                residual_selection="activation-peak",
            )
        },
        [one],
        max_rows=1,
    )
    assert isolated.layers["path"].residual_columns == (6,)

    rows[omitted // dims[1], omitted % dims[1], 2] = float("nan")
    with pytest.raises(RuntimeError, match="Calibration forward failed") as failure:
        calibrate_model(source, {"path": options}, [rows], max_rows=1, seed=785)
    assert "non-finite peak profile" in str(failure.value.__cause__)
    assert source.training and not source.path._forward_pre_hooks


@pytest.mark.parametrize("mode,dtype", [("affine", None), ("min-offset", "bfloat16")])
def test_odd_tail_retained_columns_keep_exact_fp32_contributions(mode, dtype):
    inputs = torch.tensor(
        [
            [1, 50, -6, 2, 3, -7, -80, 0, 120],
            [1, -100, 6, 2, 3, 7, 15, 0, -94],
        ],
        dtype=torch.float32,
    )
    retained = (1, 6, 8)
    weight = torch.zeros(2, 9)
    weight[:, retained] = torch.tensor([[1.1875, 2.25, 0.8], [4.7, -1.5, 1.25]])
    bias = torch.tensor([0.355, -0.25])
    projection = calibrate_projection(
        weight,
        inputs,
        group_size=4,
        bits=4,
        activation_bits=4,
        activation_mode=mode,
        activation_dtype=dtype,
        bias=bias,
        keep_fraction=3 / 9,
        residual_selection="activation-peak",
    ).projection
    assert projection.residual_columns.tolist() == list(retained)
    assert projection.shape.groups == 3 and projection.codes.shape[-1] == 2
    assert not projection.codes.any()
    expected = F.linear(
        inputs[:, retained].double(), weight[:, retained].double(), bias.double()
    )
    torch.testing.assert_close(projection(inputs), expected.float(), rtol=0, atol=0)

    changed = inputs.clone()
    changed[:, retained] *= 1000
    original = projection.prepare_activations(inputs)
    later = projection.prepare_activations(changed)
    assert original.code_bytes == later.code_bytes
    for first, second in zip(original._groups, later._groups, strict=True):
        if first is not None:
            torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(
        projection(later),
        F.linear(
            changed[:, retained].double(), weight[:, retained].double(), bias.double()
        ).float(),
        rtol=0,
        atol=0,
    )


def test_peak_selection_fraction_count_ties_and_explicit_conflict():
    weight = torch.tensor([[10.0, 0.001, 0.001, 10.0]])
    fit = torch.tensor([[2.0, 50.0, -50.0, 3.0]])
    assert rank_residual_columns(weight, fit, 1) == (3,)
    assert rank_residual_columns(
        weight, fit, 1, fraction=0.5, method="activation-peak"
    ) == (1, 2)
    assert rank_residual_columns(weight, fit, 1, method="activation-peak") == (1,)
    assert rank_residual_columns(weight, fit, 3, fraction=0.25) == (0, 1, 3)
    with pytest.raises(ValueError, match="explicit.*automatic"):
        calibrate_projection(weight, fit, residual_columns=(0,), keep=1)
    for invalid in (float("nan"), float("inf"), -0.25, 1.25, True):
        with pytest.raises(ValueError, match="feature fraction"):
            rank_residual_columns(weight, fit, fraction=invalid)


def test_budget_and_model_archive_count_fractional_kept_columns(tmp_path):
    source = SharedOutlierProjection().eval()
    rng = torch.Generator().manual_seed(43)
    fit = torch.randn(4, 9, generator=rng)
    fit[:, 7:] *= 80
    rank = torch.randn(5, 9, generator=rng)
    options = {
        "path": {
            "mixed": LayerCalibrationOptions(
                group_size=4,
                keep_fraction=0.25,
                residual_selection="activation-peak",
            )
        }
    }
    failed = plan_precision_budget(
        source,
        options,
        [fit],
        [rank],
        max_model_bytes=105,
        workload="bound",
    )
    assert failed.status == "infeasible" and failed.minimum_model_bytes == 106
    result = plan_precision_budget(
        source,
        options,
        [fit],
        [rank],
        search="joint",
        max_model_bytes=106,
        workload="bound",
    )
    assert result.measured_model_bytes == result.minimum_model_bytes == 106
    assert result.projections["path"].residual_columns.tolist() == [7, 8]
    path = tmp_path / "outliers.qmc"
    save_model_checkpoint(path, result.model)
    restored = load_model_checkpoint(path, SharedOutlierProjection())
    assert restored.path is restored.alias
    torch.testing.assert_close(restored(rank), result.model(rank), rtol=0, atol=0)


def test_pack_cli_calibrates_activation_peaks_and_round_trips_bundle(tmp_path):
    weight = tmp_path / "weights.npy"
    data = tmp_path / "fit.npy"
    archive = tmp_path / "outliers.quik"
    np.save(weight, np.array([[10.0, 0.5, 0.25, 0.375]], dtype=np.float32))
    np.save(data, np.array([[3.0, 50.0, -60.0, 25.0]], dtype=np.float32))
    assert (
        main(
            [
                "pack",
                str(weight),
                str(archive),
                "--calibration",
                str(data),
                "--keep",
                "1",
                "--keep-fraction",
                "0.5",
                "--residual-selection",
                "activation-peak",
                "--activation-mode",
                "min-offset",
                "--fit-scales",
            ]
        )
        == 0
    )
    projection = load_bundle(archive)["projection"]
    assert projection.residual_columns.tolist() == [1, 2]
    assert projection.shape.activation_mode == "min-offset"
