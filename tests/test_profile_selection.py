"""Independent selection and validation for reused activation statistics."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    bind_input_profiles,
    calibrate_model,
    profile_model_inputs,
    rank_profile_columns,
)


@pytest.fixture
def prepared():
    model = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 6), nn.Linear(6, 2))
    values = torch.arange(64).reshape(8, 8).float() - 21
    profiles = profile_model_inputs(model, ["0", "1", "2"], [values])
    return model, profiles


@pytest.mark.parametrize("metric", ["weighted-peak", "peak", "rms", "weighted-rms"])
def test_profiled_layers_hold_different_widths_without_running_a_forward(
    prepared, metric
):
    model, profiles = prepared
    model[1].eval()
    flags = [m.training for m in model.modules()]
    wide = LayerCalibrationOptions(keep=2, keep_fraction=0.25, weight_method="gptq")
    fixed = LayerCalibrationOptions(residual_columns=(2, 3))
    original = {"0": wide, "1": wide, "2": fixed}

    def reject(*args):
        pytest.fail("Profile binding must not execute the network")

    hook = model.register_forward_pre_hook(reject)
    try:
        bound = bind_input_profiles(model, original, profiles, metric=metric)
    finally:
        hook.remove()
    assert original == {"0": wide, "1": wide, "2": fixed}
    assert [m.training for m in model.modules()] == flags
    order = rank_profile_columns(model, profiles, 2, fraction=0.25, metric=metric)
    for name, count in (("0", 2), ("1", 4)):
        assert len(bound[name].residual_columns) == count
        assert bound[name] == replace(
            wide, keep=0, keep_fraction=0, residual_columns=order[name]
        )
    assert bound["2"] is fixed
    result = calibrate_model(model, bound, [torch.randn(18, 8)], max_rows=5)
    assert {name: item.residual_columns for name, item in result.layers.items()} == {
        name: spec.residual_columns for name, spec in bound.items()
    }


def test_binding_can_reuse_a_profile_subset_and_skip_dense_columns(prepared):
    model, profiles = prepared
    skip = LayerCalibrationOptions()
    layers = {"0": LayerCalibrationOptions(keep=2), "1": skip}
    selected = bind_input_profiles(model, layers, {"0": profiles["0"]})
    assert selected["1"] is skip
    assert selected == bind_input_profiles(model, layers, profiles)
    with pytest.raises(ValueError, match="Missing input profile"):
        bind_input_profiles(model, layers, {"1": profiles["1"]})
    with torch.no_grad():
        model[0].weight[0, 0] += 1
    with pytest.raises(ValueError, match="does not match"):
        bind_input_profiles(model, layers, profiles)


@pytest.mark.parametrize(
    ("setting", "reason"),
    [
        (LayerCalibrationOptions(keep=9), "input width"),
        (LayerCalibrationOptions(keep_fraction=0.01), "automatically selected"),
        (LayerCalibrationOptions(residual_columns=(7,)), "automatically selected"),
        (
            LayerCalibrationOptions(keep=2, residual_selection="activation-peak"),
            "one residual",
        ),
    ],
)
def test_binding_rejects_invalid_or_unused_profile_requests(prepared, setting, reason):
    model, profiles = prepared
    with pytest.raises(ValueError, match=reason):
        bind_input_profiles(model, {"0": setting}, profiles)
    assert all(m.training for m in model.modules())


def test_validate_every_requested_layer_before_ranking_any_columns(
    prepared, monkeypatch
):
    from slatequant import profile_selection

    model, profiles = prepared

    def unexpected(*args):
        pytest.fail("Ranked columns before validating the full profile menu")

    monkeypatch.setattr(profile_selection, "_profile_order", unexpected)
    states = [module.training for module in model.modules()]
    with pytest.raises(ValueError, match="Missing input profile for '1'"):
        bind_input_profiles(
            model,
            {
                "0": LayerCalibrationOptions(keep=1),
                "1": LayerCalibrationOptions(keep=2),
            },
            {"0": profiles["0"]},
        )
    assert states == [module.training for module in model.modules()]
