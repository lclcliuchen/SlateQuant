"""Compare geometry-only allocation with the ordinary materialized CPU path."""

import json

import pytest
import torch
from torch import nn

from slatequant import LayerCalibrationOptions, estimate_precision_budget
from slatequant.budget import _option_mapping, _precision_layout
from slatequant.model import _resolve_targets


def _stack(device):
    with torch.device(device):
        shared = nn.Linear(17, 9)
        network = nn.Sequential(shared, nn.Linear(9, 17, bias=False), shared).eval()
        network.register_buffer("positions", torch.arange(40), persistent=False)
        network.register_buffer("alias", network.positions)
        return network


def test_shape_pricing_preserves_shared_layer_and_buffer_charges():
    choices = {
        "2": {
            "dense": None,
            "sparse": LayerCalibrationOptions(group_size=8, keep=3, sparsity="2:4"),
            "packed": LayerCalibrationOptions(bits=8, group_size=8),
        }
    }
    groups = _option_mapping(choices)
    expected = estimate_precision_budget(_stack("cpu"), choices, max_rows=11)
    assert expected.fixed_model_bytes == 4 * 9 * 17 + 8 * 40
    _, actual = _precision_layout(
        _stack("meta"), groups, expected.original_model_bytes, 11, metadata_only=True
    )
    assert actual == expected


@pytest.mark.parametrize("packed", [False, True])
def test_pricing_snapshot_round_trips_and_cannot_modify_the_menu(packed):
    options = {"dense": None}
    if packed:
        options["w4"] = LayerCalibrationOptions(group_size=8)
    estimate = estimate_precision_budget(_stack("cpu"), {"0": options}, max_rows=7)
    report = estimate.report()
    assert json.loads(json.dumps(report)) == report
    assert report["sample_capacity_bytes"] == (7 * 17 * 4 if packed else 0)
    report["layer_bytes"]["0"].clear()
    report["fit_round_bytes"].append(99)
    assert estimate.layer_bytes["0"]["dense"] == (17 + 1) * 9 * 4
    assert estimate.fit_round_bytes == ((7 * 17 * 4,) if packed else ())


@pytest.mark.parametrize("site", ["parameter", "buffer"])
def test_shape_pricing_rejects_mixed_devices_without_weakening_execution(site):
    model = _stack("meta")
    with pytest.raises(ValueError, match="CPU"):
        _resolve_targets(model, ("0",))
    if site == "buffer":
        model.register_buffer("unexpected", torch.ones(1))
    else:
        model.register_parameter("unexpected", nn.Parameter(torch.ones(1)))
    with pytest.raises(ValueError, match="meta device"):
        _resolve_targets(model, ("0",), metadata_only=True)


def test_shape_pricing_still_rejects_double_charging_and_shared_parameters():
    model = _stack("meta")
    with pytest.raises(ValueError, match="tied module"):
        _resolve_targets(model, ("0", "2"), metadata_only=True)
    model.add_module("other", nn.Linear(17, 9, device="meta"))
    model.other.weight = model[0].weight
    with pytest.raises(ValueError, match="shares a parameter"):
        _resolve_targets(model, ("0",), metadata_only=True)
