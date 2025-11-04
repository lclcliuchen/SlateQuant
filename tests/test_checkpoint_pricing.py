"""Check projected storage costs against independently serialized models."""

from itertools import product

import pytest
import torch
from torch import nn

from quik import (
    LayerCalibrationOptions,
    PackedProjection,
    plan_projection_bindings,
    save_model_checkpoint,
)
from quik.budget import _option_mapping, _precision_layout
from quik.checkpoint import _module_groups, _tensor_inventory
from quik.checkpoint_pricing import _checkpoint_menu
from quik.transformers_cli import _template_bytes


def _decoder(device):
    with torch.device(device):
        linear = nn.Linear(9, 9)
        network = nn.Sequential(linear, nn.LayerNorm(9), linear).eval()
        network.register_buffer("positions", torch.arange(16), persistent=False)
        network.register_buffer("tied_positions", network.positions)
        return network


def test_unallocated_tensor_declarations_match_dense_aliases_and_flags():
    actual = _tensor_inventory(_module_groups(_decoder("cpu")), set())
    planned = _tensor_inventory(
        _module_groups(_decoder("meta")), set(), metadata_only=True
    )
    assert [row for row, _ in actual] == [row for row, _ in planned]
    assert len(planned) == 5
    assert all(tensor.is_meta for _, tensor in planned)
    assert planned[0][0]["aliases"] == [
        ["", "positions", "buffer", False],
        ["", "tied_positions", "buffer", True],
    ]


def test_only_shape_pricing_accepts_an_unallocated_tensor():
    with pytest.raises(ValueError, match="materialized contiguous CPU"):
        _tensor_inventory(_module_groups(_decoder("meta")), set())
    with pytest.raises(ValueError, match="contiguous meta"):
        _tensor_inventory(_module_groups(_decoder("cpu")), set(), metadata_only=True)
    shape = _decoder("meta")
    shape.register_buffer("stride", torch.empty(5, 4, device="meta").T)
    with pytest.raises(ValueError, match="contiguous meta"):
        _tensor_inventory(_module_groups(shape), set(), metadata_only=True)


def _price(model, layers):
    groups = _option_mapping(layers)
    targets, estimate = _precision_layout(
        model, groups, _template_bytes(model), 11, metadata_only=True
    )
    return _checkpoint_menu(model, groups, targets, estimate)


def _choice_stack(device, fixed):
    with torch.device(device):
        shared = nn.Linear(9, 9)
        model = nn.Sequential(shared, nn.Linear(9, 9, bias=False), shared).eval()
        if fixed:
            model.register_buffer("位置", torch.arange(16), persistent=False)
            model.register_buffer("also", model.位置)
        return model


@pytest.mark.parametrize("fixed", [False, True])
def test_price_all_assignments_with_tied_layers_and_optional_fixed_tensors(
    tmp_path, fixed
):
    menu = {
        "fp": None,
        "narrow": LayerCalibrationOptions(group_size=8, activation_bits=4, keep=2),
        "sparse": LayerCalibrationOptions(
            bits=8,
            group_size=8,
            sparsity="2:4",
            activation_mode="min-offset",
            activation_dtype="bfloat16",
        ),
    }
    layers = {"1": menu, "2": menu}
    prices = _price(_choice_stack("meta", fixed), layers)
    for labels in product(menu, repeat=2):
        allocation = dict(zip(layers, labels, strict=True))
        cost = prices.measure(allocation)
        model = _choice_stack("cpu", fixed)
        replacements = {}
        for name, label in allocation.items():
            if label == "fp":
                continue
            setting = menu[label]
            replacements[name] = PackedProjection.from_linear(
                model.get_submodule(name),
                bits=setting.bits,
                activation_bits=setting.activation_bits,
                sparsity=setting.sparsity,
                group_size=8,
                activation_mode=setting.activation_mode,
                activation_dtype=setting.activation_dtype,
                residual_columns=(0, 8) if setting.keep else (),
            )
        if not replacements:
            assert cost["tensor_bytes"] == _template_bytes(model)
            assert cost["checkpoint_bytes"] is cost["manifest_bytes"] is None
            assert not cost["manifest_within_limit"]
            continue
        plan_projection_bindings(model, replacements).apply()
        path = tmp_path / "-".join(labels)
        save_model_checkpoint(path, model)
        wire = path.read_bytes()
        metadata = int.from_bytes(wire[8:16], "little")
        assert cost == {
            "packed_projections": len(replacements),
            "tensor_bytes": len(wire) - 16 - metadata - 32,
            "manifest_bytes": metadata,
            "checkpoint_bytes": len(wire),
            "manifest_within_limit": True,
        }


def test_price_rejects_unknown_or_incomplete_assignments():
    prices = _price(
        _decoder("meta"), {"2": {"w4": LayerCalibrationOptions(group_size=8)}}
    )
    for allocation in ({}, None, {"0": "w4"}, {"2": "w4", "0": "w4"}):
        with pytest.raises(ValueError, match="exactly one"):
            prices.measure(allocation)
    for label in ("w8", [], None):
        with pytest.raises(ValueError, match="Unknown precision"):
            prices.measure({"2": label})
