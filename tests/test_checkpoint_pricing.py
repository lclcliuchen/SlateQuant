"""Check projected storage costs against independently serialized models."""

import json
from itertools import product

import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    PackedProjection,
    inspect_stock_model,
    plan_projection_bindings,
    save_model_checkpoint,
)
from slatequant.budget import _option_mapping, _precision_layout
from slatequant.checkpoint import _module_groups, _tensor_inventory
from slatequant.checkpoint_pricing import _checkpoint_menu, _resolve_assignment
from slatequant.cli import main
from slatequant.transformers_cli import _template_bytes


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


def _price(model, layers, *, metadata_only=True):
    groups = _option_mapping(layers)
    targets, estimate = _precision_layout(
        model, groups, _template_bytes(model), 11, metadata_only=metadata_only
    )
    return _checkpoint_menu(
        model, groups, targets, estimate, metadata_only=metadata_only
    )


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
    assert prices == _price(_choice_stack("cpu", fixed), layers, metadata_only=False)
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


def test_materialized_price_checks_unselected_storage():
    layers = {"1": {"w4": LayerCalibrationOptions(group_size=8)}}
    model = _choice_stack("cpu", False)
    model.register_buffer("view", model[0].weight.detach().view(-1))
    with pytest.raises(ValueError, match="share storage"):
        _price(model, layers, metadata_only=False)


def test_resolved_assignment_uses_the_menu_order_and_detaches_from_input():
    choices = {"a": {"fp": None}, "b": {"x": LayerCalibrationOptions()}}
    supplied = {"b": "x", "a": "fp"}
    result = _resolve_assignment(choices, supplied)
    supplied.clear()
    assert list(result.items()) == [("a", "fp"), ("b", "x")]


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


def test_cli_prices_one_allocation_with_optional_source_receipt(
    decoder, tmp_path, capsys
):
    name = "model.layers.0.mlp.down_proj"
    path = tmp_path / "allocation.json"
    allocation = {name: "w4a4"}
    path.write_text(json.dumps(allocation))
    args = ["estimate-stock", str(decoder), "--layer", name, "--allocation", str(path)]
    assert main(args) == 0
    ordinary = json.loads(capsys.readouterr().out)
    assert ordinary["allocation"] == allocation
    assert "source" not in ordinary
    assert (
        ordinary["checkpoint"]["tensor_bytes"]
        == ordinary["fixed_model_bytes"] + ordinary["layer_bytes"][name]["w4a4"]
    )
    assert (
        ordinary["checkpoint"]["checkpoint_bytes"]
        > ordinary["checkpoint"]["tensor_bytes"]
    )
    for flag, verified in (("--headers-only", False), ("--with-source", True)):
        assert main([*args, flag]) == 0
        checked = json.loads(capsys.readouterr().out)
        assert checked.pop("source") == inspect_stock_model(
            decoder, verify_weights=verified
        )
        assert checked == ordinary
    with pytest.raises(SystemExit):
        main([*args, "--expect-model-sha256", "0" * 64])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "raw,reason",
    [
        ("null", "nonempty JSON object"),
        ("[]", "nonempty JSON object"),
        ('{"x":"w4a4","x":5}', "Invalid allocation JSON"),
        ('{"other":"w4a4"}', "exactly one"),
        ('{"model.layers.0.mlp.down_proj":"bad"}', "Unknown precision"),
        (" " * (1 << 20) + "{}", "JSON byte limit"),
    ],
)
def test_invalid_allocation_is_not_treated_as_an_ordinary_estimate(
    decoder, tmp_path, capsys, raw, reason
):
    path = tmp_path / "selection"
    path.write_text(raw)
    with pytest.raises(SystemExit) as error:
        main(
            [
                "estimate-stock",
                str(decoder),
                "--allocation",
                str(path),
                "--layer",
                "model.layers.0.mlp.down_proj",
            ]
        )
    error_output = capsys.readouterr()
    assert error.value.code == 2 and not error_output.out
    assert reason in error_output.err


@pytest.mark.parametrize("device", ["meta", "cpu"])
def test_precision_estimate_must_include_all_fixed_storage(device):
    from dataclasses import replace

    model = _decoder(device)
    groups = _option_mapping({"0": {"int4": LayerCalibrationOptions(group_size=8)}})
    targets, estimate = _precision_layout(
        model, groups, _template_bytes(model), 11, metadata_only=device == "meta"
    )
    # A duplicate buffer alias needs one registration record and one payload.
    assert estimate.fixed_model_bytes == 16 * 8 + 2 * 9 * 4
    with pytest.raises(ValueError, match="fixed checkpoint tensors"):
        _checkpoint_menu(
            model,
            groups,
            targets,
            replace(estimate, fixed_model_bytes=16 * 8 * 2 + 2 * 9 * 4),
            metadata_only=device == "meta",
        )


def test_live_size_check_honors_the_exact_tensor_limit(tmp_path):
    from slatequant.checkpoint import _model_checkpoint_bytes

    model = _choice_stack("cpu", True)
    projection = PackedProjection.from_linear(model[1], bits=4, group_size=8)
    plan_projection_bindings(model, {"1": projection}).apply()
    count = sum(
        t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()]
    )
    output = tmp_path / "actual"
    save_model_checkpoint(output, model, max_tensor_bytes=count)
    assert (
        _model_checkpoint_bytes(model, max_tensor_bytes=count) == output.stat().st_size
    )
    with pytest.raises(ValueError, match="(limit|maximum|exceed)"):
        _model_checkpoint_bytes(model, max_tensor_bytes=count - 1)
