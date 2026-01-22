"""Sensitivity trials must be attributable to the selected projections."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from slatequant import PackedProjection, plan_projection_bindings
from slatequant._restoration import _matching_projections, _RestorationPlan
from slatequant.causal import _registered_payload


def _models():
    torch.manual_seed(4197)
    original = nn.Sequential(
        nn.Linear(8, 8),
        nn.LayerNorm(8),
        nn.Sequential(nn.Linear(8, 4, bias=False), nn.Linear(4, 8)),
    ).eval()
    original.register_buffer("positions", torch.arange(12), persistent=False)
    original.backup = original[0]
    original.alias = original[1]
    packed = deepcopy(original)
    plan_projection_bindings(
        packed,
        {
            name: PackedProjection.from_linear(
                original.get_submodule(name), bits=4, group_size=4
            )
            for name in ("0", "2.0")
        },
    ).apply()
    return original, packed


def test_matching_layers_are_distinct_and_preserve_shared_paths():
    dense, packed = _models()
    matched = _matching_projections(dense, packed)
    assert list(matched) == ["0", "2.0"]
    assert matched["0"].binding.paths == ("0", "backup")
    assert matched["0"].original is dense[0]
    assert matched["0"].packed is packed.backup
    assert matched["2.0"].original is dense[2][0]
    assert matched["2.0"].packed is packed[2][0]
    assert matched["2.0"].binding.has_bias is False


@pytest.mark.parametrize("different", ["positions", "2.1.weight", "1.bias"])
def test_unrelated_state_changes_are_detected(different):
    dense, packed = _models()
    state = dict(packed.named_buffers()) | dict(packed.named_parameters())
    with torch.no_grad():
        state[different].flatten()[0] += 1
    with pytest.raises(ValueError, match="Unpacked tensor differs"):
        _matching_projections(dense, packed)


def test_unrelated_layer_alias_and_tensor_layout_are_checked():
    dense, packed = _models()
    packed.alias = deepcopy(packed.alias)
    with pytest.raises(ValueError, match="module trees"):
        _matching_projections(dense, packed)
    packed.alias = packed[1]
    packed[2][1].double()
    with pytest.raises(ValueError, match="tensor metadata"):
        _matching_projections(dense, packed)


def test_dense_only_and_wrong_projection_shapes_are_rejected():
    dense, packed = _models()
    with pytest.raises(ValueError, match="packed child"):
        _matching_projections(dense, dense)
    packed[2][0] = PackedProjection.from_linear(nn.Linear(8, 8), bits=4, group_size=4)
    with pytest.raises(ValueError, match="shape or bias"):
        _matching_projections(dense, packed)


def test_repeated_joint_trials_restore_both_models_even_on_error():
    dense, packed = _models()
    plan = _RestorationPlan(dense, packed)
    before = dict(packed.named_modules(remove_duplicate=False))
    source = dict(dense.named_modules(remove_duplicate=False))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="head failure"):
            with plan.restore(("0", "2.0")):
                assert packed[0] is packed.backup is dense[0]
                assert packed[2][0] is dense[2][0]
                assert packed[2][1] is before["2.1"]
                raise RuntimeError("head failure")
        assert before == dict(packed.named_modules(remove_duplicate=False))
        assert source == dict(dense.named_modules(remove_duplicate=False))


def test_overlapping_nested_trial_cannot_displace_the_outer_replacement():
    dense, packed = _models()
    plan = _RestorationPlan(dense, packed)
    first, second = packed[0], packed[2][0]
    with plan.restore(("2.0",)):
        with pytest.raises(ValueError, match="changed before trial"):
            with plan.restore(("0", "2.0")):
                pytest.fail("overlap should prevent execution")
        assert packed[2][0] is dense[2][0]
        assert packed[0] is packed.backup is first
    assert packed[2][0] is second


@pytest.mark.parametrize("names", [(), ("0", "1"), ("backup",)])
def test_noncanonical_or_empty_replacements_leave_all_slots_unchanged(names):
    dense, packed = _models()
    plan = _RestorationPlan(dense, packed)
    before = dict(packed.named_modules(remove_duplicate=False))
    with pytest.raises(ValueError, match="packed projection"):
        with plan.restore(names):
            pytest.fail("invalid trial")
    assert before == dict(packed.named_modules(remove_duplicate=False))


@pytest.mark.parametrize("layers", [("0",), ("2.0",), ("0", "2.0")])
def test_trial_price_agrees_with_live_unique_tensors(layers):
    dense, packed = _models()
    plan = _RestorationPlan(dense, packed)
    price = plan.price(layers)
    before = _registered_payload(packed)["logical_tensor_bytes"]
    with plan.restore(layers):
        after = _registered_payload(packed)["logical_tensor_bytes"]
    assert price["tensor_byte_delta"] == after - before
    assert price["restored_dense_bytes"] == sum(
        4 * parameter.numel()
        for name in layers
        for parameter in dense.get_submodule(name).parameters()
    )
    assert price["removed_packed_bytes"] == sum(
        buf.element_size() * buf.numel()
        for name in layers
        for buf in packed.get_submodule(name).buffers()
    )


def test_cost_can_fall_when_restoring_high_residual_layers():
    dense = nn.Sequential(nn.Linear(8, 8, bias=False)).eval()
    packed = deepcopy(dense)
    projection = PackedProjection.from_linear(
        dense[0], bits=8, group_size=4, residual_columns=tuple(range(7))
    )
    plan_projection_bindings(packed, {"0": projection}).apply()
    plan = _RestorationPlan(dense, packed)
    assert plan.price(("0",))["tensor_byte_delta"] < 0


@pytest.mark.parametrize("names", [(), ("0",), ("2.0",), ("0", "2.0")])
def test_restoration_prices_match_exported_checkpoint_with_aliases(tmp_path, names):
    from contextlib import nullcontext

    from slatequant import save_model_checkpoint

    dense, packed = _models()
    plan = _RestorationPlan(dense, packed)
    estimate = plan.checkpoint_price(names)
    with plan.restore(names) if names else nullcontext():
        assert (
            estimate["tensor_bytes"]
            == _registered_payload(packed)["logical_tensor_bytes"]
        )
        assert estimate["packed_projections"] == 2 - len(names)
        if len(names) == 2:
            assert estimate["manifest_bytes"] is estimate["checkpoint_bytes"] is None
            return
        output = tmp_path / "weights"
        save_model_checkpoint(output, packed)
        binary = output.read_bytes()
        assert len(binary) == estimate["checkpoint_bytes"]
        assert int.from_bytes(binary[8:16], "little") == estimate["manifest_bytes"]


def test_checkpoint_price_refuses_unpacked_names():
    dense, packed = _models()
    with pytest.raises(ValueError, match="Unknown packed layer"):
        _RestorationPlan(dense, packed).checkpoint_price(("2.1",))
