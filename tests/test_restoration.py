"""Sensitivity trials must be attributable to the selected projections."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from quik import PackedProjection, plan_projection_bindings
from quik._restoration import _matching_projections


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
