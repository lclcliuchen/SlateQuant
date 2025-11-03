"""Check projected storage costs against independently serialized models."""

import pytest
import torch
from torch import nn

from quik.checkpoint import _module_groups, _tensor_inventory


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
