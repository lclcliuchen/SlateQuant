"""Ownership boundaries for caller-provided models and storage views."""

import numpy as np
import pytest
import torch
from torch import nn

from slatequant._model_copy import _copy_model


class SliceOwner(nn.Module):
    def __init__(self, data, offset, next_offset):
        super().__init__()
        self.data = data
        self.next_offset = next_offset
        self.register_buffer("window", torch.from_numpy(data[offset : offset + 8]))

    def __deepcopy__(self, memo):
        return SliceOwner(self.data, self.next_offset, self.next_offset)


@pytest.mark.parametrize(("start", "offset"), [(0, 1), (5, 0), (7, 14)])
def test_distinct_wrappers_with_partially_overlapping_cpu_storage(start, offset):
    values = np.arange(24, dtype=np.float32)
    model = SliceOwner(values, start, offset)
    other = model.__deepcopy__({})
    assert other.window.data_ptr() != model.window.data_ptr()
    assert np.shares_memory(other.window.numpy(), model.window.numpy())
    with pytest.raises(ValueError, match="isolate tensor storage"):
        _copy_model(model)
    assert model.training


def test_adjacent_buffer_windows_are_disjoint():
    values = np.arange(16, dtype=np.float32)
    model = SliceOwner(values, 0, 8)
    clone = _copy_model(model)
    assert not clone.training and model.training
    clone.window.fill_(-100)
    torch.testing.assert_close(model.window, torch.arange(8, dtype=torch.float32))


def test_empty_and_tied_tensors_do_not_trigger_cross_copy_alias_errors():
    model = nn.Sequential(nn.Linear(7, 8))
    model.register_buffer("empty", torch.empty(0))
    model.register_parameter("alias", model[0].weight)
    model.register_buffer("tail", model[0].weight.detach().flatten()[1:])
    clone = _copy_model(model)
    assert clone.alias is clone[0].weight
    assert clone[0].weight.data_ptr() != model[0].weight.data_ptr()
    assert clone.tail.data_ptr() != model.tail.data_ptr()


@pytest.mark.parametrize("failure", ["returned", "shared", "failed"])
def test_invalid_model_clone_never_changes_source_mode(failure):
    class InvalidModel(nn.Sequential):
        def __deepcopy__(self, memo):
            if failure == "returned":
                return object()
            if failure == "failed":
                raise RuntimeError("copy failed")
            return self

    model = InvalidModel(nn.Linear(8, 4))
    model[0].eval()
    with pytest.raises(ValueError, match="isolate"):
        _copy_model(model)
    assert model.training and not model[0].training
