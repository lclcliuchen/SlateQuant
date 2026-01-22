"""Verify independent CPU model snapshots before replacing registered layers."""

from copy import deepcopy
from itertools import chain

import torch
from torch import nn


def _registered_tensors(model):
    return {id(tensor): tensor for tensor in chain(model.parameters(), model.buffers())}


def _shares_storage(original, copied):
    # Separate NumPy slices can expose overlapping storage with different
    # starting addresses. Track both sets of half-open byte ranges in order.
    spans = []
    for owner, tensors in enumerate((original, copied)):
        for tensor in tensors.values():
            if tensor.layout != torch.strided or not tensor.numel():
                continue
            storage = tensor.untyped_storage()
            start = storage.data_ptr()
            spans.append((start, start + storage.nbytes(), owner))
    ends = [0, 0]
    for start, stop, owner in sorted(spans):
        if start < ends[1 - owner]:
            return True
        ends[owner] = max(ends[owner], stop)
    return False


def _copy_model(model, *, operation="Precision budget"):
    try:
        clone = deepcopy(model)
    except Exception as error:
        raise ValueError(f"{operation} could not isolate the CPU model") from error
    if not isinstance(clone, nn.Module):
        raise ValueError(f"{operation} could not isolate a registered module")
    original, copied = _registered_tensors(model), _registered_tensors(clone)
    if clone is model or original.keys() & copied.keys():
        raise ValueError(f"{operation} model copies must isolate registered tensors")
    if {id(module) for module in model.modules()} & {
        id(module) for module in clone.modules()
    }:
        raise ValueError(f"{operation} model copies must isolate registered modules")
    if any(nn.parameter.is_lazy(tensor) for tensor in copied.values()):
        raise ValueError(f"{operation} model copies need materialized tensors")

    if _shares_storage(original, copied):
        raise ValueError(f"{operation} model copies must isolate tensor storage")
    return clone.eval()
