"""Verify independent CPU model snapshots before replacing registered layers."""

from copy import deepcopy
from itertools import chain

import torch
from torch import nn


def _registered_tensors(model):
    return {id(tensor): tensor for tensor in chain(model.parameters(), model.buffers())}


def _copy_model(model, *, operation="Precision budget"):
    try:
        clone = deepcopy(model)
    except Exception as error:
        raise ValueError(f"{operation} could not isolate the CPU model") from error
    original, copied = _registered_tensors(model), _registered_tensors(clone)
    if clone is model or original.keys() & copied.keys():
        raise ValueError(f"{operation} model copies must isolate registered tensors")
    if {id(module) for module in model.modules()} & {
        id(module) for module in clone.modules()
    }:
        raise ValueError(f"{operation} model copies must isolate registered modules")
    if any(nn.parameter.is_lazy(tensor) for tensor in copied.values()):
        raise ValueError(f"{operation} model copies need materialized tensors")

    def storage_addresses(tensors):
        return {
            tensor.untyped_storage().data_ptr()
            for tensor in tensors.values()
            if tensor.layout == torch.strided and tensor.numel()
        }

    if storage_addresses(original) & storage_addresses(copied):
        raise ValueError(f"{operation} model copies must isolate tensor storage")
    return clone.eval()
