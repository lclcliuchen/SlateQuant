"""Plan and publish bounded local Safetensors exports of dense CPU decoders."""

import sys
from dataclasses import dataclass

import numpy as np
import torch

from .stock_import import _DTYPES, _IO_BYTES

_LABELS = {dtype: key for key, (dtype, _) in _DTYPES.items()}


@dataclass(frozen=True, eq=False)
class _Field:
    name: str
    dtype: str
    tensor: torch.Tensor

    @property
    def size(self):
        return self.tensor.numel() * self.tensor.element_size()

    def chunks(self):
        """Yield contiguous little-endian bytes with bounded conversion space."""
        tensor = self.tensor.detach().reshape(-1)
        step = max(1, _IO_BYTES // tensor.element_size())
        for offset in range(0, tensor.numel(), step):
            piece = tensor[offset : offset + step]
            if piece.is_floating_point() and not torch.isfinite(piece).all():
                raise ValueError(f"Non-finite values in export tensor {self.name!r}")
            raw = piece.view(torch.uint8)
            if piece.dtype == torch.bool and int(raw.max()) > 1:
                raise ValueError(
                    f"Invalid Boolean value in export tensor {self.name!r}"
                )
            view = raw.numpy()
            if sys.byteorder != "little" and tensor.element_size() > 1:
                view = view.view(np.dtype(f"u{tensor.element_size()}")).byteswap()
            yield memoryview(view).cast("B")


def _export_fields(state):
    """Emit a registered parameter once, keeping the first name for tied weights."""
    names, fields = {}, []
    for name, tensor in state.items():
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError("Invalid Safetensors export name")
        if (
            not isinstance(tensor, torch.Tensor)
            or torch.nn.parameter.is_lazy(tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.dtype not in _LABELS
            or tensor.ndim > 64
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(
                f"Expected a materialized contiguous CPU tensor for {name!r}"
            )
        if id(tensor) not in names:
            names[id(tensor)] = name
            fields.append(_Field(name, _LABELS[tensor.dtype], tensor))
    if not fields:
        raise ValueError("Cannot export an empty model state")
    return tuple(fields)
