"""Signed integer matrix products for packed CPU inference."""

import torch

_INT8_MM = getattr(torch, "_int_mm", None)
_MAX_INT8_DOT_WIDTH = ((1 << 31) - 1) // (128 * 128)
_MIN_INT8_ROWS = 4
_MIN_INT8_OUTPUTS = 32
_MIN_INT8_WIDTH = 32


def use_int8_mm(activations, outputs):
    """Select native CPU INT8 dot products for sufficiently large tiles."""
    rows, width = activations.shape
    return (
        _INT8_MM is not None
        and activations.device.type == "cpu"
        and activations.dtype == torch.int8
        and rows >= _MIN_INT8_ROWS
        and outputs >= _MIN_INT8_OUTPUTS
        and _MIN_INT8_WIDTH <= width <= _MAX_INT8_DOT_WIDTH
    )


def integer_mm(activations, weights):
    """Return INT32 dot products of signed activation and weight rows."""
    if use_int8_mm(activations, weights.shape[0]):
        try:
            return _INT8_MM(activations.contiguous(), weights.contiguous().T)
        except NotImplementedError:
            pass
    return activations.to(torch.int32) @ weights.to(torch.int32).T
