"""Signed integer matrix products for packed CPU inference."""

import platform
import re
import sys

import torch

_INT8_MM = getattr(torch, "_int_mm", None)
_MAX_INT8_DOT_WIDTH = ((1 << 31) - 1) // (128 * 128)
_MIN_INT8_ROWS = 4
_MIN_INT8_OUTPUTS = 32
_MIN_INT8_WIDTH = 32


def _has_fast_single_row_int8():
    # Older arm64 macOS builds gained less from native INT8 for one row.
    version = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and version is not None
        and tuple(map(int, version.groups())) >= (2, 13)
    )


_FAST_SINGLE_ROW_INT8 = _has_fast_single_row_int8()


def use_int8_mm(activations, outputs):
    """Select native CPU INT8 dot products for sufficiently large tiles."""
    rows, width = activations.shape
    return (
        _INT8_MM is not None
        and (rows >= _MIN_INT8_ROWS or (rows == 1 and _FAST_SINGLE_ROW_INT8))
        and outputs >= _MIN_INT8_OUTPUTS
        and _MIN_INT8_WIDTH <= width <= _MAX_INT8_DOT_WIDTH
        and activations.device.type == "cpu"
        and activations.dtype == torch.int8
    )


def integer_mm(activations, weights):
    """Return INT32 dot products of signed activation and weight rows."""
    if use_int8_mm(activations, weights.shape[0]):
        try:
            return _INT8_MM(activations.contiguous(), weights.contiguous().T)
        except NotImplementedError:
            pass
    return activations.to(torch.int32) @ weights.to(torch.int32).T
