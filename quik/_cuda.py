"""Launch the packed integer projection on a PyTorch CUDA stream."""

from functools import lru_cache
from importlib.resources import files

import numpy as np
import torch

_THREADS = 128
_WARPS_PER_BLOCK = _THREADS // 32
_MAX_BLOCKS = 65_535
_KERNEL_NAMES = {
    (False, False): "quik_grouped_projection",
    (True, False): "quik_sparse_24_projection",
    (False, True): "quik_affine_grouped_projection",
    (True, True): "quik_affine_sparse_24_projection",
}


def require_cuda_device(device):
    """Check that a requested device can run the CUDA kernel."""
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise ValueError(
            "CUDA execution requires a CUDA build of PyTorch and an available NVIDIA GPU"
        )
    index = torch.cuda.current_device() if device.index is None else device.index
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable")
    if torch.cuda.get_device_capability(index) < (6, 1):
        raise ValueError(
            "CUDA packed projection requires compute capability 6.1 or newer"
        )
    return index


@lru_cache(maxsize=4)
def _cuda_kernel(sparse, affine):
    try:
        import cupy
    except ImportError as error:
        raise RuntimeError(
            "CUDA execution requires CuPy built for the installed CUDA Toolkit. "
            "Install the matching 'cuda12' or 'cuda13' extra."
        ) from error

    source = (files("quik") / "_grouped_projection.cu").read_text(encoding="utf-8")
    name = _KERNEL_NAMES[sparse, affine]
    return cupy, cupy.RawKernel(source, name, options=("--std=c++14", "--fmad=false"))


def grouped_projection(
    activations,
    activation_scales,
    weights,
    weight_scales,
    bits,
    *,
    masks=None,
    zero_points=None,
):
    """Compute integer group products and return FP64 sums on the same device."""
    device = activations.device
    rows, groups, width = activations.shape
    outputs, _, packed_width = weights.shape
    result = torch.empty((rows, outputs), dtype=torch.float64, device=device)
    if not rows:
        return result

    index = require_cuda_device(device)
    cupy, kernel = _cuda_kernel(masks is not None, zero_points is not None)
    blocks = min(
        _MAX_BLOCKS, (rows * outputs + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK
    )
    stream = torch.cuda.current_stream(device)
    arrays = (activations, activation_scales, weights, weight_scales, result)
    if masks is not None:
        arrays += (masks.contiguous(),)
    if zero_points is not None:
        arrays += (zero_points,)
    with (
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream, device_id=index),
    ):
        views = tuple(cupy.from_dlpack(tensor) for tensor in arrays)
        for tensor, view in zip(arrays, views, strict=True):
            if view.data.ptr != tensor.data_ptr():
                raise RuntimeError(
                    "The CUDA kernel requires shared PyTorch and CuPy buffer storage"
                )
            tensor.record_stream(stream)
        kernel(
            (blocks,),
            (_THREADS,),
            (
                *views,
                np.int64(rows),
                np.int64(outputs),
                np.int64(groups),
                np.int32(width),
                np.int32(packed_width),
                np.int32(bits),
            ),
        )
    return result
