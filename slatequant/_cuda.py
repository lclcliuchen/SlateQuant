"""Launch the packed integer projection on a PyTorch CUDA stream."""

from functools import lru_cache
from importlib.resources import files

import numpy as np
import torch

_THREADS = 128
_WARPS_PER_BLOCK = _THREADS // 32
_MAX_BLOCKS = 65_535
_TILE_ROWS = 4
_TILE_COLUMNS = 32
_TILE_MIN_WIDTH = 32
_MMA_ROWS = 16
_MMA_COLUMNS = 8
_MMA_MIN_WIDTH = 64
_MMA_INT8_MIN_WIDTH = 32
_MMA_RESIDUAL_SHARED_BYTES = _WARPS_PER_BLOCK * _MMA_ROWS * _MMA_COLUMNS * 8
MAX_FUSED_RESIDUALS = 128
_KERNEL_NAMES = {
    (False, "symmetric"): "slatequant_grouped_projection",
    (True, "symmetric"): "slatequant_sparse_24_projection",
    (False, "affine"): "slatequant_affine_grouped_projection",
    (True, "affine"): "slatequant_affine_sparse_24_projection",
    (False, "min-offset"): "slatequant_min_offset_grouped_projection",
    (True, "min-offset"): "slatequant_min_offset_sparse_24_projection",
}
_TILED_KERNEL_NAMES = {
    (False, False): "slatequant_tiled_dense_projection",
    (True, False): "slatequant_tiled_sparse_projection",
    (False, True): "slatequant_tiled_dense_fused_projection",
    (True, True): "slatequant_tiled_sparse_fused_projection",
}
_DENSE_MMA_KERNEL_NAMES = {
    (4, False): "slatequant_mma_grouped_projection",
    (4, True): "slatequant_mma_fused_grouped_projection",
    (8, False): "slatequant_mma_int8_grouped_projection",
    (8, True): "slatequant_mma_int8_fused_projection",
}
_QUANTIZATION_KERNEL_NAMES = {
    "symmetric": "slatequant_quantize_symmetric",
    "affine": "slatequant_quantize_affine",
    "min-offset": "slatequant_quantize_min_offset",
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


@lru_cache(maxsize=20)
def _cuda_kernel(name, *, source_name="_grouped_projection.cu"):
    try:
        import cupy
    except ImportError as error:
        raise RuntimeError(
            "CUDA execution requires CuPy built for the installed CUDA Toolkit. "
            "Install the matching 'cuda12' or 'cuda13' extra."
        ) from error

    source = (files("slatequant") / source_name).read_text(encoding="utf-8")
    return cupy, cupy.RawKernel(source, name, options=("--std=c++14", "--fmad=false"))


def _launch(cupy, kernel, device, index, blocks, arrays, dimensions, **options):
    stream = torch.cuda.current_stream(device)
    with (
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream, device_id=index),
    ):
        arguments = []
        for tensor in arrays:
            if tensor is None:
                # RawKernel passes NumPy scalars by value. CUDA pointers are 64-bit.
                arguments.append(np.uint64(0))
                continue
            view = cupy.from_dlpack(tensor)
            if view.data.ptr != tensor.data_ptr():
                raise RuntimeError(
                    "The CUDA kernel requires shared PyTorch and CuPy buffer storage"
                )
            tensor.record_stream(stream)
            arguments.append(view)
        kernel((blocks,), (_THREADS,), (*arguments, *dimensions), **options)


def quantize_activations(
    rows, width, groups, bits, mode, *, included=None, activation_dtype=None
):
    """Pack validated finite FP32 rows directly on the active CUDA stream."""
    row_count, inputs = rows.shape
    if (
        rows.dtype != torch.float32
        or not 1 <= width <= min(inputs, 131072)
        or groups != (inputs + width - 1) // width
        or bits not in (4, 8)
    ):
        raise ValueError("CUDA quantization requires matching FP32 group geometry")
    name = _QUANTIZATION_KERNEL_NAMES.get(mode)
    if name is None:
        raise ValueError("CUDA quantization requires a supported activation mode")
    device = rows.device
    min_offset = mode == "min-offset"
    if min_offset:
        if activation_dtype not in ("float16", "bfloat16"):
            raise ValueError(
                "CUDA min-offset quantization requires float16 or bfloat16"
            )
        if included is not None and (
            not torch.is_tensor(included)
            or included.device != device
            or included.dtype != torch.bool
            or included.layout != torch.strided
            or included.is_nested
            or included.shape != (inputs,)
        ):
            raise ValueError(
                "CUDA min-offset requires one boolean mask value per input"
            )
    elif included is not None or activation_dtype is not None:
        raise ValueError("A mask and activation dtype require min-offset quantization")
    code_width = (width * bits + 7) // 8
    dtype = torch.uint8 if bits == 4 else torch.int8
    codes = torch.empty((row_count, groups, code_width), dtype=dtype, device=device)
    scales = torch.empty((row_count, groups), dtype=torch.float32, device=device)
    offsets = (
        torch.empty((row_count, groups), dtype=torch.int32, device=device)
        if mode != "symmetric"
        else None
    )
    minimums = torch.empty_like(scales) if min_offset else None
    if row_count:
        rows = rows.resolve_neg()
        index = require_cuda_device(device)
        cupy, kernel = _cuda_kernel(name, source_name="_quantize_activations.cu")
        blocks = min(
            _MAX_BLOCKS, (row_count * groups + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK
        )
        dimensions = (
            np.int64(row_count),
            np.int64(inputs),
            np.int64(groups),
            np.int64(rows.stride(0)),
            np.int64(rows.stride(1)),
            np.int32(width),
            np.int32(bits),
        )
        arrays = (rows, codes, scales, offsets)
        if min_offset:
            invalid = torch.zeros((), dtype=torch.int32, device=device)
            included = included.contiguous() if included is not None else None
            arrays += (included, minimums, invalid)
            dimensions += (np.int32(activation_dtype == "bfloat16"),)
        _launch(cupy, kernel, device, index, blocks, arrays, dimensions)
        if min_offset and invalid.item():
            raise ValueError(
                f"Min-offset activations must stay finite in {activation_dtype}"
            )
    return codes, scales, offsets, minimums


def _tiled_blocks(rows, outputs):
    row_tiles = (rows + _TILE_ROWS - 1) // _TILE_ROWS
    column_tiles = (outputs + _TILE_COLUMNS - 1) // _TILE_COLUMNS
    return min(_MAX_BLOCKS, row_tiles * column_tiles)


def _mma_blocks(rows, outputs):
    row_tiles = (rows + _MMA_ROWS - 1) // _MMA_ROWS
    column_tiles = (outputs + _MMA_COLUMNS - 1) // _MMA_COLUMNS
    warps = row_tiles * column_tiles
    return min(_MAX_BLOCKS, (warps + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK)


def grouped_projection(
    activations,
    activation_scales,
    weights,
    weight_scales,
    bits,
    *,
    activation_bits=8,
    activation_width=None,
    masks=None,
    zero_points=None,
    minimums=None,
    residual_source=None,
    residual_columns=None,
    residual_weight=None,
    bias=None,
    tiled=False,
    mma=False,
):
    """Return FP64 group sums or finished FP32 outputs with a fused epilogue."""
    if minimums is not None and zero_points is None:
        raise ValueError("Minimum offsets require signed shifts")
    device = activations.device
    rows, groups, activation_bytes = activations.shape
    outputs, _, packed_width = weights.shape
    if type(activation_bits) is not int or activation_bits not in (4, 8):
        raise ValueError("CUDA activation precision must be 4 or 8 bits")
    if activation_width is None and activation_bits == 8:
        activation_width = activation_bytes
    if type(activation_width) is not int or not 1 <= activation_width <= 131072:
        raise ValueError("CUDA activations require a valid logical group width")
    expected_bytes = (activation_width * activation_bits + 7) // 8
    supported_dtypes = (
        (torch.uint8,) if activation_bits == 4 else (torch.uint8, torch.int8)
    )
    if activation_bytes != expected_bytes or activations.dtype not in supported_dtypes:
        raise ValueError(
            "CUDA activation payload does not match its precision and width"
        )
    fused = residual_source is not None or bias is not None
    dtype = torch.float32 if fused else torch.float64
    result = torch.empty((rows, outputs), dtype=dtype, device=device)
    if not rows:
        return result

    index = require_cuda_device(device)
    mode = "symmetric" if zero_points is None else "affine"
    if minimums is not None:
        mode = "min-offset"
    sparse = masks is not None
    if mma and sparse:
        blocks = (activation_width + 3) // 4
        if (
            type(bits) is not int
            or bits not in (4, 8)
            or weights.dtype != torch.uint8
            or weights.shape != (outputs, groups, blocks * (bits // 4))
            or masks.dtype != torch.uint8
            or masks.shape != (outputs, groups, (blocks + 1) // 2)
        ):
            raise ValueError(
                "CUDA sparse MMA requires matching packed weights and masks"
            )
    dense_precision = not sparse and type(bits) is int and bits == activation_bits
    if (
        mma
        and dense_precision
        and (
            weights.dtype != torch.uint8
            or weights.shape != (outputs, groups, activation_bytes)
        )
    ):
        raise ValueError("CUDA dense MMA requires matching packed weight groups")
    dense_mma = dense_precision and rows >= _MMA_ROWS and outputs >= _MMA_COLUMNS
    sparse_mma = sparse and rows >= _MMA_COLUMNS and outputs >= _MMA_ROWS
    minimum_width = (
        _MMA_INT8_MIN_WIDTH if dense_precision and bits == 8 else _MMA_MIN_WIDTH
    )
    use_mma = (
        mma
        and (dense_mma or sparse_mma)
        and activation_width >= minimum_width
        and torch.cuda.get_device_capability(index)[0] == 8
    )
    use_tiles = (
        not use_mma
        and tiled
        and rows >= _TILE_ROWS
        and outputs >= _TILE_COLUMNS
        and activation_width >= _TILE_MIN_WIDTH
    )
    if use_mma and sparse:
        name = (
            "slatequant_mma_sparse_fused_projection"
            if fused
            else "slatequant_mma_sparse_projection"
        )
        blocks = _mma_blocks(outputs, rows)
    elif use_mma:
        name = _DENSE_MMA_KERNEL_NAMES[bits, fused]
        blocks = _mma_blocks(rows, outputs)
    elif use_tiles:
        name = _TILED_KERNEL_NAMES[masks is not None, fused]
        blocks = _tiled_blocks(rows, outputs)
    else:
        name = (
            "slatequant_fused_grouped_projection"
            if fused
            else _KERNEL_NAMES[masks is not None, mode]
        )
        blocks = min(
            _MAX_BLOCKS, (rows * outputs + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK
        )
    cupy, kernel = _cuda_kernel(name)
    arrays = (activations, activation_scales, weights, weight_scales, result)
    if masks is not None:
        masks = masks.contiguous()
    packed_metadata = (masks, zero_points, minimums)
    dimensions = (
        np.int64(rows),
        np.int64(outputs),
        np.int64(groups),
        np.int32(activation_width),
        np.int32(packed_width),
        np.int32(bits),
        np.int32(activation_bits),
    )
    launch_options = {}
    if fused:
        residual_count = 0
        row_stride, lane_stride = 0, 0
        if residual_source is not None:
            residual_source = residual_source.resolve_neg()
            if residual_columns is not None:
                residual_columns = residual_columns.resolve_neg().contiguous()
            residual_weight = residual_weight.resolve_neg().contiguous()
            residual_count = residual_weight.shape[1]
            row_stride, lane_stride = residual_source.stride()
        if use_mma and residual_count:
            launch_options["shared_mem"] = _MMA_RESIDUAL_SHARED_BYTES
        arrays += packed_metadata + (
            residual_source,
            residual_columns,
            residual_weight,
            bias.resolve_neg().contiguous() if bias is not None else None,
        )
        dimensions += (
            np.int64(row_stride),
            np.int64(lane_stride),
            np.int32(residual_count),
        )
    elif use_tiles or use_mma:
        arrays += packed_metadata if masks is not None else (zero_points, minimums)
    else:
        arrays += tuple(tensor for tensor in packed_metadata if tensor is not None)
    _launch(cupy, kernel, device, index, blocks, arrays, dimensions, **launch_options)
    return result
