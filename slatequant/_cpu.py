"""Signed integer matrix products for packed CPU inference."""

import platform
import re
import sys
from functools import cache

import numpy as np
import torch

_NATIVE_QUANTIZE = None
_NATIVE_MIN_OFFSET = None
_NATIVE_FINITE_FLOAT32 = None
_NATIVE_RAW_ROWS = None
_NATIVE_RAW_AFFINE_ROWS = None
_NATIVE_RAW_ROWS4 = None
_NATIVE_RAW_AFFINE_ROWS4 = None
_NATIVE_RAW_BANK = None
_NATIVE_RAW_AFFINE_BANK = None
_NATIVE_RAW_BANK4 = None
_NATIVE_RAW_AFFINE_BANK4 = None
_NATIVE_RAW_SPARSE_ROWS = None
_NATIVE_RAW_SPARSE_AFFINE_ROWS = None
_NATIVE_RAW_SPARSE_ROWS4 = None
_NATIVE_RAW_SPARSE_AFFINE_ROWS4 = None
_NATIVE_RAW_SPARSE_BANK = None
_NATIVE_RAW_SPARSE_AFFINE_BANK = None
_NATIVE_RAW_SPARSE_BANK4 = None
_NATIVE_RAW_SPARSE_AFFINE_BANK4 = None
_NATIVE_RAW_RESIDUAL = False
_NATIVE_RAW_MIN_OFFSET = None
_NATIVE_RAW_MIN_OFFSET_BANK = None
_NATIVE_A4_BYTES = False
_NATIVE_MAX_ZEROED_COLUMNS = 0
_NATIVE_MAX_ZEROED_GROUP_WIDTH = 0
try:
    from . import _native_cpu
except ImportError:
    _NATIVE_ROWS = {}
    _NATIVE_SPARSE_ROWS = {}
    _NATIVE_ROW_LIMIT = 1
else:
    _NATIVE_ROWS = {4: _native_cpu.project_w4_row}
    if hasattr(_native_cpu, "project_w8_row"):
        _NATIVE_ROWS[8] = _native_cpu.project_w8_row
    _NATIVE_SPARSE_ROWS = {}
    if hasattr(_native_cpu, "project_sparse_w4_row"):
        _NATIVE_SPARSE_ROWS[4] = _native_cpu.project_sparse_w4_row
    if hasattr(_native_cpu, "project_sparse_w8_row"):
        _NATIVE_SPARSE_ROWS[8] = _native_cpu.project_sparse_w8_row
    _NATIVE_ROW_LIMIT = (
        min(128, getattr(_native_cpu, "MAX_ROWS", 1))
        if getattr(_native_cpu, "ARM_DOTPROD", False)
        else 1
    )
    if getattr(_native_cpu, "ARM_DOTPROD", False):
        _NATIVE_QUANTIZE = getattr(_native_cpu, "quantize_activations", None)
        _NATIVE_MIN_OFFSET = getattr(_native_cpu, "quantize_min_offset", None)
        _NATIVE_FINITE_FLOAT32 = getattr(_native_cpu, "finite_float32", None)
        _NATIVE_RAW_ROWS = getattr(_native_cpu, "project_raw_symmetric_row", None)
        _NATIVE_RAW_AFFINE_ROWS = getattr(
            _native_cpu, "project_raw_affine_row", None
        )
        _NATIVE_RAW_ROWS4 = getattr(_native_cpu, "project_raw_symmetric_row4", None)
        _NATIVE_RAW_AFFINE_ROWS4 = getattr(
            _native_cpu, "project_raw_affine_row4", None
        )
        _NATIVE_RAW_BANK = getattr(
            _native_cpu, "project_raw_symmetric_bank", None
        )
        _NATIVE_RAW_AFFINE_BANK = getattr(
            _native_cpu, "project_raw_affine_bank", None
        )
        _NATIVE_RAW_BANK4 = getattr(
            _native_cpu, "project_raw_symmetric_bank4", None
        )
        _NATIVE_RAW_AFFINE_BANK4 = getattr(
            _native_cpu, "project_raw_affine_bank4", None
        )
        _NATIVE_RAW_SPARSE_ROWS = getattr(
            _native_cpu, "project_raw_sparse_symmetric_row", None
        )
        _NATIVE_RAW_SPARSE_AFFINE_ROWS = getattr(
            _native_cpu, "project_raw_sparse_affine_row", None
        )
        _NATIVE_RAW_SPARSE_ROWS4 = getattr(
            _native_cpu, "project_raw_sparse_symmetric_row4", None
        )
        _NATIVE_RAW_SPARSE_AFFINE_ROWS4 = getattr(
            _native_cpu, "project_raw_sparse_affine_row4", None
        )
        _NATIVE_RAW_SPARSE_BANK = getattr(
            _native_cpu, "project_raw_sparse_symmetric_bank", None
        )
        _NATIVE_RAW_SPARSE_AFFINE_BANK = getattr(
            _native_cpu, "project_raw_sparse_affine_bank", None
        )
        _NATIVE_RAW_SPARSE_BANK4 = getattr(
            _native_cpu, "project_raw_sparse_symmetric_bank4", None
        )
        _NATIVE_RAW_SPARSE_AFFINE_BANK4 = getattr(
            _native_cpu, "project_raw_sparse_affine_bank4", None
        )
        _NATIVE_RAW_RESIDUAL = bool(getattr(_native_cpu, "RAW_RESIDUAL", False))
        _NATIVE_RAW_MIN_OFFSET = getattr(
            _native_cpu, "project_raw_min_offset_row", None
        )
        _NATIVE_RAW_MIN_OFFSET_BANK = getattr(
            _native_cpu, "project_raw_min_offset_bank", None
        )
        _NATIVE_A4_BYTES = bool(getattr(_native_cpu, "A4_BYTE_ACTIVATIONS", False))
        _NATIVE_MAX_ZEROED_COLUMNS = getattr(_native_cpu, "MAX_ZEROED_COLUMNS", 0)
        _NATIVE_MAX_ZEROED_GROUP_WIDTH = getattr(
            _native_cpu, "MAX_ZEROED_GROUP_WIDTH", 0
        )

_INT8_MM = getattr(torch, "_int_mm", None)
_MAX_INT8_DOT_WIDTH = ((1 << 31) - 1) // (128 * 128)
_MIN_INT8_ROWS = 4
_MIN_INT8_OUTPUTS = 32
_MIN_INT8_WIDTH = 32
_DLPACK_EXPORT_ERRORS = (BufferError, RuntimeError, TypeError)


def _macos_arm_torch_version():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    version = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return tuple(map(int, version.groups())) if version is not None else None


_MACOS_ARM_TORCH = _macos_arm_torch_version()
_FAST_SINGLE_ROW_INT8 = _MACOS_ARM_TORCH is not None and _MACOS_ARM_TORCH >= (2, 13)
# On this build, native INT8 only pays off for large, multithreaded tiles.
_WIDEN_INT8_CPU_DOTS = _MACOS_ARM_TORCH == (2, 8)
_NATIVE_INT8_MIN_THREADS = 8
_NATIVE_INT8_FULL_ROWS = 8
_NATIVE_INT8_FULL_OUTPUTS = 4096
_NATIVE_INT8_LARGE_ROWS = 16
_NATIVE_INT8_LARGE_OUTPUTS = 2048
_NATIVE_INT8_WIDE_ROWS = 32
_NATIVE_INT8_WIDE_OUTPUTS = 512


def _dot_tile(activations, outputs):
    rows, width = activations.shape
    return (
        (rows >= _MIN_INT8_ROWS or (rows == 1 and _FAST_SINGLE_ROW_INT8))
        and outputs >= _MIN_INT8_OUTPUTS
        and _MIN_INT8_WIDTH <= width <= _MAX_INT8_DOT_WIDTH
        and activations.device.type == "cpu"
        and activations.dtype == torch.int8
    )


def _native_int8_tile(activations, outputs):
    """Keep native INT8 for output tiles large enough to beat widened products."""
    if not _WIDEN_INT8_CPU_DOTS:
        return True
    if torch.get_num_threads() < _NATIVE_INT8_MIN_THREADS:
        return False
    rows = activations.shape[0]
    return (
        (rows >= _NATIVE_INT8_FULL_ROWS and outputs >= _NATIVE_INT8_FULL_OUTPUTS)
        or (rows >= _NATIVE_INT8_LARGE_ROWS and outputs >= _NATIVE_INT8_LARGE_OUTPUTS)
        or (rows >= _NATIVE_INT8_WIDE_ROWS and outputs >= _NATIVE_INT8_WIDE_OUTPUTS)
    )


def use_int8_mm(activations, outputs):
    """Select native CPU INT8 dot products for sufficiently large tiles."""
    return (
        _INT8_MM is not None
        and _dot_tile(activations, outputs)
        and _native_int8_tile(activations, outputs)
    )


def use_sparse_mm(activations, outputs):
    """Select sparse weight tiles on native and measured widened backends."""
    return (_INT8_MM is not None or _WIDEN_INT8_CPU_DOTS) and _dot_tile(
        activations, outputs
    )


def sparse_tile_weights(weights, activations):
    """Widen a weight tile unless its activations keep using native INT8."""
    if _WIDEN_INT8_CPU_DOTS and not use_int8_mm(activations, weights.shape[0]):
        return weights.to(torch.int32)
    return weights


_WIDE_WEIGHT_CACHE = {}
_WIDE_WEIGHT_CACHE_LIMIT = 8
_WIDE_WEIGHT_CACHE_ELEMENTS = 1 << 18
_FLOAT_INT8_DOT_WIDTH = 1024
# Every int8 product and its partial sum at this width stay exact in float32.


def integer_mm(activations, weights):
    """Return INT32 dot products of signed activation and weight rows."""
    if weights.dtype == torch.int8 and use_int8_mm(activations, weights.shape[0]):
        try:
            return _INT8_MM(activations.contiguous(), weights.contiguous().T)
        except NotImplementedError:
            pass
    use_float = (
        activations.dtype == torch.int8
        and weights.dtype == torch.int8
        and weights.shape[-1] <= _FLOAT_INT8_DOT_WIDTH
    )
    if (
        weights.dtype == torch.int8
        and 4096 <= weights.numel() <= _WIDE_WEIGHT_CACHE_ELEMENTS
    ):
        try:
            version = weights._version
        except RuntimeError:
            version = None
        if version is not None:
            key = (
                weights.data_ptr(),
                weights.shape,
                weights.stride(),
                weights.device,
                version,
            )
            cached = _WIDE_WEIGHT_CACHE.get(key)
            if cached is None:
                wide = weights.to(torch.int32)
                float_wide = weights.to(torch.float32) if use_float else None
                if len(_WIDE_WEIGHT_CACHE) >= _WIDE_WEIGHT_CACHE_LIMIT:
                    _WIDE_WEIGHT_CACHE.pop(
                        next(iter(_WIDE_WEIGHT_CACHE)), None
                    )
                _WIDE_WEIGHT_CACHE[key] = (weights, wide, float_wide)
            else:
                wide = cached[1]
                float_wide = cached[2]
            if use_float:
                return (
                    activations.to(torch.float32) @ float_wide.T
                ).to(torch.int32)
            return activations.to(torch.int32) @ wide.T
    if use_float:
        return (
            activations.to(torch.float32) @ weights.to(torch.float32).T
        ).to(torch.int32)
    return activations.to(torch.int32) @ weights.to(torch.int32).T


@cache
def _numpy_buffers_available():
    try:
        torch.empty(0, dtype=torch.uint8, device="cpu").numpy()
    except RuntimeError:
        return False
    return True


def _row_operator(layer):
    operators = (
        _NATIVE_ROWS if layer._buffers["masks"] is None else _NATIVE_SPARSE_ROWS
    )
    return operators.get(layer.shape.bits)


def native_row_limit(projections):
    """Return the row tile accepted by the installed native row kernels."""
    if not (
        projections
        and bool(_NATIVE_ROWS or _NATIVE_SPARSE_ROWS)
        and all(_row_operator(layer) is not None for layer in projections)
        and _numpy_buffers_available()
    ):
        return 0
    return _NATIVE_ROW_LIMIT


def _read_buffer(tensor):
    if tensor is None:
        return None
    if tensor.requires_grad:
        tensor = tensor.detach()
    return np.from_dlpack(tensor.resolve_neg().contiguous())


def _read_array(value):
    return value if isinstance(value, np.ndarray) else _read_buffer(value)


def _layer_read_buffer(layer, name):
    """Export a packed weight buffer once while its tensor view is unchanged."""
    tensor = layer._buffers[name]
    if tensor is None:
        return None
    cache = layer.__dict__.setdefault("_native_buffer_cache", {})
    cached = cache.get(name)
    if cached is not None and cached[0] is tensor and cached[1] == tensor.data_ptr():
        return cached[2]
    array = _read_buffer(tensor)
    cache[name] = (tensor, tensor.data_ptr(), array)
    return array


def _layer_native_payload(layer):
    """Resolve one native row kernel and its exported weights together."""
    buffers = layer._buffers
    codes = buffers["codes"]
    masks = buffers["masks"]
    scales = buffers["scales"]
    cached = layer.__dict__.get("_native_payload_cache")
    if cached is not None:
        (
            cached_codes,
            cached_masks,
            cached_scales,
            codes_ptr,
            masks_ptr,
            scales_ptr,
            operators,
            operator,
            payload,
        ) = cached
        current_operators = _NATIVE_ROWS if masks is None else _NATIVE_SPARSE_ROWS
        if (
            codes is cached_codes
            and masks is cached_masks
            and scales is cached_scales
            and codes_ptr == codes.data_ptr()
            and (masks is None or masks_ptr == masks.data_ptr())
            and scales_ptr == scales.data_ptr()
            and operators is current_operators
            and operators.get(layer.shape.bits) is operator
        ):
            return payload
    try:
        codes_array = _layer_read_buffer(layer, "codes")
        masks_array = (
            _layer_read_buffer(layer, "masks") if masks is not None else None
        )
        scales_array = _layer_read_buffer(layer, "scales")
    except _DLPACK_EXPORT_ERRORS:
        return None
    operators = _NATIVE_ROWS if masks is None else _NATIVE_SPARSE_ROWS
    operator = operators.get(layer.shape.bits)
    prefix = (codes_array,) if masks is None else (codes_array, masks_array)
    payload = (operator, prefix, scales_array)
    layer.__dict__["_native_payload_cache"] = (
        codes,
        masks,
        scales,
        codes.data_ptr(),
        None if masks is None else masks.data_ptr(),
        scales.data_ptr(),
        operators,
        operator,
        payload,
    )
    return payload


def native_float32_isfinite(tensor):
    """Check contiguous CPU float32 values without allocating a mask."""
    if _NATIVE_FINITE_FLOAT32 is None or type(tensor) is not torch.Tensor:
        return None
    count = tensor.numel()
    if (
        count < 128
        or tensor.device.type != "cpu"
        or tensor.dtype != torch.float32
        or not tensor.is_contiguous()
        or tensor.is_neg()
        or tensor.requires_grad
    ):
        return None
    try:
        # DLPack preserves the resizable flag on the original storage.
        values = np.from_dlpack(tensor.view(-1))
    except _DLPACK_EXPORT_ERRORS:
        return None
    return _NATIVE_FINITE_FLOAT32(values, count)


def native_residual_mask(rows, geometry, columns):
    """Build an inclusion mask for CPU preparation without an activation copy."""
    if not (
        _NATIVE_QUANTIZE is not None
        and geometry.activation_mode != "min-offset"
        and 0 < columns.numel() <= _NATIVE_MAX_ZEROED_COLUMNS
        and geometry.stored_width <= _NATIVE_MAX_ZEROED_GROUP_WIDTH
        and type(rows) is torch.Tensor
        and rows.device.type == "cpu"
        and rows.is_contiguous()
        and not rows.is_neg()
    ):
        return None
    return torch.ones(geometry.inputs, dtype=torch.bool, device="cpu").index_fill_(
        0, columns, False
    )


def native_activation_groups(
    rows, geometry, included=None, *, packed=True, arrays=False
):
    """Quantize CPU groups into packed snapshots or signed execution lanes.

    With ``arrays=True`` the output buffers are NumPy arrays and can be passed
    directly to :func:`native_rows` without another tensor export.
    """
    mode = geometry.activation_mode
    min_offset = mode == "min-offset"
    kernel = _NATIVE_MIN_OFFSET if min_offset else _NATIVE_QUANTIZE
    if (
        kernel is None
        or rows.device.type != "cpu"
        or rows.dtype != torch.float32
        or not rows.shape[0]
        or (min_offset and included is None)
        or (not min_offset and included is not None and not _NATIVE_MAX_ZEROED_COLUMNS)
        or not _numpy_buffers_available()
    ):
        return None
    bits = geometry.activation_bits
    storage_bits = bits if packed else 8
    if storage_bits != bits and not _NATIVE_A4_BYTES:
        return None
    try:
        source = _read_buffer(rows)
    except _DLPACK_EXPORT_ERRORS:
        return None
    width = geometry.stored_width
    groups = geometry.groups
    row_count = rows.shape[0]
    code_width = (width * storage_bits + 7) // 8
    if arrays:
        codes = np.empty(
            (row_count, groups, code_width),
            dtype=np.uint8 if storage_bits == 4 else np.int8,
        )
        scales = np.empty((row_count, groups), dtype=np.float32)
        zero_points = (
            np.empty((row_count, groups), dtype=np.int32)
            if mode != "symmetric"
            else None
        )
        minimums = (
            np.empty((row_count, groups), dtype=np.float32) if min_offset else None
        )
        code_values, scale_values = codes, scales
        zero_values, minimum_values = zero_points, minimums
    else:
        codes = rows.new_empty(
            (row_count, groups, code_width),
            dtype=torch.uint8 if storage_bits == 4 else torch.int8,
        )
        scales = rows.new_empty((row_count, groups), dtype=torch.float32)
        zero_points = (
            rows.new_empty((row_count, groups), dtype=torch.int32)
            if mode != "symmetric"
            else None
        )
        minimums = torch.empty_like(scales) if min_offset else None
        code_values, scale_values = codes.numpy(), scales.numpy()
        zero_values = zero_points.numpy() if zero_points is not None else None
        minimum_values = minimums.numpy() if minimums is not None else None
    dimensions = (row_count, geometry.inputs, groups, width, bits)
    storage = () if storage_bits == bits else (storage_bits,)
    if min_offset:
        if not kernel(
            source,
            included.contiguous().numpy(),
            code_values,
            scale_values,
            zero_values,
            minimum_values,
            *dimensions,
            geometry.activation_dtype == "bfloat16",
            *storage,
        ):
            return None
    else:
        if included is not None:
            storage = (storage_bits, included.contiguous().numpy())
        kernel(
            source,
            code_values,
            scale_values,
            zero_values,
            *dimensions,
            mode == "affine",
            *storage,
        )
    return codes, scales, zero_points, minimums


def native_rows(projections, groups, activation_bits, *, float_output=False):
    """Return native group sums when every input buffer can be exported."""
    try:
        activations, activation_scales, zero_points, minimums = map(
            _read_array, groups
        )
    except _DLPACK_EXPORT_ERRORS:
        return None
    row_count = activations.shape[0]
    if float_output:
        trailing = (row_count, 1)
    elif row_count == 1:
        trailing = ()
    else:
        trailing = (row_count,)
    outputs = []
    for layer in projections:
        shape = layer.shape
        payload = _layer_native_payload(layer)
        if payload is None:
            return None
        operator, prefix, weight_scales = payload
        result = np.empty(
            (row_count, shape.outputs),
            dtype=np.float32 if float_output else np.float64,
        )
        operator(
            activations,
            *prefix,
            activation_scales,
            weight_scales,
            zero_points,
            minimums,
            result,
            shape.inputs,
            shape.outputs,
            shape.groups,
            shape.stored_width,
            activation_bits,
            *trailing,
        )
        outputs.append(torch.from_numpy(result))
    return outputs


def _included_buffer(layer, included):
    cached = layer.__dict__.get("_included_cache")
    if cached is not None and cached[3] is included and cached[4] is not None:
        return cached[4]
    return _read_buffer(included)


def native_raw_rows(layer, rows, *, float_output=False, included=None):
    """Quantize and project raw activation rows in one native call."""
    shape = layer.shape
    sparse = layer._buffers["masks"] is not None
    if shape.activation_mode == "min-offset":
        kernel = _NATIVE_RAW_MIN_OFFSET
        if kernel is None or included is None:
            return None
        try:
            source = _read_buffer(rows)
            weights = _layer_read_buffer(layer, "codes")
            weight_scales = _layer_read_buffer(layer, "scales")
            masks = _layer_read_buffer(layer, "masks") if sparse else None
            inclusion = _included_buffer(layer, included)
        except _DLPACK_EXPORT_ERRORS:
            return None
        result = np.empty(
            (rows.shape[0], shape.outputs),
            dtype=np.float32 if float_output else np.float64,
        )
        success = kernel(
            source,
            weights,
            masks,
            weight_scales,
            inclusion,
            result,
            shape.inputs,
            shape.outputs,
            shape.groups,
            shape.stored_width,
            shape.bits,
            1 if shape.activation_dtype == "bfloat16" else 0,
            rows.shape[0],
            1 if float_output else 0,
        )
        return torch.from_numpy(result) if success else None
    affine = shape.activation_mode == "affine"
    if sparse:
        if shape.activation_bits == 4:
            kernel = (
                _NATIVE_RAW_SPARSE_AFFINE_ROWS4
                if affine
                else _NATIVE_RAW_SPARSE_ROWS4
            )
        else:
            kernel = (
                _NATIVE_RAW_SPARSE_AFFINE_ROWS
                if affine
                else _NATIVE_RAW_SPARSE_ROWS
            )
    elif shape.activation_bits == 4:
        kernel = _NATIVE_RAW_AFFINE_ROWS4 if affine else _NATIVE_RAW_ROWS4
    else:
        kernel = _NATIVE_RAW_AFFINE_ROWS if affine else _NATIVE_RAW_ROWS
    if kernel is None:
        return None
    try:
        source = _read_buffer(rows)
        weights = _layer_read_buffer(layer, "codes")
        weight_scales = _layer_read_buffer(layer, "scales")
        masks = _layer_read_buffer(layer, "masks") if sparse else None
        inclusion = (
            _included_buffer(layer, included) if included is not None else None
        )
    except _DLPACK_EXPORT_ERRORS:
        return None
    result = np.empty(
        (rows.shape[0], shape.outputs),
        dtype=np.float32 if float_output else np.float64,
    )
    tail = (
        shape.inputs,
        shape.outputs,
        shape.groups,
        shape.stored_width,
        shape.bits,
        rows.shape[0],
        1 if float_output else 0,
    )
    if inclusion is not None:
        tail += (inclusion,)
    if sparse:
        kernel(source, weights, masks, weight_scales, result, *tail)
    else:
        kernel(source, weights, weight_scales, result, *tail)
    return torch.from_numpy(result)


def native_raw_rows_bank(layers, rows, *, float_output=False, included=None):
    """Quantize once and project raw rows through dense, mixed or 2:4 weights."""
    if len(layers) < 2:
        return None
    shape = layers[0].shape
    mode = shape.activation_mode
    layer_masks = [layer._buffers["masks"] is not None for layer in layers]
    if layer_masks[0] != (shape.sparsity == "2:4"):
        return None
    any_sparse = any(layer_masks)
    for layer, sparse_layer in zip(layers[1:], layer_masks[1:], strict=True):
        other = layer.shape
        if (
            sparse_layer != (other.sparsity == "2:4")
            or other.activation_mode != shape.activation_mode
            or other.activation_bits != shape.activation_bits
            or other.activation_dtype != shape.activation_dtype
            or other.inputs != shape.inputs
            or other.groups != shape.groups
            or other.stored_width != shape.stored_width
            or other.bits != shape.bits
        ):
            return None
    affine = mode == "affine"
    if mode == "min-offset":
        kernel = _NATIVE_RAW_MIN_OFFSET_BANK
    elif any_sparse:
        if shape.activation_bits == 4:
            kernel = (
                _NATIVE_RAW_SPARSE_AFFINE_BANK4
                if affine
                else _NATIVE_RAW_SPARSE_BANK4
            )
        else:
            kernel = (
                _NATIVE_RAW_SPARSE_AFFINE_BANK
                if affine
                else _NATIVE_RAW_SPARSE_BANK
            )
    elif shape.activation_bits == 4:
        kernel = _NATIVE_RAW_AFFINE_BANK4 if affine else _NATIVE_RAW_BANK4
    else:
        kernel = _NATIVE_RAW_AFFINE_BANK if affine else _NATIVE_RAW_BANK
    if kernel is None or (mode == "min-offset" and included is None):
        return None
    try:
        source = _read_buffer(rows)
        weights = [_layer_read_buffer(layer, "codes") for layer in layers]
        scales = [_layer_read_buffer(layer, "scales") for layer in layers]
        masks = (
            [
                _layer_read_buffer(layer, "masks") if sparse_layer else None
                for layer, sparse_layer in zip(layers, layer_masks, strict=True)
            ]
            if any_sparse or mode == "min-offset"
            else None
        )
        inclusion = (
            _included_buffer(layers[0], included)
            if included is not None
            else None
        )
    except _DLPACK_EXPORT_ERRORS:
        return None
    outputs = [layer.shape.outputs for layer in layers]
    results = [
        np.empty(
            (rows.shape[0], output),
            dtype=np.float32 if float_output else np.float64,
        )
        for output in outputs
    ]
    if mode == "min-offset":
        success = kernel(
            source,
            weights,
            masks,
            scales,
            results,
            outputs,
            inclusion,
            shape.inputs,
            shape.groups,
            shape.stored_width,
            rows.shape[0],
            shape.bits,
            1 if shape.activation_dtype == "bfloat16" else 0,
            1 if float_output else 0,
        )
        return [torch.from_numpy(result) for result in results] if success else None
    tail = (
        outputs,
        shape.inputs,
        shape.groups,
        shape.stored_width,
        rows.shape[0],
        shape.bits,
        1 if float_output else 0,
    )
    if inclusion is not None:
        tail += (inclusion,)
    if any_sparse:
        kernel(source, weights, masks, scales, results, *tail)
    else:
        kernel(source, weights, scales, results, *tail)
    return [torch.from_numpy(result) for result in results]
