"""Group quantization and packed CPU and CUDA projections."""

import weakref
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from numbers import Integral, Real

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import _cpu
from ._activations import MIN_OFFSET_DTYPES, min_offset_codes
from ._cpu import (
    integer_mm,
    native_activation_groups,
    native_float32_isfinite,
    native_residual_mask,
    native_row_limit,
    native_rows,
    use_int8_mm,
    use_sparse_mm,
)
from ._cpu import sparse_tile_weights as _widen_integer_tile_weights
from ._cuda import MAX_FUSED_RESIDUALS
from ._cuda import grouped_projection as _cuda_grouped_projection
from ._cuda import quantize_activations as _cuda_quantize_activations
from ._packing import (
    _CPU_PACKED_MASK_LANES_NUMPY,
    _VALID_DENSE_BYTE_NUMPY,
    _VALID_MASK_BYTE_NUMPY,
    _VALID_MASK_NIBBLE_NUMPY,
    activation_gram,
    pack_codes,
    prune_two_of_four,
    signed_codes,
    sparse_positions,
)
from .prepared import PreparedActivations, _ActivationLayout

_CPU = torch.device("cpu")
_CPU_ACTIVATION_TILE_ELEMENTS = 1 << 18
_CPU_SINGLE_ROW_WEIGHT_ELEMENTS = 1 << 18
_CPU_WEIGHT_TILE_ELEMENTS = 1 << 18
_CPU_DENSE_WEIGHT_TILE_ELEMENTS = 1 << 20
_CPU_DENSE_DOT_TILE_ELEMENTS = 1 << 16
_CPU_JOINT_WEIGHT_ELEMENTS = _CPU_DENSE_WEIGHT_TILE_ELEMENTS
_CPU_JOINT_DOT_ELEMENTS = 1 << 18
_SPARSE_TILE_ELEMENTS = 1 << 18
_SPARSE_INT8_OUTPUT_TILE = 512
_SPARSE_INT8_ROW_TILE = 128
_PACKED_VALIDATION_TILE_ELEMENTS = 1 << 18
_DECODED_ACTIVATION_CACHE = {}
_DECODED_ACTIVATION_CACHE_LIMIT = 8
_DECODED_ACTIVATION_CACHE_ELEMENTS = 1 << 18
_SINGLE_ROW_ACTIVATION_CACHE = {}
_SINGLE_ROW_ACTIVATION_CACHE_LIMIT = 8
_PACKED_STATE_METADATA = "slatequant_packed_projection"
_ORIGINAL_BMM = torch.bmm
# Exact float32 BMM is used only when torch.bmm has not been overridden.
_PACKED_STATE_BUFFERS = (
    "codes",
    "scales",
    "residual_columns",
    "residual_weight",
    "bias",
    "masks",
)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


@dataclass(frozen=True)
class ProjectionShape:
    inputs: int
    outputs: int
    bits: int
    group_size: int
    sparsity: str = "dense"
    activation_mode: str = "symmetric"
    activation_dtype: str | None = None
    activation_bits: int | None = None

    def __post_init__(self):
        for field in ("inputs", "outputs", "bits", "group_size"):
            object.__setattr__(self, field, _integer(getattr(self, field), field))
        if min(self.inputs, self.outputs) < 1:
            raise ValueError("Projection widths must be positive")
        if self.bits not in (4, 8):
            raise ValueError("Weight precision must be 4 or 8 bits")
        # 131072 * 128 * 127 fits into a signed 32-bit dot accumulator.
        if not 1 <= self.group_size <= 131072:
            raise ValueError("Group size must be between 1 and 131072")
        if self.sparsity not in ("dense", "2:4"):
            raise ValueError("Sparsity must be 'dense' or '2:4'")
        if self.sparsity == "2:4" and self.group_size % 4:
            raise ValueError("2:4 group size must be a multiple of four")
        if self.activation_mode not in ("symmetric", "affine", "min-offset"):
            raise ValueError(
                "Activation mode must be 'symmetric', 'affine', or 'min-offset'"
            )
        activation_bits = (
            self._default_activation_bits
            if self.activation_bits is None
            else _integer(self.activation_bits, "Activation precision")
        )
        if activation_bits not in (4, 8):
            raise ValueError("Activation precision must be 4 or 8 bits")
        if self.activation_mode == "min-offset":
            if activation_bits != self.bits:
                raise ValueError(
                    "Min-offset activation precision must equal weight precision"
                )
            if self.activation_dtype is None:
                object.__setattr__(self, "activation_dtype", "float16")
            if (
                not isinstance(self.activation_dtype, str)
                or self.activation_dtype not in MIN_OFFSET_DTYPES
            ):
                raise ValueError(
                    "Min-offset activation dtype must be 'float16' or 'bfloat16'"
                )
        elif self.activation_dtype is not None:
            raise ValueError("Activation dtype requires min-offset activations")
        object.__setattr__(self, "activation_bits", activation_bits)

    @property
    def _default_activation_bits(self):
        return self.bits if self.activation_mode == "min-offset" else 8

    @cached_property
    def groups(self):
        return (self.inputs + self.group_size - 1) // self.group_size

    @cached_property
    def packed_width(self):
        return (
            (self.codes_per_group + 1) // 2 if self.bits == 4 else self.codes_per_group
        )

    @cached_property
    def blocks(self):
        return (self.stored_width + 3) // 4

    @cached_property
    def codes_per_group(self):
        return self.blocks * 2 if self.sparsity == "2:4" else self.stored_width

    @cached_property
    def stored_width(self):
        return min(self.inputs, self.group_size)

    @cached_property
    def code_shape(self):
        return self.outputs, self.groups, self.packed_width

    @cached_property
    def mask_shape(self):
        return self.outputs, self.groups, (self.blocks + 1) // 2

    def span(self, group):
        start = group * self.group_size
        return slice(start, min(start + self.group_size, self.inputs))


def _dense_tensor(tensor, name, device):
    if type(tensor) is torch.Tensor:
        if (
            tensor.device != device
            or tensor.layout != torch.strided
            or tensor.is_nested
        ):
            label = "CPU" if device.type == "cpu" else str(device)
            raise ValueError(f"{name} must be a materialized dense {label} tensor")
        return tensor
    if (
        not torch.is_tensor(tensor)
        or torch.nn.parameter.is_lazy(tensor)
        or tensor.device != device
        or tensor.layout != torch.strided
        or tensor.is_nested
    ):
        label = "CPU" if device.type == "cpu" else str(device)
        raise ValueError(f"{name} must be a materialized dense {label} tensor")
    return tensor


def _float_tensor(tensor, name, *, device=_CPU):
    tensor = _dense_tensor(tensor, name, device)
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be a real floating-point tensor")
    if type(tensor) is torch.Tensor and tensor.dtype == torch.float32:
        return tensor.detach() if tensor.requires_grad else tensor
    return tensor.detach().to(torch.float32)


def _require_finite_float(tensor, name):
    finite = native_float32_isfinite(tensor)
    if finite is None:
        if (
            type(tensor) is torch.Tensor
            and tensor.device.type == "cpu"
            and tensor.dtype == torch.float32
            and tensor.is_contiguous()
        ):
            try:
                finite = bool(np.isfinite(_cpu._read_buffer(tensor)).all())
            except _cpu._DLPACK_EXPORT_ERRORS:
                finite = None
        if finite is None:
            finite = torch.isfinite(tensor).all()
    if not finite:
        raise ValueError(f"{name} must be finite in float32")


def _tensor_all_finite(tensor):
    if (
        type(tensor) is torch.Tensor
        and tensor.device.type == "cpu"
        and tensor.dtype == torch.float32
        and tensor.is_contiguous()
        and _cpu._numpy_buffers_available()
    ):
        try:
            array = _cpu._read_buffer(tensor)
        except _cpu._DLPACK_EXPORT_ERRORS:
            pass
        else:
            return bool(np.isfinite(array).all())
    return torch.isfinite(tensor).all()


def _tensor_positive_finite(tensor):
    if (
        type(tensor) is torch.Tensor
        and tensor.device.type == "cpu"
        and tensor.dtype == torch.float32
        and tensor.is_contiguous()
        and _cpu._numpy_buffers_available()
    ):
        try:
            array = _cpu._read_buffer(tensor)
        except _cpu._DLPACK_EXPORT_ERRORS:
            pass
        else:
            return bool(np.isfinite(array).all() and (array > 0).all())
    return torch.isfinite(tensor).all() and (tensor > 0).all()


def _finite_float(tensor, name, *, device=_CPU):
    tensor = _float_tensor(tensor, name, device=device)
    _require_finite_float(tensor, name)
    return tensor


def _row_quantize(values, limit, clip=1.0, *, check_finite=False):
    if (
        values.device.type == "cpu"
        and values.dtype == torch.float32
        and values.is_contiguous()
        and not values.requires_grad
        and values.shape[-1]
        and _cpu._numpy_buffers_available()
    ):
        try:
            array = _cpu._read_buffer(values)
        except _cpu._DLPACK_EXPORT_ERRORS:
            array = None
        if array is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                peak = np.max(np.abs(array), axis=-1, keepdims=True)
                if check_finite and not np.isfinite(peak).all():
                    raise ValueError("Activations must be finite in float32")
                threshold = (
                    peak if clip == 1.0 else peak * np.float32(clip)
                )
                # Keep zero rows canonical and avoid a zero scale for subnormal inputs.
                minimum = np.float32(torch.finfo(torch.float32).tiny)
                scales = np.where(
                    peak == 0,
                    np.float32(1.0),
                    np.maximum(threshold / np.float32(limit), minimum),
                ).astype(np.float32, copy=False)
                codes = (
                    np.rint(array / scales)
                    .clip(-limit, limit)
                    .astype(np.int8)
                )
            return torch.from_numpy(codes), torch.from_numpy(scales)
    if check_finite and not torch.isfinite(values).all():
        raise ValueError("Activations must be finite in float32")
    peak = values.abs().amax(dim=-1, keepdim=True)
    threshold = peak if clip == 1.0 else peak * clip
    # Keep zero rows canonical and avoid a zero scale for subnormal inputs.
    minimum = torch.finfo(torch.float32).tiny
    scales = torch.where(peak == 0, 1.0, (threshold / limit).clamp_min_(minimum))
    codes = (values / scales).round_().clamp_(-limit, limit).to(torch.int8)
    return codes, scales


def _quantize_activations(values, mode, bits=8):
    shift = 1 << (bits - 1)
    if mode == "symmetric":
        codes, scales = _row_quantize(values, shift - 1)
        return codes, scales, None

    limit = 2 * shift - 1
    lower = values.amin(dim=-1, keepdim=True).clamp_max_(0).double()
    upper = values.amax(dim=-1, keepdim=True).clamp_min_(0).double()
    # Widen before subtracting opposite-sign endpoints of the float32 range.
    upper.sub_(lower)
    width = upper
    zero = width == 0
    width.div_(limit).clamp_min_(torch.finfo(torch.float32).tiny)
    scales = width.float()
    scales.masked_fill_(zero, 1.0)
    step = scales.double()
    lower.div_(step).neg_().round_().clamp_(0, limit)
    lower.masked_fill_(zero, float(shift))
    offset = lower - shift
    codes = values.to(torch.float64, copy=True)
    codes.div_(step).round_()
    codes.add_(offset).clamp_(-shift, limit - shift)
    return codes.to(torch.int8), scales, offset.to(torch.int32)


def _activation_parameters(values, geometry, included):
    if geometry.activation_mode == "symmetric" and included is None:
        shift = 1 << (geometry.activation_bits - 1)
        codes, scales = _row_quantize(
            values, shift - 1, check_finite=True
        )
        return codes, scales, None, None
    _require_finite_float(values, "Activations")
    if geometry.activation_mode == "min-offset":
        return min_offset_codes(
            values, included, geometry.activation_bits, geometry.activation_dtype
        )
    if included is not None:
        values = values.masked_fill(~included, 0.0)
    codes, scales, zeros = _quantize_activations(
        values, geometry.activation_mode, geometry.activation_bits
    )
    return codes, scales, zeros, None


def _rescale_products(
    dot,
    activation_scales,
    weight_scales,
    zero_points,
    weight_sums,
    minimums=None,
    *,
    zero_shift=None,
):
    if zero_points is not None:
        dot = dot.to(torch.int64, copy=True)
        dot.sub_(zero_points.to(torch.int64) * weight_sums)
    elif zero_shift is not None and weight_sums is not None:
        dot = dot.to(torch.int64, copy=True)
        dot.add_(weight_sums, alpha=zero_shift)
    # Rescale in float64, including when two operand scales are very different.
    scaled = dot.double()
    scaled.mul_(activation_scales)
    scaled.mul_(weight_scales)
    if minimums is not None:
        offsets = minimums.double() * weight_sums
        offsets.mul_(weight_scales)
        scaled.add_(offsets)
    return scaled


def _grouped_min_offset_codes(rows, geometry):
    width = geometry.stored_width
    bits = geometry.activation_bits
    shift = 1 << (bits - 1)
    _require_finite_float(rows, "Activations")
    rows_count = rows.shape[0]
    tail = geometry.inputs - (geometry.groups - 1) * width
    if tail < width:
        rows = torch.cat(
            (rows, rows[:, -1:].expand(rows_count, width - tail)),
            dim=1,
        )
    grouped = rows.reshape(rows_count, geometry.groups, width)
    codes, scales, _, minimums = min_offset_codes(
        grouped,
        None,
        bits,
        geometry.activation_dtype,
        return_zeros=False,
    )
    if tail < width:
        codes[:, -1, tail:] = -shift
    return (
        codes.contiguous(),
        scales.squeeze(-1).contiguous(),
        codes.new_full(
            (rows_count, geometry.groups),
            -shift,
            dtype=torch.int32,
        ),
        minimums.squeeze(-1).contiguous(),
    )


def _grouped_activation_codes(rows, geometry, included=None):
    if geometry.activation_mode == "min-offset" and (
        included is None or bool(included.all())
    ):
        return _grouped_min_offset_codes(rows, geometry)
    width = geometry.stored_width
    padding = geometry.groups * width - geometry.inputs
    grouped = F.pad(rows, (0, padding)) if padding else rows
    grouped = grouped.reshape(rows.shape[0], geometry.groups, width)
    if included is not None:
        included = F.pad(included, (0, padding)).reshape(geometry.groups, width)
    codes, scales, zero_points, minimums = _activation_parameters(
        grouped, geometry, included
    )
    zeros = zero_points.squeeze(-1).contiguous() if zero_points is not None else None
    offsets = minimums.squeeze(-1).contiguous() if minimums is not None else None
    return codes.contiguous(), scales.squeeze(-1).contiguous(), zeros, offsets


def _packed_activation_groups(
    rows, geometry, included, *, cuda_quantize=False, native_arrays=False
):
    if cuda_quantize and rows.device.type == "cuda":
        groups = _cuda_quantize_activations(
            rows,
            geometry.stored_width,
            geometry.groups,
            geometry.activation_bits,
            geometry.activation_mode,
            included=included,
            activation_dtype=geometry.activation_dtype,
        )
        return (groups, None) if native_arrays else groups
    if native_arrays:
        arrays = native_activation_groups(
            rows, geometry, included, arrays=True
        )
        if arrays is not None:
            groups = tuple(
                None if array is None else torch.from_numpy(array)
                for array in arrays
            )
            return groups, arrays
        codes, scales, zeros, offsets = _grouped_activation_codes(
            rows, geometry, included
        )
        if geometry.activation_bits == 4:
            codes = pack_codes(codes, 4)
        return (codes, scales, zeros, offsets), None
    native_groups = native_activation_groups(rows, geometry, included)
    if native_groups is not None:
        return native_groups
    codes, scales, zeros, offsets = _grouped_activation_codes(rows, geometry, included)
    if geometry.activation_bits == 4:
        codes = pack_codes(codes, 4)
    return codes, scales, zeros, offsets


def _cpu_activation_groups(geometry, rows, included, prepared_groups, *, batch_raw):
    grouped = prepared_groups
    mode = geometry.activation_mode
    quantizer = (
        _cpu._NATIVE_MIN_OFFSET if mode == "min-offset" else _cpu._NATIVE_QUANTIZE
    )
    if (
        grouped is None
        and quantizer is not None
        and rows.shape[0] > _cpu._NATIVE_ROW_LIMIT
    ):
        group_elements = rows.shape[0] * geometry.stored_width
        groups_per_window = _CPU_ACTIVATION_TILE_ELEMENTS // group_elements
        if geometry.groups <= groups_per_window:
            if group_elements * geometry.groups >= 32768:
                grouped = native_activation_groups(
                    rows, geometry, included, packed=False
                )
        elif groups_per_window and mode != "symmetric":
            yield from _cpu_activation_windows(
                geometry, rows, included, groups_per_window
            )
            return
    if grouped is None and batch_raw:
        grouped = _grouped_activation_codes(rows, geometry, included)
    if grouped is None:
        for group in range(geometry.groups):
            span = geometry.span(group)
            group_mask = included[span] if included is not None else None
            yield _activation_parameters(rows[:, span], geometry, group_mask)
        return

    codes, scales, zeros, offsets = grouped
    decode_a4 = prepared_groups is not None and geometry.activation_bits == 4
    for group in range(geometry.groups):
        span = geometry.span(group)
        width = span.stop - span.start
        activation = codes[:, group]
        if decode_a4:
            try:
                version = activation._version
            except RuntimeError:
                version = None
            if (
                version is not None
                and activation.numel() <= _DECODED_ACTIVATION_CACHE_ELEMENTS
            ):
                key = (
                    activation.data_ptr(),
                    activation.shape,
                    activation.stride(),
                    activation.dtype,
                    activation.device,
                    version,
                )
                cached = _DECODED_ACTIVATION_CACHE.get(key)
                if cached is None:
                    decoded = signed_codes(activation, 4)
                    if len(_DECODED_ACTIVATION_CACHE) >= _DECODED_ACTIVATION_CACHE_LIMIT:
                        _DECODED_ACTIVATION_CACHE.pop(
                            next(iter(_DECODED_ACTIVATION_CACHE)), None
                        )
                    _DECODED_ACTIVATION_CACHE[key] = (activation, decoded)
                    activation = decoded
                else:
                    activation = cached[1]
            else:
                activation = signed_codes(activation, 4)
        yield (
            activation[:, :width],
            scales[:, group, None],
            zeros[:, group, None] if zeros is not None else None,
            offsets[:, group, None] if offsets is not None else None,
        )


def _cpu_activation_windows(geometry, rows, included, groups_per_window):
    for first in range(0, geometry.groups, groups_per_window):
        last = min(geometry.groups, first + groups_per_window) - 1
        span = slice(geometry.span(first).start, geometry.span(last).stop)
        window = replace(geometry, inputs=span.stop - span.start)
        window_mask = included[span] if included is not None else None
        # Each window fits the signed-code staging budget.
        yield from _cpu_activation_groups(
            window, rows[:, span], window_mask, None, batch_raw=False
        )


_JOINED_DENSE_CACHE = "_joined_dense_weight_cache"
_SINGLE_ROW_CACHE = "_single_row_weight_cache"
_JOINT_SUM_CACHE = "_joint_dense_sum_cache"


def _buffer_version(tensor):
    if tensor is None:
        return None
    try:
        return tensor._version
    except RuntimeError:
        # Inference tensors do not track a version counter.
        return None


def _joined_dense_sources(projections):
    sources = []
    for layer in projections:
        codes = layer._buffers["codes"]
        masks = layer._buffers["masks"]
        scales = layer._buffers["scales"]
        sources.append(
            (
                layer,
                codes,
                _buffer_version(codes),
                masks,
                _buffer_version(masks),
                scales,
                _buffer_version(scales),
            )
        )
    return tuple(sources)


def _same_joined_dense_sources(sources, projections):
    if len(sources) != len(projections):
        return False
    for source, layer in zip(sources, projections, strict=True):
        if source[0] is not layer:
            return False
        codes = layer._buffers["codes"]
        masks = layer._buffers["masks"]
        scales = layer._buffers["scales"]
        if (
            source[1] is not codes
            or source[2] != _buffer_version(codes)
            or source[3] is not masks
            or source[4] != _buffer_version(masks)
            or source[5] is not scales
            or source[6] != _buffer_version(scales)
        ):
            return False
    return True


def _joined_dense_cache_slot(projections, width):
    if (
        len(projections) < 2
        or not all(type(layer) is PackedProjection for layer in projections)
    ):
        return None, None
    owner = projections[0]
    cached = owner.__dict__.get(_JOINED_DENSE_CACHE)
    if (
        cached is not None
        and cached[0] == width
        and _same_joined_dense_sources(cached[1], projections)
    ):
        return owner, cached[2]
    return owner, None


def _cpu_joined_dense_full(projections, width):
    owner, cached = _joined_dense_cache_slot(projections, width)
    if cached is not None:
        return cached
    joined = torch.cat(
        [layer._all_integer_weights(width) for layer in projections],
        dim=1,
    )
    scales = torch.cat([layer.scales for layer in projections])
    grouped = torch.cat([layer.scales.T for layer in projections], dim=1)
    result = (joined, scales, grouped)
    if owner is not None:
        owner.__dict__[_JOINED_DENSE_CACHE] = (
            width,
            _joined_dense_sources(projections),
            result,
        )
        owner.__dict__.pop(_SINGLE_ROW_CACHE, None)
        owner.__dict__.pop(_JOINT_SUM_CACHE, None)
    return result


def _cpu_joined_dense_weights(projections, width, group=slice(None)):
    if type(group) is int:
        return torch.cat(
            [layer._integer_weights(group, width) for layer in projections]
        )
    if group == slice(None):
        return _cpu_joined_dense_full(projections, width)[0]
    packed = [layer.codes[:, group] for layer in projections]
    bits = [layer.shape.bits for layer in projections]
    if all(precision == bits[0] for precision in bits):
        return signed_codes(torch.cat(packed), bits[0])[..., :width]
    return torch.cat(
        [
            signed_codes(values, precision)[..., :width]
            for values, precision in zip(packed, bits, strict=True)
        ]
    )


def _cpu_single_row_products(projections, groups, *, packed):
    geometry = projections[0].shape
    width = geometry.stored_width
    tail = geometry.inputs - (geometry.groups - 1) * width
    codes, scales, zeros, minimums = groups
    use_float = width <= _cpu._FLOAT_INT8_DOT_WIDTH
    float_bmm = use_float and torch.bmm is _ORIGINAL_BMM
    cache_key = None
    cached = None
    if packed:
        try:
            version = codes._version
        except (AttributeError, RuntimeError):
            version = None
        if version is not None:
            cache_key = (
                codes.data_ptr(),
                codes.shape,
                codes.stride(),
                codes.dtype,
                codes.device,
                version,
                geometry.activation_bits,
                width,
            )
            cached = _SINGLE_ROW_ACTIVATION_CACHE.get(cache_key)
    if cached is not None:
        activations = cached[1] if not float_bmm else None
        float_activations = cached[2] if float_bmm else None
    else:
        original_codes = codes
        if packed and geometry.activation_bits == 4:
            codes = signed_codes(codes, 4)
        if packed:
            int_activations = codes[0, :, :width].to(torch.int32).unsqueeze(2)
            float_activations = (
                codes[0, :, :width].to(torch.float32).unsqueeze(2)
                if use_float
                else None
            )
            if cache_key is not None:
                if (
                    len(_SINGLE_ROW_ACTIVATION_CACHE)
                    >= _SINGLE_ROW_ACTIVATION_CACHE_LIMIT
                ):
                    _SINGLE_ROW_ACTIVATION_CACHE.pop(
                        next(iter(_SINGLE_ROW_ACTIVATION_CACHE)), None
                    )
                _SINGLE_ROW_ACTIVATION_CACHE[cache_key] = (
                    original_codes,
                    int_activations,
                    float_activations,
                )
            if float_bmm:
                activations = None
            else:
                activations = int_activations
        else:
            float_activations = None
            if float_bmm:
                activations = None
                float_activations = (
                    codes[0, :, :width].to(torch.float32).unsqueeze(2)
                )
            else:
                activations = codes[0, :, :width].to(torch.int32).unsqueeze(2)
    activation_steps = scales.T
    zero_shift = (
        1 << (geometry.activation_bits - 1)
        if geometry.activation_mode == "min-offset" and zeros is not None
        else None
    )
    zero_points = (
        None if zero_shift is not None else (zeros.T if zeros is not None else None)
    )
    activation_minimums = minimums.T if minimums is not None else None

    joined = (
        len(projections) > 1
        and sum(layer.codes.numel() * (8 // layer.shape.bits) for layer in projections)
        <= _CPU_SINGLE_ROW_WEIGHT_ELEMENTS
    )
    joined_sums = None
    if joined:
        joined_weights, joined_scales, _ = _cpu_joined_dense_full(projections, width)
        owner = projections[0]
        cached = owner.__dict__.get(_SINGLE_ROW_CACHE)
        if cached is not None and cached[0] is joined_weights:
            weights = cached[1]
            joined_sums = cached[2]
            float_weights = cached[3]
        else:
            weights = joined_weights.to(torch.int32)
            if tail < width:
                weights[-1, :, tail:].zero_()
            joined_sums = (
                weights.sum(dim=-1, dtype=torch.int64)
                if zeros is not None
                else None
            )
            float_weights = weights.to(torch.float32) if use_float else None
            owner.__dict__[_SINGLE_ROW_CACHE] = (
                joined_weights,
                weights,
                joined_sums,
                float_weights,
            )
        tiles = ((weights, joined_scales, float_weights),)
    else:
        tiles = (
            (layer._all_integer_weights(width), layer.scales, None)
            for layer in projections
        )

    outputs = []
    for weights, weight_scales, float_weights in tiles:
        if not joined:
            weights = weights.to(torch.int32)
            if tail < width:
                weights[-1, :, tail:].zero_()
            if float_bmm:
                float_weights = weights.to(torch.float32)
        if float_bmm:
            dot = (
                torch.bmm(float_weights, float_activations)
                .to(torch.int32)
                .squeeze(2)
            )
        else:
            dot = torch.bmm(weights, activations).squeeze(2)
        if zeros is None:
            sums = None
        elif joined:
            sums = joined_sums
        else:
            sums = weights.sum(dim=-1, dtype=torch.int64)
        scaled = _rescale_products(
            dot,
            activation_steps,
            weight_scales.T,
            zero_points,
            sums,
            activation_minimums,
            zero_shift=zero_shift,
        )
        output = torch.zeros(weights.shape[1], dtype=torch.float64, device=_CPU)
        # Use the same FP64 group accumulation order as the streaming path.
        for group in scaled.unbind(0):
            output.add_(group)
        outputs.append(output.unsqueeze(0))
    if joined:
        widths = tuple(layer.shape.outputs for layer in projections)
        return outputs[0].split(widths, dim=1)
    return outputs


def _cpu_joint_dense_products(projections, groups, row_count, widths):
    output = torch.zeros((row_count, sum(widths)), dtype=torch.float64, device=_CPU)
    geometry = projections[0].shape
    width = geometry.stored_width
    zero_shift = (
        1 << (geometry.activation_bits - 1)
        if geometry.activation_mode == "min-offset"
        else None
    )
    joined_weights, _, joined_scales = _cpu_joined_dense_full(projections, width)
    owner = projections[0]
    cached_sums = owner.__dict__.get(_JOINT_SUM_CACHE)
    sums_map = (
        cached_sums[1]
        if cached_sums is not None and cached_sums[0] is joined_weights
        else None
    )
    for group, (codes, scales, zeros, offsets) in enumerate(groups):
        weights = joined_weights[group]
        if codes.shape[1] < width:
            weights = weights[:, : codes.shape[1]].contiguous()
        dot = integer_mm(codes, weights)
        if zeros is not None:
            if sums_map is None:
                sums_map = {}
                owner.__dict__[_JOINT_SUM_CACHE] = (joined_weights, sums_map)
            key = (group, codes.shape[1])
            sums = sums_map.get(key)
            if sums is None:
                sums = weights.sum(dim=-1, dtype=torch.int64)
                sums_map[key] = sums
        else:
            sums = None
        weight_scales = joined_scales[group]
        output.add_(
            _rescale_products(
                dot,
                scales,
                weight_scales,
                None if zero_shift is not None else zeros,
                sums,
                offsets,
                zero_shift=zero_shift,
            )
        )
    return output.split(widths, dim=1)


def _native_cpu_products(
    projections, rows, included, prepared_groups, native_groups=None
):
    """Run native row kernels in bounded row tiles, or return None to fall back."""
    if not all(type(layer) is PackedProjection for layer in projections):
        return None
    limit = native_row_limit(projections)
    row_count = (
        rows.shape[0] if prepared_groups is None else prepared_groups[0].shape[0]
    )
    geometry = projections[0].shape
    if limit < 1 or (limit == 1 and row_count > 1):
        return None
    dense = all(layer._buffers["masks"] is None for layer in projections)
    if (
        row_count > 16
        and dense
        and geometry.groups == 1
        and geometry.stored_width < 16
        and sum(layer.shape.outputs for layer in projections) > 32
    ):
        return None
    if prepared_groups is None:
        elements = geometry.groups * geometry.stored_width
        if elements > _CPU_ACTIVATION_TILE_ELEMENTS:
            return None
        step = min(limit, row_count, _CPU_ACTIVATION_TILE_ELEMENTS // elements)
    else:
        step = min(limit, row_count)
    if step < 1:
        return None
    packed = prepared_groups is None and geometry.activation_bits == 4 and dense
    mode = geometry.activation_mode
    single = len(projections) == 1
    if mode == "min-offset":
        raw_kernel = (
            _cpu._NATIVE_RAW_MIN_OFFSET
            if single
            else _cpu._NATIVE_RAW_MIN_OFFSET_BANK
        )
        native_quantizer = _cpu._NATIVE_MIN_OFFSET
        raw_included = included is not None
    else:
        if dense:
            if single:
                kernels = (
                    (_cpu._NATIVE_RAW_ROWS4, _cpu._NATIVE_RAW_AFFINE_ROWS4)
                    if geometry.activation_bits == 4
                    else (_cpu._NATIVE_RAW_ROWS, _cpu._NATIVE_RAW_AFFINE_ROWS)
                )
            else:
                kernels = (
                    (_cpu._NATIVE_RAW_BANK4, _cpu._NATIVE_RAW_AFFINE_BANK4)
                    if geometry.activation_bits == 4
                    else (_cpu._NATIVE_RAW_BANK, _cpu._NATIVE_RAW_AFFINE_BANK)
                )
        elif single:
            kernels = (
                (
                    _cpu._NATIVE_RAW_SPARSE_ROWS4,
                    _cpu._NATIVE_RAW_SPARSE_AFFINE_ROWS4,
                )
                if geometry.activation_bits == 4
                else (
                    _cpu._NATIVE_RAW_SPARSE_ROWS,
                    _cpu._NATIVE_RAW_SPARSE_AFFINE_ROWS,
                )
            )
        else:
            kernels = (
                (
                    _cpu._NATIVE_RAW_SPARSE_BANK4,
                    _cpu._NATIVE_RAW_SPARSE_AFFINE_BANK4,
                )
                if geometry.activation_bits == 4
                else (
                    _cpu._NATIVE_RAW_SPARSE_BANK,
                    _cpu._NATIVE_RAW_SPARSE_AFFINE_BANK,
                )
            )
        symmetric_kernel, affine_kernel = kernels
        raw_kernel = (
            symmetric_kernel
            if mode == "symmetric"
            else affine_kernel if mode == "affine" else None
        )
        native_quantizer = _cpu._NATIVE_QUANTIZE
        raw_included = included is None or _cpu._NATIVE_RAW_RESIDUAL
    fused_raw = (
        raw_kernel is not None
        and native_quantizer is not None
        and prepared_groups is None
        and raw_included
        and (
            (dense and geometry.sparsity == "dense")
            or (
                not dense
                and any(layer.shape.sparsity == "2:4" for layer in projections)
            )
        )
    )
    native_float = all(
        layer._buffers["bias"] is None
        and layer._buffers["residual_columns"].numel() == 0
        for layer in projections
    )
    fused_float = fused_raw and native_float
    if fused_raw and row_count <= step:
        if single:
            result = _cpu.native_raw_rows(
                projections[0],
                rows,
                float_output=fused_float,
                included=included,
            )
            if result is not None:
                return [result]
        else:
            results = _cpu.native_raw_rows_bank(
                projections,
                rows,
                float_output=fused_float,
                included=included,
            )
            if results is not None:
                return results
        fused_raw = False
    outputs = []
    for start in range(0, row_count, step):
        stop = min(row_count, start + step)
        if fused_raw:
            if single:
                result = _cpu.native_raw_rows(
                    projections[0],
                    rows[start:stop],
                    float_output=fused_float,
                    included=included,
                )
                if result is not None:
                    outputs.append([result])
                    continue
            else:
                results = _cpu.native_raw_rows_bank(
                    projections,
                    rows[start:stop],
                    float_output=fused_float,
                    included=included,
                )
                if results is not None:
                    outputs.append(results)
                    continue
            fused_raw = False
        if prepared_groups is None:
            groups = native_activation_groups(
                rows[start:stop], geometry, included, packed=packed, arrays=True
            )
            if groups is None:
                groups = _grouped_activation_codes(rows[start:stop], geometry, included)
                packed = False
            activation_bits = geometry.activation_bits if packed else 8
        else:
            prepared_source = (
                native_groups if native_groups is not None else prepared_groups
            )
            if start == 0 and stop == row_count:
                groups = prepared_source
            else:
                groups = tuple(
                    None if group is None else group[start:stop]
                    for group in prepared_source
                )
            activation_bits = geometry.activation_bits
        outputs.append(
            native_rows(projections, groups, activation_bits, float_output=native_float)
        )
        if outputs[-1] is None:
            return None
    if len(outputs) == 1:
        return list(outputs[0])
    return [torch.cat(chunks, dim=0) for chunks in zip(*outputs, strict=True)]


def _cpu_group_products(
    projections, rows, included, prepared_groups, native_groups=None
):
    geometry = projections[0].shape
    row_count = (
        rows.shape[0] if prepared_groups is None else prepared_groups[0].shape[0]
    )
    native_outputs = _native_cpu_products(
        projections, rows, included, prepared_groups, native_groups
    )
    if native_outputs is not None:
        return native_outputs

    if (
        row_count == 1
        and geometry.groups > 1
        and all(
            type(layer) is PackedProjection
            and layer.masks is None
            and layer.codes.numel() * (8 // layer.shape.bits)
            <= _CPU_SINGLE_ROW_WEIGHT_ELEMENTS
            for layer in projections
        )
    ):
        packed = prepared_groups is not None
        groups = (
            prepared_groups
            if packed
            else _grouped_activation_codes(rows, geometry, included)
        )
        try:
            return _cpu_single_row_products(projections, groups, packed=packed)
        except NotImplementedError:
            pass

    batch_raw = (
        prepared_groups is None
        and geometry.groups > 1
        and row_count * geometry.groups * geometry.stored_width
        <= _CPU_ACTIVATION_TILE_ELEMENTS
    )
    groups = _cpu_activation_groups(
        geometry, rows, included, prepared_groups, batch_raw=batch_raw
    )
    has_sparse = any(layer.masks is not None for layer in projections)
    if (
        row_count > 1
        and len(projections) > 1
        and not has_sparse
        and all(type(layer) is PackedProjection for layer in projections)
    ):
        widths = tuple(layer.shape.outputs for layer in projections)
        total_outputs = sum(widths)
        decoded_width = max(
            layer.codes.shape[-1] * (8 // layer.shape.bits) for layer in projections
        )
        if (
            total_outputs * decoded_width <= _CPU_JOINT_WEIGHT_ELEMENTS
            and total_outputs * row_count <= _CPU_JOINT_DOT_ELEMENTS
        ):
            return _cpu_joint_dense_products(projections, groups, row_count, widths)

    outputs = [
        torch.zeros((row_count, layer.shape.outputs), dtype=torch.float64, device=_CPU)
        for layer in projections
    ]
    if not row_count:
        return outputs

    sparse_width = 4 * geometry.blocks
    sparse_int8_columns = (
        min(_SPARSE_INT8_OUTPUT_TILE, _SPARSE_TILE_ELEMENTS // sparse_width)
        if has_sparse
        else 0
    )
    pairs = tuple(zip(projections, outputs, strict=True))
    for group, (codes, scales, zeros, offsets) in enumerate(groups):
        dense_wide = None
        tile_codes = None
        sparse_padded = None
        for layer, output in pairs:
            tile_outputs = layer.shape.outputs
            if layer.masks is not None:
                tile_outputs = min(tile_outputs, sparse_int8_columns)
                tiled = use_sparse_mm(codes, tile_outputs)
            else:
                tiled = use_int8_mm(codes, tile_outputs)
            if tiled and tile_codes is None:
                tile_codes = codes.contiguous()
            if layer.masks is None:
                if not tiled and dense_wide is None:
                    dense_wide = codes.to(torch.int32)
                layer._accumulate_dense_group(
                    output,
                    tile_codes if tiled else dense_wide,
                    scales,
                    zeros,
                    offsets,
                    group,
                )
            elif tiled:
                layer._accumulate_sparse_int8_group(
                    output,
                    tile_codes,
                    scales,
                    zeros,
                    offsets,
                    group,
                    tile_outputs,
                )
            else:
                if sparse_padded is None:
                    padding = sparse_width - codes.shape[1]
                    sparse_padded = F.pad(codes, (0, padding)) if padding else codes
                layer._accumulate_sparse_group(
                    output, sparse_padded, scales, zeros, offsets, group
                )
    return outputs


def _matching_input_rows(weight, inputs, label):
    activation = _finite_float(inputs, f"{label} activations")
    if weight.ndim != 2 or min(weight.shape) < 1:
        raise ValueError(
            "Weight must have shape [outputs, inputs] with positive widths"
        )
    if (
        activation.ndim == 0
        or activation.shape[-1] != weight.shape[-1]
        or activation.numel() == 0
    ):
        raise ValueError(
            f"{label} must include at least one nonempty row matching the weight input width"
        )
    return activation.reshape(-1, weight.shape[-1])


def _sparsity_gram(shape, selection, rows):
    if selection not in ("magnitude", "activation"):
        raise ValueError("Sparsity selection must be 'magnitude' or 'activation'")
    if selection == "magnitude":
        return None
    if shape.sparsity != "2:4":
        raise ValueError("Activation sparsity selection requires 2:4 sparsity")
    if rows is None:
        raise ValueError(
            "Activation sparsity selection requires calibration activations"
        )
    return activation_gram(rows)


def _residual_count(width, count, fraction, method, *, label="Residual column count"):
    count = _integer(count, label)
    if not 0 <= count <= width:
        raise ValueError(f"{label} must fit the input width")
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, Real)
        or not 0 <= fraction <= 1
    ):
        raise ValueError("Residual feature fraction must be a real number in [0, 1]")
    if method not in ("weighted-peak", "activation-peak"):
        raise ValueError(
            "Residual selection must be 'weighted-peak' or 'activation-peak'"
        )
    return max(count, int(width * fraction))


def _select_residual_columns(scores, count):
    if count <= 0:
        return ()
    width = scores.numel()
    if count >= width:
        return tuple(range(width))
    selected = scores.argsort(descending=True, stable=True)[:count]
    return tuple(sorted(selected.tolist()))


@torch.no_grad()
def rank_residual_columns(
    weight, calibration, count=0, *, fraction=0.0, method="weighted-peak"
):
    """Rank calibration peaks, optionally scaled by each input's peak weight."""
    weight = _finite_float(weight, "Weight")
    rows = _matching_input_rows(weight, calibration, "Calibration")
    count = _residual_count(weight.shape[-1], count, fraction, method)
    scores = rows.abs().amax(0)
    if method == "weighted-peak":
        scores = scores.double() * weight.abs().amax(0)
    return _select_residual_columns(scores, count)


class PackedProjection(nn.Module):
    """Inference-only operator with packed weights and dynamic activation codes."""

    def __init__(
        self,
        shape,
        codes,
        scales,
        residual_columns,
        residual_weight,
        bias=None,
        *,
        masks=None,
    ):
        super().__init__()
        if not isinstance(shape, ProjectionShape):
            raise TypeError("shape must be a ProjectionShape")
        self.shape = shape
        self._validate(
            codes, scales, residual_columns, residual_weight, bias, masks=masks
        )
        self.register_buffer("codes", codes.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        self.register_buffer("residual_columns", residual_columns.detach().contiguous())
        self.register_buffer("residual_weight", residual_weight.detach().contiguous())
        self.register_buffer(
            "bias", bias.detach().contiguous() if bias is not None else None
        )
        self.register_buffer(
            "masks", masks.detach().contiguous() if masks is not None else None
        )

    def _packed_state_geometry(self):
        return asdict(self.shape) | {"has_bias": self.bias is not None}

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        metadata = getattr(destination, "_metadata", None)
        if metadata is not None:
            metadata[prefix[:-1]][_PACKED_STATE_METADATA] = (
                self._packed_state_geometry()
            )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Run after user pre-hooks, but before PyTorch copies any packed buffer.
        self.__dict__.pop("_integer_weight_cache", None)
        self.__dict__.pop("_weight_sum_cache", None)
        self.__dict__.pop("_sparse_group_cache", None)
        self.__dict__.pop(_JOINED_DENSE_CACHE, None)
        self.__dict__.pop(_SINGLE_ROW_CACHE, None)
        self.__dict__.pop(_JOINT_SUM_CACHE, None)
        self.__dict__.pop("_native_buffer_cache", None)
        self.__dict__.pop("_native_payload_cache", None)
        self.__dict__.pop("_prepared_layout_cache", None)
        self.__dict__.pop("_prepared_cache", None)
        self.__dict__.pop("_validated_layout_cache", None)
        self.__dict__.pop("_included_cache", None)
        with self._register_load_state_dict_pre_hook(self._check_packed_state):
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )

    def _check_packed_state(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        try:
            if _PACKED_STATE_METADATA in local_metadata:
                saved = local_metadata[_PACKED_STATE_METADATA]
                expected = self._packed_state_geometry()
                if (
                    not isinstance(saved, Mapping)
                    or saved.keys() != expected.keys()
                    or any(
                        type(saved[name]) is not type(value) or saved[name] != value
                        for name, value in expected.items()
                    )
                ):
                    raise ValueError("Saved packed projection geometry does not match")
            if not any(prefix + name in state_dict for name in _PACKED_STATE_BUFFERS):
                return

            buffers = {}
            devices = set()
            assign = local_metadata.get("assign_to_params_buffers", False)
            for name in _PACKED_STATE_BUFFERS:
                target = self._buffers[name]
                key = prefix + name
                if target is None:
                    if key in state_dict:
                        raise ValueError(f"Packed projection does not use {name}")
                    buffers[name] = None
                    continue
                value = state_dict.get(key, target)
                if not torch.is_tensor(value):
                    raise ValueError(f"{name} must be a tensor")
                _dense_tensor(value, name, value.device)
                if value.shape != target.shape or value.dtype != target.dtype:
                    raise ValueError(f"{name} has an incompatible dtype or shape")
                if assign:
                    devices.add(value.device)
                    if value.device.type not in {"cpu", "cuda"} or len(devices) > 1:
                        raise ValueError(
                            "Assigned packed buffers must share a CPU or CUDA device"
                        )
                buffers[name] = value.detach().cpu()
            self._validate(**buffers)
        except (TypeError, ValueError, RuntimeError) as error:
            label = prefix[:-1] or "<root>"
            error_msgs.append(f"Cannot load packed projection {label!r}: {error}")
            # PyTorch passes a local copy of the state mapping into this hook.
            for name in _PACKED_STATE_BUFFERS:
                state_dict.pop(prefix + name, None)

    def _validate_layout(
        self, codes, scales, residual_columns, residual_weight, bias, *, masks, device
    ):
        geometry = self.shape
        for name, tensor, dtype, expected in (
            ("Codes", codes, torch.uint8, geometry.code_shape),
            ("Scales", scales, torch.float32, (geometry.outputs, geometry.groups)),
            ("Residual columns", residual_columns, torch.int64, None),
            ("Residual weight", residual_weight, torch.float32, None),
        ):
            _dense_tensor(tensor, name, device)
            if tensor.dtype != dtype or (
                expected is not None and tensor.shape != expected
            ):
                raise ValueError(f"{name} has an invalid dtype or shape")

        if geometry.sparsity == "2:4":
            _dense_tensor(masks, "Sparse masks", device)
            if masks.dtype != torch.uint8 or masks.shape != geometry.mask_shape:
                raise ValueError("Sparse masks have an invalid dtype or shape")
        elif masks is not None:
            raise ValueError("Dense projections do not use sparse masks")

        if residual_columns.ndim != 1:
            raise ValueError("Residual columns must be a one-dimensional index list")
        if residual_weight.shape != (geometry.outputs, residual_columns.numel()):
            raise ValueError(
                "Residual weight must have one finite column per residual input"
            )
        if bias is not None:
            _dense_tensor(bias, "Bias", device)
            if bias.dtype != torch.float32 or bias.shape != (geometry.outputs,):
                raise ValueError(
                    "Bias must contain one finite float32 value per output"
                )

    def _validate_residual_columns(self, columns):
        if columns.numel() and (
            (columns[0] < 0)
            | (columns[-1] >= self.shape.inputs)
            | (columns[1:] <= columns[:-1]).any()
        ):
            raise ValueError("Residual columns must be sorted unique input indices")

    def _validate_dense_codes(self, codes, residual_columns):
        geometry = self.shape
        packed4 = geometry.bits == 4
        limit = _PACKED_VALIDATION_TILE_ELEMENTS
        groups_per_tile = max(1, limit // geometry.packed_width)
        tail = geometry.inputs - (geometry.groups - 1) * geometry.group_size
        array = None
        if codes.device.type == "cpu" and codes.is_contiguous():
            try:
                array = _cpu._read_buffer(codes)
            except _cpu._DLPACK_EXPORT_ERRORS:
                array = None
        if array is not None:
            for start in range(0, geometry.groups, groups_per_tile):
                stop = min(start + groups_per_tile, geometry.groups)
                rows_per_tile = max(
                    1, limit // (geometry.packed_width * (stop - start))
                )
                for row in range(0, geometry.outputs, rows_per_tile):
                    chunk = array[row : row + rows_per_tile, start:stop]
                    if packed4:
                        if np.any(~_VALID_DENSE_BYTE_NUMPY[chunk]):
                            raise ValueError("Packed weights contain a reserved code")
                        if geometry.stored_width % 2 and np.any(chunk[..., -1] >> 4):
                            raise ValueError("Packed weight padding must be zero")
                        if stop == geometry.groups and (
                            np.any(chunk[:, -1, (tail + 1) // 2 :])
                            or (
                                tail % 2
                                and np.any(chunk[:, -1, tail // 2] >> 4)
                            )
                        ):
                            raise ValueError("Packed weight padding must be zero")
                    else:
                        if np.any(chunk == 128):
                            raise ValueError("Packed weights contain a reserved code")
                        if stop == geometry.groups and np.any(
                            chunk[:, -1, tail:]
                        ):
                            raise ValueError("Packed weight padding must be zero")
            try:
                columns = _cpu._read_buffer(residual_columns)
            except _cpu._DLPACK_EXPORT_ERRORS:
                columns = None
            if columns is not None:
                for column in range(0, len(columns), limit):
                    selected = columns[column : column + limit]
                    groups = selected // geometry.group_size
                    positions = selected % geometry.group_size
                    byte_positions = positions // 2 if packed4 else positions
                    shifts = (positions % 2) * 4 if packed4 else None
                    rows_per_tile = max(1, limit // len(selected))
                    for row in range(0, geometry.outputs, rows_per_tile):
                        residual = array[
                            row : row + rows_per_tile, groups, byte_positions
                        ]
                        if packed4:
                            residual = (residual >> shifts) & 15
                        if np.any(residual):
                            raise ValueError(
                                "Residual inputs must be zero in the packed weight"
                            )
                return

        for start in range(0, geometry.groups, groups_per_tile):
            stop = min(start + groups_per_tile, geometry.groups)
            rows_per_tile = max(1, limit // (geometry.packed_width * (stop - start)))
            for row in range(0, geometry.outputs, rows_per_tile):
                chunk = codes[row : row + rows_per_tile, start:stop]
                if packed4:
                    if ((chunk & 15) == 8).any() or ((chunk & 240) == 128).any():
                        raise ValueError("Packed weights contain a reserved code")
                    if geometry.stored_width % 2 and (chunk[..., -1] >> 4).any():
                        raise ValueError("Packed weight padding must be zero")
                    if stop == geometry.groups and (
                        chunk[:, -1, (tail + 1) // 2 :].any()
                        or (tail % 2 and (chunk[:, -1, tail // 2] >> 4).any())
                    ):
                        raise ValueError("Packed weight padding must be zero")
                else:
                    if (chunk == 128).any():
                        raise ValueError("Packed weights contain a reserved code")
                    if stop == geometry.groups and chunk[:, -1, tail:].any():
                        raise ValueError("Packed weight padding must be zero")

        for column in range(0, residual_columns.numel(), limit):
            selected = residual_columns[column : column + limit]
            groups = selected // geometry.group_size
            positions = selected % geometry.group_size
            byte_positions = positions // 2 if packed4 else positions
            if packed4:
                shifts = ((positions % 2) * 4).to(torch.uint8)
            rows_per_tile = max(1, limit // len(selected))
            for row in range(0, geometry.outputs, rows_per_tile):
                residual = codes[row : row + rows_per_tile, groups, byte_positions]
                if packed4:
                    residual = (residual >> shifts) & 15
                if residual.any():
                    raise ValueError(
                        "Residual inputs must be zero in the packed weight"
                    )

    def _validate_sparse_codes_numpy(
        self, codes, masks, residual_columns
    ):
        geometry = self.shape
        bits = geometry.bits
        blocks = geometry.blocks
        reserved_code = -(1 << (bits - 1))
        if bits == 8:
            signed = codes.view(np.int8)
        else:
            view = codes.view(np.int8)
            signed = np.empty(
                view.shape[:-1] + (view.shape[-1] * 2,), dtype=np.int8
            )
            signed[..., 0::2] = (view << 4) >> 4
            signed[..., 1::2] = view >> 4
        reserved = (signed == reserved_code).any(axis=(0, 2))
        mask_bytes = (blocks + 1) // 2
        full_mask_bytes = mask_bytes - (blocks % 2)
        offsets = 8 * np.arange(mask_bytes, dtype=np.int64)
        residual = None
        has_residual = [False] * geometry.groups
        if len(residual_columns):
            residual = np.zeros((geometry.groups, 4 * blocks), dtype=bool)
            groups = residual_columns // geometry.group_size
            positions_in_group = residual_columns - groups * geometry.group_size
            residual[groups, positions_in_group] = True
            for group in groups:
                has_residual[int(group)] = True
        for group in range(geometry.groups):
            start = group * geometry.group_size
            stop = min(start + geometry.group_size, geometry.inputs)
            width = stop - start
            if reserved[group]:
                raise ValueError("Packed weights contain a reserved code")
            group_masks = masks[:, group, :]
            if blocks % 2 and np.any(group_masks[:, -1] >> 4):
                raise ValueError("Sparse mask padding must be zero")
            if full_mask_bytes and np.any(
                ~_VALID_MASK_BYTE_NUMPY[group_masks[:, :full_mask_bytes]]
            ):
                raise ValueError("Every sparse block mask must select two lanes")
            if blocks % 2 and np.any(
                ~_VALID_MASK_NIBBLE_NUMPY[group_masks[:, -1] & 15]
            ):
                raise ValueError("Every sparse block mask must select two lanes")
            need_positions = width < 4 * blocks or has_residual[group]
            if not need_positions:
                continue
            lanes = _CPU_PACKED_MASK_LANES_NUMPY[group_masks]
            positions = (
                (lanes + offsets[None, :, None])
                .reshape(masks.shape[0], -1)[:, : 2 * blocks]
            )
            if width < 4 * blocks:
                group_signed = signed[:, group, :]
                if np.any(
                    (group_signed != 0) & (positions >= width)
                ):
                    raise ValueError("Packed weight padding must be zero")
            if has_residual[group]:
                group_signed = signed[:, group, :]
                if np.any(
                    (group_signed != 0)
                    & residual[group][positions]
                ):
                    raise ValueError(
                        "Residual inputs must be zero in the packed weight"
                    )

    def _validate(
        self, codes, scales, residual_columns, residual_weight, bias, *, masks=None
    ):
        geometry = self.shape
        self._validate_layout(
            codes,
            scales,
            residual_columns,
            residual_weight,
            bias,
            masks=masks,
            device=_CPU,
        )
        if not _tensor_positive_finite(scales):
            raise ValueError("Weight scales must be finite and positive")
        self._validate_residual_columns(residual_columns)
        if not _tensor_all_finite(residual_weight):
            raise ValueError(
                "Residual weight must have one finite column per residual input"
            )
        if bias is not None and not _tensor_all_finite(bias):
            raise ValueError("Bias must contain one finite float32 value per output")

        if masks is None:
            self._validate_dense_codes(codes, residual_columns)
            return

        if (
            codes.device.type == "cpu"
            and masks.device.type == "cpu"
            and codes.is_contiguous()
            and masks.is_contiguous()
        ):
            try:
                code_array = _cpu._read_buffer(codes)
                mask_array = _cpu._read_buffer(masks)
                column_array = _cpu._read_buffer(residual_columns)
            except _cpu._DLPACK_EXPORT_ERRORS:
                code_array = None
            if code_array is not None:
                self._validate_sparse_codes_numpy(
                    code_array, mask_array, column_array
                )
                return

        reserved_code = -(1 << (geometry.bits - 1))
        for group in range(geometry.groups):
            span = geometry.span(group)
            signed = signed_codes(codes[:, group], geometry.bits)
            columns = residual_columns[
                (residual_columns >= span.start) & (residual_columns < span.stop)
            ]
            if (signed == reserved_code).any():
                raise ValueError("Packed weights contain a reserved code")
            width = span.stop - span.start
            positions = sparse_positions(
                masks[:, group], geometry.blocks, validate=True
            )
            if (signed.ne(0) & (positions >= width)).any():
                raise ValueError("Packed weight padding must be zero")
            if columns.numel():
                residual = torch.zeros(
                    4 * geometry.blocks, dtype=torch.bool, device=_CPU
                )
                residual[columns - span.start] = True
                if (signed.ne(0) & residual[positions]).any():
                    raise ValueError(
                        "Residual inputs must be zero in the packed weight"
                    )

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight,
        *,
        bits=4,
        group_size=128,
        residual_columns=(),
        bias=None,
        weight_clip=1.0,
        sparsity="dense",
        sparsity_selection="magnitude",
        calibration=None,
        activation_mode="symmetric",
        activation_dtype=None,
        activation_bits=None,
    ):
        """Fit one symmetric weight scale per output and group.

        Activation-based 2:4 selection uses representative CPU input rows.
        """
        source = _finite_float(weight, "Weight")
        if source.ndim != 2:
            raise ValueError("Weight must have shape [outputs, inputs]")
        shape = ProjectionShape(
            source.shape[1],
            source.shape[0],
            bits,
            group_size,
            sparsity,
            activation_mode,
            activation_dtype,
            activation_bits,
        )
        rows = None
        if sparsity_selection == "activation" and calibration is not None:
            rows = _matching_input_rows(source, calibration, "Calibration")
        gram = _sparsity_gram(shape, sparsity_selection, rows)
        return cls._pack_weight(
            source,
            shape,
            residual_columns=residual_columns,
            bias=bias,
            weight_clip=weight_clip,
            gram=gram,
        )

    @classmethod
    def _pack_weight(
        cls,
        source,
        shape,
        *,
        residual_columns=(),
        bias=None,
        weight_clip=1.0,
        gram=None,
        sparse_masks=None,
    ):
        if (
            isinstance(weight_clip, bool)
            or not isinstance(weight_clip, Real)
            or not 0 < weight_clip <= 1
        ):
            raise ValueError("Weight clip must be a real number in (0, 1]")
        weight_clip = float(weight_clip)
        if weight_clip == 0:
            raise ValueError("Weight clip is too small to represent")
        selected = sorted(
            _integer(index, "Residual column") for index in residual_columns
        )
        if len(set(selected)) != len(selected):
            raise ValueError("Residual columns must be unique")
        if selected and (selected[0] < 0 or selected[-1] >= shape.inputs):
            raise ValueError("Residual columns must fit the input width")
        indices = torch.tensor(selected, dtype=torch.int64)
        residual = source.index_select(1, indices)
        if selected:
            source = source.clone()
            source.index_fill_(1, indices, 0.0)
        if bias is not None:
            bias = _finite_float(bias, "Bias").clone()
            if bias.shape != (shape.outputs,):
                raise ValueError("Bias must contain one value per output")

        packed = torch.empty(shape.code_shape, dtype=torch.uint8)
        scales = torch.empty((shape.outputs, shape.groups), dtype=torch.float32)
        if sparse_masks is not None:
            if shape.sparsity != "2:4":
                raise ValueError("Reusing sparse masks requires 2:4 weights")
            _dense_tensor(sparse_masks, "Sparse masks", _CPU)
            if (
                sparse_masks.dtype != torch.uint8
                or sparse_masks.shape != shape.mask_shape
            ):
                raise ValueError("Sparse masks have an invalid dtype or shape")
            masks = sparse_masks.clone(memory_format=torch.contiguous_format)
        else:
            masks = (
                torch.empty(shape.mask_shape, dtype=torch.uint8)
                if shape.sparsity == "2:4"
                else None
            )
        max_code = (1 << (shape.bits - 1)) - 1
        width = shape.stored_width
        groups_per_tile = _CPU_WEIGHT_TILE_ELEMENTS // (shape.outputs * width)
        if masks is None and min(groups_per_tile, shape.groups) > 1:
            for first in range(0, shape.groups, groups_per_tile):
                stop = min(first + groups_per_tile, shape.groups)
                weights = source[:, first * width : stop * width]
                padding = (stop - first) * width - weights.shape[-1]
                if padding:
                    weights = F.pad(weights, (0, padding))
                groups = weights.reshape(shape.outputs, stop - first, width)
                integer, scale = _row_quantize(groups, max_code, weight_clip)
                packed[:, first:stop].copy_(pack_codes(integer, shape.bits))
                scales[:, first:stop].copy_(scale.squeeze(-1))
            return cls(shape, packed, scales, indices, residual, bias)

        for group in range(shape.groups):
            span = shape.span(group)
            weights = source[:, span]
            if sparse_masks is not None:
                positions = sparse_positions(masks[:, group], shape.blocks)
                padding = 4 * shape.blocks - weights.shape[1]
                if padding:
                    weights = F.pad(weights, (0, padding))
                weights = weights.gather(1, positions)
            elif masks is not None:
                local_gram = (
                    gram[span.start // 4 : (span.stop + 3) // 4]
                    if gram is not None
                    else None
                )
                weights, group_masks = prune_two_of_four(
                    weights, shape.blocks, gram=local_gram
                )
                masks[:, group].copy_(group_masks)
            integer, scale = _row_quantize(weights, max_code, weight_clip)
            integer = F.pad(integer, (0, shape.codes_per_group - weights.shape[1]))
            packed[:, group].copy_(pack_codes(integer, shape.bits))
            scales[:, group].copy_(scale.squeeze(1))
        return cls(shape, packed, scales, indices, residual, bias, masks=masks)

    @classmethod
    def from_linear(cls, module, **options):
        """Pack a CPU nn.Linear, Transformers Conv1D, or stock FalconLinear."""
        if type(module) is nn.Linear:
            return cls.from_weight(module.weight, bias=module.bias, **options)
        from .model import (
            _LINEAR_KIND,
            _projection_dimensions,
            _projection_kind,
            _projection_weight,
        )

        kind = _projection_kind(module, "Source projection", linear_subclasses=True)
        if kind == _LINEAR_KIND:
            return cls.from_weight(module.weight, bias=module.bias, **options)
        _projection_dimensions(module, "Source projection", kind)
        packed = cls.from_weight(
            _projection_weight(module, kind), bias=module.bias, **options
        )
        packed._source_projection_kind = kind
        return packed

    def _all_integer_weights(self, width):
        key = ("all", width)
        cache = self.__dict__.setdefault("_integer_weight_cache", {})
        cached = cache.get(key)
        if cached is not None:
            return cached
        signed = signed_codes(self.codes, self.shape.bits)
        result = signed[..., :width].permute(1, 0, 2).contiguous()
        cache[key] = result
        return result

    def _integer_weights(self, group, width, columns=slice(None)):
        if (
            self.masks is None
            and columns == slice(None)
            and width == self.shape.stored_width
        ):
            return self._all_integer_weights(width)[group]
        key = (group, width, columns.start, columns.stop, columns.step)
        cache = self.__dict__.setdefault("_integer_weight_cache", {})
        cached = cache.get(key)
        if cached is not None:
            return cached
        signed = signed_codes(self.codes[columns, group], self.shape.bits)
        if self.masks is None:
            result = signed[:, :width]
        else:
            blocks = self.shape.blocks
            positions = sparse_positions(self.masks[columns, group], blocks)
            dense = signed.new_zeros((signed.shape[0], 4 * blocks))
            result = dense.scatter_(1, positions, signed)[:, :width]
        cache[key] = result
        return result

    def _dense_weight_sums(self, group, width, columns, weights):
        if type(self) is not PackedProjection:
            return weights.sum(dim=-1, dtype=torch.int64)
        key = (group, width, columns.start, columns.stop, columns.step)
        cache = self.__dict__.setdefault("_weight_sum_cache", {})
        cached = cache.get(key)
        if cached is None:
            cached = weights.sum(dim=-1, dtype=torch.int64)
            cache[key] = cached
        return cached

    def _sparse_group_weights(self, group, columns, has_zeros):
        def build():
            weights = signed_codes(
                self.codes[columns, group], self.shape.bits
            ).to(torch.int32)
            sums = (
                weights.sum(dim=-1, dtype=torch.int64) if has_zeros else None
            )
            positions = sparse_positions(
                self.masks[columns, group], self.shape.blocks
            ).flatten()
            return weights, sums, positions

        if type(self) is not PackedProjection:
            return build()
        key = (group, columns.start, columns.stop, columns.step, has_zeros)
        cache = self.__dict__.setdefault("_sparse_group_cache", {})
        cached = cache.get(key)
        if cached is None:
            cached = cache[key] = build()
        return cached

    def _apply(self, fn, *args, **kwargs):
        self.__dict__.pop("_integer_weight_cache", None)
        self.__dict__.pop("_weight_sum_cache", None)
        self.__dict__.pop("_sparse_group_cache", None)
        self.__dict__.pop(_JOINED_DENSE_CACHE, None)
        self.__dict__.pop(_SINGLE_ROW_CACHE, None)
        self.__dict__.pop(_JOINT_SUM_CACHE, None)
        self.__dict__.pop("_native_buffer_cache", None)
        self.__dict__.pop("_native_payload_cache", None)
        self.__dict__.pop("_prepared_layout_cache", None)
        self.__dict__.pop("_prepared_cache", None)
        self.__dict__.pop("_validated_layout_cache", None)
        self.__dict__.pop("_included_cache", None)
        return super()._apply(fn, *args, **kwargs)

    @torch.no_grad()
    def dequantized_weight(self):
        """Reconstruct the weight as float32 on the packed tensors' device."""
        geometry = self.shape
        weight = torch.empty(
            (geometry.outputs, geometry.inputs),
            dtype=torch.float32,
            device=self.codes.device,
        )
        for group in range(geometry.groups):
            span = geometry.span(group)
            weight[:, span] = (
                self._integer_weights(group, span.stop - span.start)
                * self.scales[:, group, None]
            )
        if self.residual_columns.numel():
            weight[:, self.residual_columns] = self.residual_weight
        return weight

    def _accumulate_dense_group(
        self, output, activations, activation_scales, zero_points, minimums, group
    ):
        outputs = self.shape.outputs
        decoded_width = self.codes.shape[-1] * (8 // self.shape.bits)
        if type(self) is PackedProjection and (
            output.numel() > _CPU_DENSE_DOT_TILE_ELEMENTS
            or outputs * decoded_width > _CPU_DENSE_WEIGHT_TILE_ELEMENTS
        ):
            column_batch = min(
                outputs,
                _CPU_DENSE_WEIGHT_TILE_ELEMENTS // decoded_width,
                _CPU_DENSE_DOT_TILE_ELEMENTS,
            )
            row_batch = min(
                _CPU_DENSE_DOT_TILE_ELEMENTS // column_batch,
                _CPU_ACTIVATION_TILE_ELEMENTS // activations.shape[1],
            )
            self._accumulate_integer_tiles(
                output,
                activations,
                activation_scales,
                zero_points,
                minimums,
                group,
                column_batch,
                max(1, row_batch),
            )
            return
        weights = self._integer_weights(group, activations.shape[1])
        dot = (
            activations @ weights.to(torch.int32).T
            if activations.dtype == torch.int32
            else integer_mm(activations, weights)
        )
        sums = (
            self._dense_weight_sums(group, activations.shape[1], slice(None), weights)
            if zero_points is not None
            else None
        )
        zero_shift = (
            1 << (self.shape.activation_bits - 1)
            if self.shape.activation_mode == "min-offset"
            else None
        )
        output.add_(
            _rescale_products(
                dot,
                activation_scales,
                self.scales[:, group],
                None if zero_shift is not None else zero_points,
                sums,
                minimums,
                zero_shift=zero_shift,
            )
        )

    def _accumulate_sparse_int8_group(
        self,
        output,
        activations,
        activation_scales,
        zero_points,
        minimums,
        group,
        column_batch,
    ):
        # Expand one output tile. The row limit bounds the dot and epilogue scratch.
        width = activations.shape[1]
        row_batch = min(
            _SPARSE_INT8_ROW_TILE,
            _SPARSE_TILE_ELEMENTS // max(width, column_batch),
        )
        self._accumulate_integer_tiles(
            output,
            activations,
            activation_scales,
            zero_points,
            minimums,
            group,
            column_batch,
            row_batch,
        )

    def _accumulate_integer_tiles(
        self,
        output,
        activations,
        activation_scales,
        zero_points,
        minimums,
        group,
        column_batch,
        row_batch,
    ):
        width = activations.shape[1]
        zero_shift = (
            1 << (self.shape.activation_bits - 1)
            if self.shape.activation_mode == "min-offset"
            else None
        )
        for column in range(0, self.shape.outputs, column_batch):
            columns = slice(column, column + column_batch)
            weights = self._integer_weights(group, width, columns)
            weights = (
                weights.to(torch.int32)
                if activations.dtype == torch.int32
                else _widen_integer_tile_weights(weights, activations)
            ).contiguous()
            sums = (
                self._dense_weight_sums(group, width, columns, weights)
                if zero_points is not None
                else None
            )
            weight_scales = self.scales[columns, group]
            for row in range(0, activations.shape[0], row_batch):
                batch = slice(row, row + row_batch)
                dot = integer_mm(activations[batch], weights)
                zeros = (
                    zero_points[batch]
                    if zero_points is not None and zero_shift is None
                    else None
                )
                offsets = minimums[batch] if minimums is not None else None
                output[batch, columns].add_(
                    _rescale_products(
                        dot,
                        activation_scales[batch],
                        weight_scales,
                        zeros,
                        sums,
                        offsets,
                        zero_shift=zero_shift,
                    )
                )

    def _accumulate_sparse_group(
        self, output, activations, activation_scales, zero_points, minimums, group
    ):
        geometry = self.shape
        codes_per_group = geometry.codes_per_group
        row_batch = min(
            activations.shape[0], 32, _SPARSE_TILE_ELEMENTS // codes_per_group
        )
        column_batch = _SPARSE_TILE_ELEMENTS // (row_batch * codes_per_group)
        zero_shift = (
            1 << (geometry.activation_bits - 1)
            if geometry.activation_mode == "min-offset"
            else None
        )
        for column in range(0, geometry.outputs, column_batch):
            columns = slice(column, column + column_batch)
            weights, sums, positions = self._sparse_group_weights(
                group, columns, zero_points is not None
            )
            for row in range(0, activations.shape[0], row_batch):
                batch = slice(row, row + row_batch)
                gathered = activations[batch].index_select(1, positions)
                gathered = gathered.reshape(-1, weights.shape[0], codes_per_group).to(
                    torch.int32
                )
                dot = (gathered * weights).sum(dim=-1, dtype=torch.int32)
                zeros = (
                    zero_points[batch]
                    if zero_points is not None and zero_shift is None
                    else None
                )
                offsets = minimums[batch] if minimums is not None else None
                output[batch, columns].add_(
                    _rescale_products(
                        dot,
                        activation_scales[batch],
                        self.scales[columns, group],
                        zeros,
                        sums,
                        offsets,
                        zero_shift=zero_shift,
                    )
                )

    def _finish_output(self, output, input_shape, residual_fp64, *, fused=False):
        buffers = self._buffers
        if not fused:
            if residual_fp64 is not None:
                output.add_(
                    F.linear(residual_fp64, buffers["residual_weight"].double())
                )
            if buffers["bias"] is not None:
                output.add_(buffers["bias"])
        if output.dtype != torch.float32:
            output = output.float()
        if len(input_shape) == 2:
            return output
        return output.reshape(*input_shape[:-1], self.shape.outputs)

    def _execution_device(self, *, validate_cpu=False):
        buffers = self._buffers
        device = buffers["codes"].device
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("PackedProjection supports CPU and NVIDIA CUDA devices")
        if device.type == "cuda":
            self._validate_layout(
                buffers["codes"],
                buffers["scales"],
                buffers["residual_columns"],
                buffers["residual_weight"],
                buffers["bias"],
                masks=buffers["masks"],
                device=device,
            )
        elif validate_cpu:
            tensors = (
                buffers["codes"],
                buffers["scales"],
                buffers["residual_columns"],
                buffers["residual_weight"],
                buffers["bias"],
                buffers["masks"],
            )
            state = tuple(
                None
                if tensor is None
                else (
                    id(tensor),
                    tensor.shape,
                    tensor.dtype,
                    tensor.device,
                    tensor.layout,
                    tensor.is_nested,
                )
                for tensor in tensors
            )
            cached = self.__dict__.get("_validated_layout_cache")
            if cached is None or cached[0] != state:
                self._validate_layout(
                    buffers["codes"],
                    buffers["scales"],
                    buffers["residual_columns"],
                    buffers["residual_weight"],
                    buffers["bias"],
                    masks=buffers["masks"],
                    device=device,
                )
                self.__dict__["_validated_layout_cache"] = (state, tensors)
        return device

    def _activation_rows(self, activations, device):
        geometry = self.shape
        activations = _float_tensor(activations, "Activations", device=device)
        shape = activations.shape
        if activations.ndim == 0 or shape[-1] != geometry.inputs:
            raise ValueError(
                f"Activations must have a trailing width of {geometry.inputs}"
            )
        rows = (
            activations
            if activations.ndim == 2
            else activations.reshape(-1, geometry.inputs)
        )
        return rows, shape

    def _quantization_inputs(self, rows):
        columns = self._buffers["residual_columns"]
        if self.shape.activation_mode == "min-offset":
            cached = self.__dict__.get("_included_cache")
            if not columns.numel():
                columns_key = ()
                if (
                    cached is not None
                    and cached[0] == self.shape.inputs
                    and cached[1] == rows.device
                    and cached[2] == columns_key
                ):
                    return rows, cached[3]
                included = torch.ones(
                    self.shape.inputs, dtype=torch.bool, device=rows.device
                )
            else:
                columns_key = tuple(columns.tolist())
                if (
                    cached is not None
                    and cached[0] == self.shape.inputs
                    and cached[1] == rows.device
                    and cached[2] == columns_key
                ):
                    return rows, cached[3]
                included = torch.ones(
                    self.shape.inputs, dtype=torch.bool, device=rows.device
                )
                included.index_fill_(0, columns, False)
            try:
                array = _cpu._read_buffer(included)
            except _cpu._DLPACK_EXPORT_ERRORS:
                array = None
            self.__dict__["_included_cache"] = (
                self.shape.inputs,
                rows.device,
                columns_key,
                included,
                array,
            )
            return rows, included
        if columns.numel():
            rows = rows.clone()
            rows.index_fill_(1, columns, 0.0)
        return rows, None

    def _raw_quantization_inputs(self, rows):
        geometry = self.shape
        columns = self._buffers["residual_columns"]
        if (
            rows.numel() >= 131072
            and rows.shape[0] >= 8
            and type(self) is PackedProjection
            and geometry.groups * geometry.stored_width
            <= _CPU_ACTIVATION_TILE_ELEMENTS
        ):
            included = native_residual_mask(rows, geometry, columns)
            if included is not None:
                return rows, included
        return self._quantization_inputs(rows)

    def _prepared_layout(self, device):
        geometry = self.shape
        columns_buffer = self._buffers["residual_columns"]
        cached = self.__dict__.get("_prepared_layout_cache")
        if not columns_buffer.numel():
            columns = ()
            if cached is not None and cached[0] == device and cached[1] == columns:
                return cached[2]
            layout = _ActivationLayout(
                device,
                geometry.inputs,
                geometry.group_size,
                geometry.activation_bits,
                geometry.activation_mode,
                geometry.activation_dtype,
                columns,
            )
            self.__dict__["_prepared_layout_cache"] = (device, columns, layout)
            return layout
        columns = tuple(columns_buffer.tolist())
        if cached is not None and cached[0] == device and cached[1] == columns:
            return cached[2]
        if columns and (
            columns[0] < 0
            or columns[-1] >= geometry.inputs
            or any(left >= right for left, right in zip(columns, columns[1:]))
        ):
            raise ValueError("Residual columns must be sorted unique input indices")
        layout = _ActivationLayout(
            device,
            geometry.inputs,
            geometry.group_size,
            geometry.activation_bits,
            geometry.activation_mode,
            geometry.activation_dtype,
            columns,
        )
        self.__dict__["_prepared_layout_cache"] = (device, columns, layout)
        return layout

    @torch.no_grad()
    def prepare_activations(self, activations, *, cuda_quantize=False):
        """Quantize inputs once for projections with the same activation layout."""
        if not isinstance(cuda_quantize, bool):
            raise TypeError("cuda_quantize must be a boolean")
        device = self._execution_device(validate_cpu=True)
        layout = self._prepared_layout(device)
        cache_enabled = (
            type(activations) is torch.Tensor
            and device.type == "cpu"
            and not cuda_quantize
        )
        version = None
        cache_context = None
        if cache_enabled:
            try:
                version = activations._version
            except RuntimeError:
                cache_enabled = False
        if cache_enabled:
            cache_context = (
                _cpu._NATIVE_QUANTIZE,
                _cpu._NATIVE_MIN_OFFSET,
                _cpu._NATIVE_A4_BYTES,
                _cpu._NATIVE_MAX_ZEROED_COLUMNS,
                _cpu._NATIVE_MAX_ZEROED_GROUP_WIDTH,
                tuple(_cpu._NATIVE_ROWS.items()),
                tuple(_cpu._NATIVE_SPARSE_ROWS.items()),
            )
            cached = self.__dict__.get("_prepared_cache")
            if cached is not None:
                (
                    tensor_ref,
                    cached_version,
                    data_ptr,
                    shape,
                    stride,
                    dtype,
                    tensor_device,
                    cached_layout,
                    cached_context,
                    input_shape,
                    groups,
                    residual,
                    native_groups,
                ) = cached
                if (
                    tensor_ref() is activations
                    and cached_version == version
                    and data_ptr == activations.data_ptr()
                    and shape == activations.shape
                    and stride == activations.stride()
                    and dtype is activations.dtype
                    and tensor_device == activations.device
                    and cached_layout == layout
                    and cached_context == cache_context
                ):
                    return PreparedActivations._create(
                        layout, input_shape, groups, residual, native_groups
                    )
        source_rows, input_shape = self._activation_rows(activations, device)
        if device.type == "cuda":
            _require_finite_float(source_rows, "Activations")
        groups = None
        native_arrays = None
        if (
            type(self) is PackedProjection
            and source_rows.shape[0] >= 8
            and source_rows.numel() >= 32768
        ):
            included = native_residual_mask(
                source_rows, self.shape, self.residual_columns
            )
            if included is not None:
                native_arrays = native_activation_groups(
                    source_rows, self.shape, included, arrays=True
                )
                if native_arrays is not None:
                    groups = tuple(
                        None if array is None else torch.from_numpy(array)
                        for array in native_arrays
                    )
        if groups is None:
            rows, included = self._quantization_inputs(source_rows)
            groups = _packed_activation_groups(
                rows,
                self.shape,
                included,
                cuda_quantize=cuda_quantize,
                native_arrays=device.type == "cpu",
            )
            if device.type == "cpu":
                groups, native_arrays = groups
        residual = None
        if layout.residual_columns:
            residual = source_rows.index_select(1, self.residual_columns)
        native_groups = None
        if device.type == "cpu":
            if native_arrays is not None:
                native_groups = native_arrays
            elif _cpu._NATIVE_ROWS or _cpu._NATIVE_SPARSE_ROWS:
                try:
                    native_groups = tuple(
                        None if group is None else _cpu._read_buffer(group)
                        for group in groups
                    )
                except _cpu._DLPACK_EXPORT_ERRORS:
                    native_groups = None
        prepared = PreparedActivations._create(
            layout, input_shape, groups, residual, native_groups
        )
        if cache_enabled:
            self.__dict__["_prepared_cache"] = (
                weakref.ref(activations),
                version,
                activations.data_ptr(),
                activations.shape,
                activations.stride(),
                activations.dtype,
                activations.device,
                layout,
                cache_context,
                input_shape,
                groups,
                residual,
                native_groups,
            )
        return prepared

    @torch.no_grad()
    def forward(
        self,
        activations=None,
        *,
        input=None,
        x=None,
        fuse_cuda_epilogue=False,
        cuda_tiled=False,
        cuda_mma=False,
        cuda_quantize=False,
    ):
        if not isinstance(fuse_cuda_epilogue, bool):
            raise TypeError("fuse_cuda_epilogue must be a boolean")
        if not isinstance(cuda_tiled, bool):
            raise TypeError("cuda_tiled must be a boolean")
        if not isinstance(cuda_mma, bool):
            raise TypeError("cuda_mma must be a boolean")
        if not isinstance(cuda_quantize, bool):
            raise TypeError("cuda_quantize must be a boolean")
        if input is not None or x is not None:
            if activations is not None or (input is not None and x is not None):
                raise TypeError("Pass activations through a single argument")
            activations = input if input is not None else x
        buffers = self._buffers
        geometry = self.shape
        prepared = isinstance(activations, PreparedActivations)
        device = self._execution_device()
        residual_columns_buffer = buffers["residual_columns"]
        residual_count = residual_columns_buffer.numel()
        fused = (
            fuse_cuda_epilogue
            and device.type == "cuda"
            and residual_count <= MAX_FUSED_RESIDUALS
            and (residual_count != 0 or buffers["bias"] is not None)
        )
        fused_residual = fused and residual_count != 0
        if prepared:
            if activations.device != device:
                raise ValueError(
                    "Prepared activations must be on the projection device"
                )
            if activations._layout != self._prepared_layout(device):
                raise ValueError(
                    "Prepared activation layout does not match this projection"
                )
            activations._wait_for_producer()
            input_shape = activations.shape
            prepared_groups = activations._groups
            native_groups = activations._native_groups
            residual_input = activations._residual
            residual_source = residual_input if fused_residual else None
            residual_columns = None
            rows, included = None, None
        else:
            if device.type == "cuda":
                self._validate_residual_columns(residual_columns_buffer)
            source_rows, input_shape = self._activation_rows(activations, device)
            if device.type == "cuda":
                _require_finite_float(source_rows, "Activations")
            if residual_count or geometry.activation_mode == "min-offset":
                rows, included = self._raw_quantization_inputs(source_rows)
            else:
                rows, included = source_rows, None
            prepared_groups = None
            native_groups = None
            residual_input = None
            if residual_count and not fused_residual:
                residual_input = source_rows.index_select(1, residual_columns_buffer)
            residual_source = source_rows if fused_residual else None
            residual_columns = residual_columns_buffer if fused_residual else None
        if device.type == "cuda":
            groups = prepared_groups
            if groups is None:
                groups = _packed_activation_groups(
                    rows, geometry, included, cuda_quantize=cuda_quantize
                )
            codes, scales, zero_points, minimums = groups
            output = _cuda_grouped_projection(
                codes,
                scales,
                buffers["codes"].contiguous(),
                buffers["scales"].contiguous(),
                geometry.bits,
                activation_bits=geometry.activation_bits,
                activation_width=geometry.stored_width,
                masks=buffers["masks"],
                zero_points=zero_points,
                minimums=minimums,
                residual_source=residual_source,
                residual_columns=residual_columns,
                residual_weight=(
                    buffers["residual_weight"] if fused_residual else None
                ),
                bias=buffers["bias"] if fused else None,
                tiled=cuda_tiled,
                mma=cuda_mma,
            )
        else:
            output = None
            raw_mode = geometry.activation_mode
            if raw_mode == "min-offset":
                raw_available = (
                    _cpu._NATIVE_RAW_MIN_OFFSET is not None
                    and _cpu._NATIVE_MIN_OFFSET is not None
                    and included is not None
                )
            else:
                raw_available = (
                    raw_mode in ("symmetric", "affine")
                    and _cpu._NATIVE_QUANTIZE is not None
                    and (included is None or _cpu._NATIVE_RAW_RESIDUAL)
                )
            if not prepared and type(self) is PackedProjection and raw_available:
                row_count = rows.shape[0]
                if row_count:
                    limit = _cpu.native_row_limit((self,))
                    elements = geometry.groups * geometry.stored_width
                    if (
                        limit > 0
                        and row_count <= limit
                        and elements <= _CPU_ACTIVATION_TILE_ELEMENTS
                        and row_count
                        <= _CPU_ACTIVATION_TILE_ELEMENTS // elements
                        and not (
                            row_count > 16
                            and geometry.groups == 1
                            and geometry.stored_width < 16
                            and geometry.outputs > 32
                        )
                    ):
                        output = _cpu.native_raw_rows(
                            self,
                            rows,
                            float_output=(
                                buffers["bias"] is None and residual_count == 0
                            ),
                            included=included,
                        )
            if output is None:
                (output,) = _cpu_group_products(
                    (self,), rows, included, prepared_groups, native_groups
                )
        residual_fp64 = (
            residual_input.double()
            if residual_input is not None and not fused
            else None
        )
        return self._finish_output(output, input_shape, residual_fp64, fused=fused)


@torch.no_grad()
def run_projections(
    projections,
    activations,
    *,
    fuse_cuda_epilogue=False,
    cuda_tiled=False,
    cuda_mma=False,
    cuda_quantize=False,
):
    """Run a named mapping of compatible packed projections on one input.

    Results follow the input mapping's order. CPU execution shares activation
    groups and joins eligible dense products within bounded weight and dot tiles.
    CPU calls validate activation-layout compatibility and defer packed-buffer
    validation to kernel execution; prepare_activations validates packed CPU
    layouts when a snapshot is created. CUDA validates every packed layout
    before execution and shares one prepared input between individual launches.
    """
    if not isinstance(projections, Mapping) or not projections:
        raise ValueError(
            "Expected a nonempty mapping of named PackedProjection operators"
        )
    if not isinstance(fuse_cuda_epilogue, bool):
        raise TypeError("fuse_cuda_epilogue must be a boolean")
    if not isinstance(cuda_tiled, bool):
        raise TypeError("cuda_tiled must be a boolean")
    if not isinstance(cuda_mma, bool):
        raise TypeError("cuda_mma must be a boolean")
    if not isinstance(cuda_quantize, bool):
        raise TypeError("cuda_quantize must be a boolean")

    entries = tuple(projections.items())
    prepared = isinstance(activations, PreparedActivations)
    layout = activations._layout if prepared else None
    for name, layer in entries:
        if not isinstance(name, str) or not name:
            raise ValueError("Projection names must be nonempty strings")
        if not isinstance(layer, PackedProjection):
            raise TypeError(f"Projection {name!r} must be a PackedProjection")
        try:
            device = layer._execution_device()
            if layout is not None and device != layout.device:
                raise ValueError(
                    "Prepared activations must be on the projection device"
                )
            layer_layout = layer._prepared_layout(device)
            if layout is None:
                layout = layer_layout
            elif layer_layout != layout:
                raise ValueError(
                    "Prepared activation layout does not match this projection"
                )
        except ValueError as error:
            raise ValueError(f"Projection {name!r}: {error}") from error

    first = entries[0][1]
    if layout.device.type == "cuda":
        prepare_options = {"cuda_quantize": True} if cuda_quantize else {}
        snapshot = (
            activations
            if prepared
            else first.prepare_activations(activations, **prepare_options)
        )
        launch = {"fuse_cuda_epilogue": fuse_cuda_epilogue}
        if cuda_tiled:
            launch["cuda_tiled"] = True
        if cuda_mma:
            launch["cuda_mma"] = True
        return {name: layer(snapshot, **launch) for name, layer in entries}

    if prepared:
        input_shape = activations.shape
        groups, residual = activations._groups, activations._residual
        native_groups = activations._native_groups
        rows, included = None, None
    else:
        source, input_shape = first._activation_rows(activations, layout.device)
        rows, included = first._raw_quantization_inputs(source)
        groups = None
        native_groups = None
        residual = (
            source.index_select(1, first.residual_columns)
            if layout.residual_columns
            else None
        )
    residual_fp64 = residual.double() if residual is not None else None
    layers = tuple(layer for _, layer in entries)
    outputs = _cpu_group_products(layers, rows, included, groups, native_groups)
    return {
        name: layer._finish_output(output, input_shape, residual_fp64)
        for (name, layer), output in zip(entries, outputs, strict=True)
    }
