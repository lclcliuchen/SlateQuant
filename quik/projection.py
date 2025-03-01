"""Symmetric group quantization and packed CPU and CUDA projections."""

from dataclasses import dataclass
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn import functional as F

from ._cuda import grouped_projection as _cuda_grouped_projection

_CPU = torch.device("cpu")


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

    def __post_init__(self):
        for field in ("inputs", "outputs", "bits", "group_size"):
            object.__setattr__(self, field, _integer(getattr(self, field), field))
        if min(self.inputs, self.outputs) < 1:
            raise ValueError("Projection widths must be positive")
        if self.bits not in (4, 8):
            raise ValueError("Weight precision must be 4 or 8 bits")
        # 131072 * 127**2 fits into a signed 32-bit accumulator.
        if not 1 <= self.group_size <= 131072:
            raise ValueError("Group size must be between 1 and 131072")

    @property
    def groups(self):
        return (self.inputs + self.group_size - 1) // self.group_size

    @property
    def packed_width(self):
        return (self.stored_width + 1) // 2 if self.bits == 4 else self.stored_width

    @property
    def stored_width(self):
        return min(self.inputs, self.group_size)

    @property
    def code_shape(self):
        return self.outputs, self.groups, self.packed_width

    def span(self, group):
        start = group * self.group_size
        return slice(start, min(start + self.group_size, self.inputs))


def _dense_tensor(tensor, name, device):
    if (not torch.is_tensor(tensor) or torch.nn.parameter.is_lazy(tensor)
            or tensor.device != device or tensor.layout != torch.strided or tensor.is_nested):
        label = "CPU" if device.type == "cpu" else str(device)
        raise ValueError(f"{name} must be a materialized dense {label} tensor")
    return tensor


def _finite_float(tensor, name, *, device=_CPU):
    tensor = _dense_tensor(tensor, name, device)
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be a real floating-point tensor")
    tensor = tensor.detach().to(torch.float32)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite in float32")
    return tensor


def _signed_codes(codes, bits):
    if bits == 8:
        return codes.contiguous().view(torch.int8)
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2).to(torch.int8)
    return torch.where(nibbles < 8, nibbles, nibbles - 16)


def _pack_codes(signed, bits):
    if bits == 8:
        return signed.contiguous().view(torch.uint8)
    if signed.shape[-1] % 2:
        signed = F.pad(signed, (0, 1))
    return ((signed[..., ::2] & 15) | ((signed[..., 1::2] & 15) << 4)).to(torch.uint8)


def _row_quantize(values, limit, clip=1.0):
    peak = values.abs().amax(dim=-1, keepdim=True)
    threshold = peak if clip == 1.0 else peak * clip
    # Keep zero rows canonical and avoid a zero scale for subnormal inputs.
    minimum = torch.finfo(torch.float32).tiny
    scales = torch.where(peak == 0, 1.0, (threshold / limit).clamp_min(minimum))
    codes = torch.round(values / scales).clamp(-limit, limit).to(torch.int8)
    return codes, scales


def _grouped_activation_codes(rows, geometry):
    width = geometry.stored_width
    padding = geometry.groups * width - geometry.inputs
    grouped = F.pad(rows, (0, padding)) if padding else rows
    grouped = grouped.reshape(rows.shape[0], geometry.groups, width)
    codes, scales = _row_quantize(grouped, 127)
    return codes.contiguous(), scales.squeeze(-1).contiguous()


def _matching_input_rows(weight, inputs, label):
    activation = _finite_float(inputs, f"{label} activations")
    if weight.ndim != 2 or min(weight.shape) < 1:
        raise ValueError("Weight must have shape [outputs, inputs] with positive widths")
    if activation.ndim == 0 or activation.shape[-1] != weight.shape[-1] or activation.numel() == 0:
        raise ValueError(f"{label} must include at least one nonempty row matching the weight input width")
    return activation.reshape(-1, weight.shape[-1])


@torch.no_grad()
def rank_residual_columns(weight, calibration, count):
    """Select input features by the product of peak activation and peak weight."""
    count = _integer(count, "Residual column count")
    weight = _finite_float(weight, "Weight")
    rows = _matching_input_rows(weight, calibration, "Calibration")
    if not 0 <= count <= weight.shape[-1]:
        raise ValueError("Residual column count must fit the input width")
    scores = rows.abs().amax(0).double()
    scores *= weight.abs().amax(0)
    selected = scores.argsort(descending=True, stable=True)[:count]
    return tuple(sorted(selected.tolist()))


class PackedProjection(nn.Module):
    """Inference-only operator with packed weights and dynamic INT8 activations."""

    def __init__(self, shape, codes, scales, residual_columns, residual_weight, bias=None):
        super().__init__()
        if not isinstance(shape, ProjectionShape):
            raise TypeError("shape must be a ProjectionShape")
        self.shape = shape
        self._validate(codes, scales, residual_columns, residual_weight, bias)
        self.register_buffer("codes", codes.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        self.register_buffer("residual_columns", residual_columns.detach().contiguous())
        self.register_buffer("residual_weight", residual_weight.detach().contiguous())
        self.register_buffer("bias", bias.detach().contiguous() if bias is not None else None)

    def _validate_layout(self, codes, scales, residual_columns, residual_weight, bias, *, device):
        geometry = self.shape
        for name, tensor, dtype, expected in (
            ("Codes", codes, torch.uint8, geometry.code_shape),
            ("Scales", scales, torch.float32, (geometry.outputs, geometry.groups)),
            ("Residual columns", residual_columns, torch.int64, None),
            ("Residual weight", residual_weight, torch.float32, None),
        ):
            _dense_tensor(tensor, name, device)
            if tensor.dtype != dtype or (expected is not None and tensor.shape != expected):
                raise ValueError(f"{name} has an invalid dtype or shape")

        if residual_columns.ndim != 1:
            raise ValueError("Residual columns must be a one-dimensional index list")
        if residual_weight.shape != (geometry.outputs, residual_columns.numel()):
            raise ValueError("Residual weight must have one finite column per residual input")
        if bias is not None:
            _dense_tensor(bias, "Bias", device)
            if bias.dtype != torch.float32 or bias.shape != (geometry.outputs,):
                raise ValueError("Bias must contain one finite float32 value per output")

    def _validate_residual_columns(self, columns):
        if columns.numel() and (
            (columns[0] < 0) | (columns[-1] >= self.shape.inputs)
            | (columns[1:] <= columns[:-1]).any()
        ):
            raise ValueError("Residual columns must be sorted unique input indices")

    def _validate(self, codes, scales, residual_columns, residual_weight, bias):
        geometry = self.shape
        self._validate_layout(codes, scales, residual_columns, residual_weight, bias, device=_CPU)
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Weight scales must be finite and positive")
        self._validate_residual_columns(residual_columns)
        if not torch.isfinite(residual_weight).all():
            raise ValueError("Residual weight must have one finite column per residual input")
        if bias is not None and not torch.isfinite(bias).all():
            raise ValueError("Bias must contain one finite float32 value per output")

        reserved_code = -(1 << (geometry.bits - 1))
        for group in range(geometry.groups):
            span = geometry.span(group)
            signed = _signed_codes(codes[:, group], geometry.bits)
            columns = residual_columns[(residual_columns >= span.start) & (residual_columns < span.stop)]
            if (signed == reserved_code).any():
                raise ValueError("Packed weights contain a reserved code")
            if signed[:, span.stop - span.start:].any():
                raise ValueError("Packed weight padding must be zero")
            if columns.numel() and signed[:, columns - span.start].any():
                raise ValueError("Residual inputs must be zero in the packed weight")

    @classmethod
    @torch.no_grad()
    def from_weight(cls, weight, *, bits=4, group_size=128, residual_columns=(), bias=None,
                    weight_clip=1.0):
        """Fit a packed projection using one symmetric scale per output and group."""
        source = _finite_float(weight, "Weight")
        if source.ndim != 2:
            raise ValueError("Weight must have shape [outputs, inputs]")
        shape = ProjectionShape(source.shape[1], source.shape[0], bits, group_size)
        if isinstance(weight_clip, bool) or not isinstance(weight_clip, Real) or not 0 < weight_clip <= 1:
            raise ValueError("Weight clip must be a real number in (0, 1]")
        weight_clip = float(weight_clip)
        if weight_clip == 0:
            raise ValueError("Weight clip is too small to represent")
        selected = sorted(_integer(index, "Residual column") for index in residual_columns)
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
        max_code = (1 << (shape.bits - 1)) - 1
        for group in range(shape.groups):
            weights = source[:, shape.span(group)]
            integer, scale = _row_quantize(weights, max_code, weight_clip)
            integer = F.pad(integer, (0, shape.stored_width - weights.shape[1]))
            packed[:, group].copy_(_pack_codes(integer, shape.bits))
            scales[:, group].copy_(scale.squeeze(1))
        return cls(shape, packed, scales, indices, residual, bias)

    @classmethod
    def from_linear(cls, module, **options):
        """Replace a CPU nn.Linear without keeping its dense weight."""
        if not isinstance(module, nn.Linear):
            raise TypeError("Expected a torch.nn.Linear module")
        return cls.from_weight(module.weight, bias=module.bias, **options)

    def _integer_weights(self, group, width):
        return _signed_codes(self.codes[:, group], self.shape.bits)[:, :width]

    @torch.no_grad()
    def dequantized_weight(self):
        """Reconstruct the weight as float32 on the packed tensors' device."""
        geometry = self.shape
        weight = torch.empty((geometry.outputs, geometry.inputs), dtype=torch.float32,
                             device=self.codes.device)
        for group in range(geometry.groups):
            span = geometry.span(group)
            weight[:, span] = self._integer_weights(group, span.stop - span.start) * self.scales[:, group, None]
        if self.residual_columns.numel():
            weight[:, self.residual_columns] = self.residual_weight
        return weight

    def _cpu_group_products(self, rows):
        geometry = self.shape
        output = torch.zeros((rows.shape[0], geometry.outputs), dtype=torch.float64, device=rows.device)
        for group in range(geometry.groups):
            group_input = rows[:, geometry.span(group)]
            activation_codes, activation_scales = _row_quantize(group_input, 127)
            weight_codes = self._integer_weights(group, group_input.shape[1])
            dot = activation_codes.to(torch.int32) @ weight_codes.to(torch.int32).T
            # Widen before rescaling to avoid invalid intermediate products
            # when one operand is large and the other is small.
            output.add_(dot.to(torch.float64) * activation_scales * self.scales[:, group])
        return output

    @torch.no_grad()
    def forward(self, activations):
        geometry = self.shape
        device = self.codes.device
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("PackedProjection supports CPU and NVIDIA CUDA devices")
        if device.type == "cuda":
            self._validate_layout(self.codes, self.scales, self.residual_columns,
                                  self.residual_weight, self.bias, device=device)
            self._validate_residual_columns(self.residual_columns)
        activations = _finite_float(activations, "Activations", device=device)
        if activations.ndim == 0 or activations.shape[-1] != geometry.inputs:
            raise ValueError(f"Activations must have a trailing width of {geometry.inputs}")
        rows = activations.reshape(-1, geometry.inputs)
        residual_input = None
        if self.residual_columns.numel():
            residual_input = rows.index_select(1, self.residual_columns)
            rows = rows.clone()
            rows.index_fill_(1, self.residual_columns, 0.0)
        if device.type == "cuda":
            codes, scales = _grouped_activation_codes(rows, geometry)
            output = _cuda_grouped_projection(codes, scales, self.codes.contiguous(),
                                              self.scales.contiguous(), geometry.bits)
        else:
            output = self._cpu_group_products(rows)
        if residual_input is not None:
            output.add_(F.linear(residual_input.double(), self.residual_weight.double()))
        if self.bias is not None:
            output.add_(self.bias)
        return output.float().reshape(*activations.shape[:-1], geometry.outputs)
