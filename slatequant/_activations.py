"""Dynamic minimum-offset activation quantization."""

import numpy as np
import torch

MIN_OFFSET_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def min_offset_codes(values, included, bits, precision, *, return_zeros=True):
    """Quantize eligible lanes with low-precision metadata and real offsets."""
    dtype = MIN_OFFSET_DTYPES[precision]
    limit = (1 << bits) - 1
    shift = 1 << (bits - 1)
    if included is None or bool(included.all()):
        source = values.to(dtype)
        lower = source.amin(dim=-1, keepdim=True)
        upper = source.amax(dim=-1, keepdim=True)
        minimum = lower.float()
        maximum = upper.float()
        # The extrema calculation widens to FP32 before rounding the step back.
        width = maximum - minimum
        width.div_(limit)
        width.clamp_min_(1e-6)
        scales = width.to(dtype).float()
        difference = source.float()
        difference.sub_(minimum)
        difference = difference.to(dtype)
        quotient = difference.float()
        quotient.div_(scales)
        quotient = quotient.to(dtype).float()
        # Narrowed finite values can still overflow the step or quotient.
        if (
            scales.device.type == "cpu"
            and quotient.device.type == "cpu"
        ):
            finite = np.isfinite(scales.detach().numpy()).all() and np.isfinite(
                quotient.detach().numpy()
            ).all()
        else:
            finite = (
                torch.isfinite(scales).all()
                & torch.isfinite(quotient).all()
            )
        if not finite:
            raise ValueError(
                f"Min-offset activations must stay finite in {precision}"
            )
        codes = quotient.round_().clamp_(0, limit).add_(-shift).to(torch.int8)
        zeros = (
            torch.full_like(scales, -shift, dtype=torch.int32)
            if return_zeros
            else None
        )
        return codes, scales, zeros, minimum
    excluded = ~included
    source = values.masked_fill(excluded, 0).to(dtype)
    empty = ~included.any(dim=-1, keepdim=True)
    lower = source.masked_fill(excluded, torch.inf).amin(dim=-1, keepdim=True)
    upper = source.masked_fill(excluded, -torch.inf).amax(dim=-1, keepdim=True)
    minimum = lower.masked_fill(empty, 0).float()
    maximum = upper.masked_fill(empty, 0).float()
    # The extrema calculation widens to FP32 before rounding the step back.
    scales = ((maximum - minimum) / limit).clamp_min(1e-6).to(dtype).float()
    difference = (source.float() - minimum).masked_fill(excluded, 0).to(dtype)
    quotient = (difference.float() / scales).to(dtype).float()
    finite = (
        torch.isfinite(source).all()
        & torch.isfinite(scales).all()
        & torch.isfinite(quotient).all()
    )
    if not finite:
        raise ValueError(f"Min-offset activations must stay finite in {precision}")
    codes = (quotient.round().clamp(0, limit) - shift).to(torch.int8)
    zeros = (
        torch.full_like(scales, -shift, dtype=torch.int32)
        if return_zeros
        else None
    )
    return codes, scales, zeros, minimum
