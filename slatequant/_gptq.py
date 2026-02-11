"""Blockwise Hessian error feedback on an existing dense packed weight lattice."""

from numbers import Real

import torch

from ._packing import pack_codes, signed_codes
from .projection import PackedProjection, _integer

_DEFAULT_BLOCK_SIZE = 128
_DEFAULT_DAMPING = 0.01
_MAX_BLOCK_SIZE = 512
_MAX_SAMPLE_CHUNK = 1024


def _weight_method_options(method, block_size, damping, sparsity):
    if method not in ("clip", "gptq", "sparsegpt"):
        raise ValueError("Weight method must be 'clip', 'gptq', or 'sparsegpt'")
    block_size = _integer(block_size, "GPTQ block size")
    if not 1 <= block_size <= _MAX_BLOCK_SIZE:
        raise ValueError(f"GPTQ block size must be between 1 and {_MAX_BLOCK_SIZE}")
    if (
        isinstance(damping, bool)
        or not isinstance(damping, Real)
        or not 0 < damping <= 1
    ):
        raise ValueError("GPTQ damping must be a real number in (0, 1]")
    damping = float(damping)
    if damping == 0:
        raise ValueError("GPTQ damping is too small to represent")
    if method == "gptq" and sparsity != "dense":
        raise ValueError(
            "GPTQ weight fitting requires dense weights; use sparsegpt or clipping for 2:4"
        )
    if method == "sparsegpt":
        if sparsity != "2:4":
            raise ValueError("SparseGPT weight fitting requires 2:4 weights")
        if block_size % 4:
            raise ValueError("SparseGPT block size must be a multiple of four")
    if method == "clip" and (
        block_size != _DEFAULT_BLOCK_SIZE or damping != _DEFAULT_DAMPING
    ):
        raise ValueError("GPTQ options require the 'gptq' or 'sparsegpt' weight method")
    return block_size, damping


def _second_moment(samples, columns, batch_rows):
    width = len(columns)
    moment = torch.zeros((width, width), dtype=torch.float64, device=samples.device)
    for start in range(0, len(samples), batch_rows):
        batch = samples[start : start + batch_rows].index_select(1, columns).double()
        moment.addmm_(batch.T, batch, alpha=1 / len(samples))
    return moment


def _inverse_factor(moment, damping):
    # A common scaling of the Hessian cancels in the feedback ratios.
    normalized = moment / moment.diagonal().mean()
    normalized.diagonal().add_(damping)
    lower, info = torch.linalg.cholesky_ex(normalized)
    if info.item():
        raise ValueError(
            "Damped GPTQ Hessian is not positive definite; increase damping"
        )
    try:
        inverse = torch.cholesky_inverse(lower)
    except RuntimeError as error:
        raise ValueError(
            "Damped GPTQ Hessian inversion failed; increase damping"
        ) from error
    upper, info = torch.linalg.cholesky_ex(inverse, upper=True)
    if info.item() or not torch.isfinite(upper).all():
        raise ValueError("GPTQ inverse factor is unstable; increase damping")
    return upper


def _feedback_column(updated, scale, inverse_factor, limit, column, keep=None):
    value = updated[column]
    code = (value / scale).round().clamp(-limit, limit)
    if keep is not None:
        code.masked_fill_(~keep, 0)
    if column + 1 < updated.shape[0]:
        correction = (value - code * scale) / inverse_factor[column, column]
        updated[column + 1 :].sub_(
            correction * inverse_factor[column, column + 1 :, None]
        )
    return code.to(torch.int8)


def _fit_block(source, steps, step_groups, inverse_factor, limit):
    # Each feature row and the remaining update are contiguous.
    updated = source.T.to(
        dtype=torch.float64, copy=True, memory_format=torch.contiguous_format
    )
    result = torch.empty_like(updated, dtype=torch.int8)
    width = updated.shape[0]
    for column, group in enumerate(step_groups):
        value = updated[column]
        scale = steps[group]
        code = (value / scale).round().clamp(-limit, limit)
        result[column] = code.to(torch.int8)
        if column + 1 < width:
            correction = (value - code * scale) / inverse_factor[column, column]
            updated[column + 1 :].addr_(
                inverse_factor[column, column + 1 :], correction, alpha=-1
            )
    if not torch.isfinite(updated).all():
        raise ValueError("GPTQ error feedback exceeded the finite arithmetic range")
    return result.T


def _gptq_projection(source, samples, lattice, *, block_size, damping, batch_rows):
    shape = lattice.shape
    columns = torch.arange(shape.inputs, dtype=torch.long, device=source.device)
    use_integer = torch.ones(shape.inputs, dtype=torch.bool, device=source.device)
    use_integer[lattice.residual_columns] = False
    active = columns[use_integer]
    if active.numel() < 2 or block_size == 1:
        return lattice
    signed = signed_codes(lattice.codes, shape.bits)[..., : shape.stored_width].clone(
        memory_format=torch.contiguous_format,
    )
    destination = signed.flatten(1)
    limit = (1 << (shape.bits - 1)) - 1
    sample_chunk = min(batch_rows, _MAX_SAMPLE_CHUNK)
    for block in active.split(block_size):
        moment = _second_moment(samples, block, sample_chunk)
        live = torch.nonzero(moment.diagonal() > 0).flatten()
        if live.numel() < 2:
            continue
        observed = block[live]
        try:
            factor = _inverse_factor(moment[live][:, live], damping)
            weights = source.index_select(1, observed)
            groups, step_groups = (observed // shape.group_size).unique_consecutive(
                return_inverse=True
            )
            steps = lattice.scales.T.index_select(0, groups).double()
            destination[:, observed] = _fit_block(
                weights, steps, step_groups.tolist(), factor, limit
            )
        except ValueError as error:
            raise ValueError(
                f"GPTQ block beginning at input {int(block[0])}: {error}"
            ) from error
    return PackedProjection(
        shape,
        pack_codes(signed, shape.bits),
        lattice.scales.clone(),
        lattice.residual_columns.clone(),
        lattice.residual_weight.clone(),
        lattice.bias.clone() if lattice.bias is not None else None,
    )
