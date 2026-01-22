"""Compensated pruning of physical 2:4 weight groups."""

import torch

from ._gptq import (
    _MAX_SAMPLE_CHUNK,
    _feedback_column,
    _inverse_factor,
    _second_moment,
)
from ._packing import _LANES, _nibbles, pack_codes, signed_codes
from .projection import PackedProjection

_LANE_PRIORITY = tuple(lanes + _LANES[15 ^ mask] for mask, lanes in enumerate(_LANES))


def _fit_sparse_block(
    source,
    lattice,
    packed_codes,
    masks,
    lane_priority,
    start,
    stop,
    observed,
    dormant,
    factor,
):
    shape = lattice.shape
    outputs = shape.outputs
    limit = (1 << (shape.bits - 1)) - 1
    working = source.index_select(1, observed).T.to(
        dtype=torch.float64, memory_format=torch.contiguous_format
    )
    column_offsets = {
        feature: offset for offset, feature in enumerate(observed.tolist())
    }
    inverse_diagonal = factor.diagonal()
    first_group = start // shape.group_size
    last_group = (stop - 1) // shape.group_size + 1
    steps = lattice.scales[:, first_group:last_group].T.to(
        dtype=torch.float64, memory_format=torch.contiguous_format
    )
    for feature in range(start, stop, 4):
        live_lanes = [lane for lane in range(4) if feature + lane in column_offsets]
        if not live_lanes:
            continue
        offsets = [column_offsets[feature + lane] for lane in live_lanes]
        group = feature // shape.group_size
        tile = (feature % shape.group_size) // 4
        # Each quartet is visited once, so its working mask still holds the baseline lanes.
        old_mask = masks[:, group, tile]
        priority = lane_priority[old_mask.long()]
        old = priority[:, :2]
        scores = working.new_full((outputs, 4), -1.0)
        salience = (working[offsets] / inverse_diagonal[offsets, None]).square().T
        if not torch.isfinite(salience).all():
            raise ValueError("SparseGPT salience exceeded the finite arithmetic range")
        scores[:, live_lanes] = salience
        for lane in range(4):
            if feature + lane in dormant:
                # Insufficient calibration data to change this lane's baseline status.
                preferred = ((old_mask >> lane) & 1) != 0
                scores[:, lane] = torch.where(preferred, torch.inf, -torch.inf)
        order = scores.gather(1, priority).argsort(dim=1, descending=True, stable=True)
        keep = priority.gather(1, order[:, :2]).sort(dim=1).values

        quartet = packed_codes.new_zeros((outputs, 4))
        quartet.scatter_(1, old, packed_codes[:, group, tile])
        scale = steps[group - first_group]
        for lane, column in zip(live_lanes, offsets):
            retained = (keep == lane).any(dim=1)
            quartet[:, lane] = _feedback_column(
                working, scale, factor, limit, column, retained
            )
        packed_codes[:, group, tile] = quartet.gather(1, keep)
        masks[:, group, tile] = ((1 << keep[:, 0]) | (1 << keep[:, 1])).to(torch.uint8)
    if not torch.isfinite(working).all():
        raise ValueError(
            "SparseGPT error feedback exceeded the finite arithmetic range"
        )


def _sparsegpt_projection(source, samples, lattice, *, block_size, damping, batch_rows):
    shape = lattice.shape
    columns = torch.arange(shape.inputs, dtype=torch.long, device=source.device)
    use_integer = torch.ones(shape.inputs, dtype=torch.bool, device=source.device)
    use_integer[lattice.residual_columns] = False
    codes = signed_codes(lattice.codes, shape.bits)
    if shape.bits == 8:
        codes = codes.clone()
    codes = codes.reshape(shape.outputs, shape.groups, shape.blocks, 2)
    masks = _nibbles(lattice.masks)[..., : shape.blocks].contiguous()
    lane_priority = torch.tensor(
        _LANE_PRIORITY, dtype=torch.int64, device=source.device
    )
    sample_chunk = min(batch_rows, _MAX_SAMPLE_CHUNK)
    for start in range(0, shape.inputs, block_size):
        stop = min(start + block_size, shape.inputs)
        active = columns[start:stop][use_integer[start:stop]]
        if not active.numel():
            continue
        moment = _second_moment(samples, active, sample_chunk)
        live = moment.diagonal() > 0
        observed = active[live]
        if not observed.numel():
            continue
        dormant = set(active[~live].tolist())
        try:
            factor = _inverse_factor(moment[live][:, live], damping)
            _fit_sparse_block(
                source,
                lattice,
                codes,
                masks,
                lane_priority,
                start,
                stop,
                observed,
                dormant,
                factor,
            )
        except ValueError as error:
            raise ValueError(
                f"SparseGPT block beginning at input {start}: {error}"
            ) from error
    return PackedProjection(
        shape,
        pack_codes(codes.flatten(-2), shape.bits),
        lattice.scales.clone(),
        lattice.residual_columns.clone(),
        lattice.residual_weight.clone(),
        lattice.bias.clone() if lattice.bias is not None else None,
        masks=pack_codes(masks, 4),
    )
