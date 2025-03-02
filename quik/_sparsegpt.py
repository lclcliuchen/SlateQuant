"""Compensated pruning of physical 2:4 weight groups."""

import torch

from ._gptq import (
    _MAX_SAMPLE_CHUNK,
    _feedback_column,
    _inverse_factor,
    _second_moment,
)
from ._packing import _nibbles, pack_codes, signed_codes, sparse_positions
from .projection import PackedProjection


def _select_lanes(scores, preferred):
    # Preserve the baseline lanes on exact ties, then favor the lower lane index.
    priority = preferred.to(torch.int8).argsort(dim=1, descending=True, stable=True)
    order = scores.gather(1, priority).argsort(dim=1, descending=True, stable=True)
    return priority.gather(1, order[:, :2]).sort(dim=1).values


def _fit_sparse_block(
    source,
    lattice,
    packed_codes,
    masks,
    baseline_lanes,
    start,
    stop,
    observed,
    dormant,
    factor,
):
    shape = lattice.shape
    outputs = shape.outputs
    limit = (1 << (shape.bits - 1)) - 1
    working = source.index_select(1, observed).double()
    column_offsets = {
        feature: offset for offset, feature in enumerate(observed.tolist())
    }
    inverse_diagonal = factor.diagonal()
    lanes = torch.arange(4, device=source.device)
    for feature in range(start, stop, 4):
        live_lanes = [lane for lane in range(4) if feature + lane in column_offsets]
        if not live_lanes:
            continue
        offsets = [column_offsets[feature + lane] for lane in live_lanes]
        group = feature // shape.group_size
        tile = (feature % shape.group_size) // 4
        old = baseline_lanes[:, group, tile]
        preferred = (old[:, :, None] == lanes).any(dim=1)
        scores = working.new_full((outputs, 4), -1.0)
        salience = (working[:, offsets] / inverse_diagonal[offsets]).square()
        if not torch.isfinite(salience).all():
            raise ValueError("SparseGPT salience exceeded the finite arithmetic range")
        scores[:, live_lanes] = salience
        for lane in range(4):
            if feature + lane in dormant:
                # Insufficient calibration data to change this lane's baseline status.
                scores[:, lane] = torch.where(preferred[:, lane], torch.inf, -torch.inf)
        keep = _select_lanes(scores, preferred)

        quartet = packed_codes.new_zeros((outputs, 4))
        quartet.scatter_(1, old, packed_codes[:, group, tile])
        scale = lattice.scales[:, group].double()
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
    codes = (
        signed_codes(lattice.codes, shape.bits)
        .clone()
        .reshape(shape.outputs, shape.groups, shape.blocks, 2)
    )
    masks = _nibbles(lattice.masks)[..., : shape.blocks].clone()
    baseline_lanes = (sparse_positions(lattice.masks, shape.blocks) % 4).reshape(
        codes.shape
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
                baseline_lanes,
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
