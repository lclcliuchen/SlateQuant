"""Packed integer codes and lane masks for grouped weights."""

import numpy as np
import torch
from torch.nn import functional as F

from . import _cpu

_MASK_PAIRS = {
    0b0011: (0, 1),
    0b0101: (0, 2),
    0b1001: (0, 3),
    0b0110: (1, 2),
    0b1010: (1, 3),
    0b1100: (2, 3),
}
_LANES = tuple(_MASK_PAIRS.get(mask, (0, 0)) for mask in range(16))
_MASK_LANES = [
    _LANES[byte & 15] + tuple(lane + 4 for lane in _LANES[byte >> 4])
    for byte in range(256)
]
_CPU_PACKED_MASK_LANES = torch.tensor(
    _MASK_LANES,
    dtype=torch.int64,
    device="cpu",
)
_CPU_PACKED_MASK_LANES_NUMPY = np.array(_MASK_LANES, dtype=np.int64)
_VALID_MASK_NIBBLE_NUMPY = np.array(
    [first != second for first, second in _LANES], dtype=bool
)
_VALID_MASK_BYTE_NUMPY = np.array(
    [
        _VALID_MASK_NIBBLE_NUMPY[byte & 15]
        and _VALID_MASK_NIBBLE_NUMPY[byte >> 4]
        for byte in range(256)
    ],
    dtype=bool,
)
_VALID_DENSE_BYTE_NUMPY = np.array(
    [byte & 15 != 8 and byte >> 4 != 8 for byte in range(256)],
    dtype=bool,
)
_GRAM_BATCH_ELEMENTS = 1 << 18


def _nibbles(codes):
    return torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)


def signed_codes(codes, bits):
    if bits == 8:
        return codes.contiguous().view(torch.int8)
    if (
        codes.device.type == "cpu"
        and codes.is_contiguous()
        and codes.dtype in (torch.uint8, torch.int8)
        and _cpu._numpy_buffers_available()
    ):
        try:
            signed = _cpu._read_buffer(codes).view(np.int8)
        except _cpu._DLPACK_EXPORT_ERRORS:
            signed = None
        if signed is not None:
            decoded = np.empty(
                signed.shape[:-1] + (signed.shape[-1] * 2,), dtype=np.int8
            )
            # Bring the low nibble's sign to bit seven before the arithmetic shift.
            decoded[..., 0::2] = (signed << 4) >> 4
            decoded[..., 1::2] = signed >> 4
            return torch.from_numpy(decoded)
    signed = codes.view(torch.int8)
    # Bring the low nibble's sign to bit seven before the arithmetic shift.
    decoded = torch.empty(
        signed.shape[:-1] + (signed.shape[-1] * 2,), dtype=torch.int8
    )
    decoded[..., 0::2] = (signed << 4) >> 4
    decoded[..., 1::2] = signed >> 4
    return decoded


def pack_codes(signed, bits):
    if bits == 8:
        return signed.contiguous().view(torch.uint8)
    if (
        signed.device.type == "cpu"
        and signed.is_contiguous()
        and signed.dtype in (torch.int8, torch.uint8)
        and signed.shape[-1] % 2 == 0
        and _cpu._numpy_buffers_available()
    ):
        try:
            array = _cpu._read_buffer(signed).view(np.uint8)
        except _cpu._DLPACK_EXPORT_ERRORS:
            array = None
        if array is not None:
            packed = (array[..., ::2] & 15) | (array[..., 1::2] << 4)
            return torch.from_numpy(packed)
    if signed.dtype == torch.int8:
        unsigned = signed.view(torch.uint8)
    elif signed.dtype == torch.uint8:
        unsigned = signed
    else:
        unsigned = (signed & 255).to(torch.uint8)
    if unsigned.shape[-1] % 2:
        unsigned = F.pad(unsigned, (0, 1))
    packed = unsigned[..., ::2] & 15
    # Shifting a byte left by four already drops its upper four bits.
    packed.bitwise_or_(unsigned[..., 1::2] << 4)
    return packed


def activation_gram(rows):
    """Measure the uncentered second moments of each four-column block."""
    width = rows.shape[1]
    blocks = (width + 3) // 4
    padding = 4 * blocks - width
    batch_rows = max(1, _GRAM_BATCH_ELEMENTS // (4 * blocks))
    gram = rows.new_zeros((blocks, 4, 4), dtype=torch.float64)
    for batch in rows.split(batch_rows):
        tiles = (
            F.pad(batch, (0, padding))
            .reshape(batch.shape[0], blocks, 4)
            .transpose(0, 1)
            .double()
        )
        gram.baddbmm_(tiles.transpose(1, 2), tiles)
    gram.div_(rows.shape[0])
    if not torch.isfinite(gram).all():
        raise ValueError("Calibration second moments must be finite")
    return gram


def _activation_pairs(tiles, gram, magnitude):
    values = tiles.double()
    magnitude_mask = (1 << magnitude[..., 0]) | (1 << magnitude[..., 1])
    best_mask = torch.zeros_like(magnitude_mask)
    best_error = values.new_full(magnitude_mask.shape, torch.inf)
    for mask in _MASK_PAIRS:
        first, second = _MASK_PAIRS[15 ^ mask]
        left, right = values[..., first], values[..., second]
        error = (
            left.square() * gram[:, first, first]
            + right.square() * gram[:, second, second]
            + (2 * left * right) * gram[:, first, second]
        ).clamp_min_(0)
        prefer_magnitude = (error == best_error) & (magnitude_mask == mask)
        best_mask.masked_fill_((error < best_error) | prefer_magnitude, mask)
        best_error = torch.minimum(best_error, error)
    return torch.tensor(_LANES, dtype=torch.int64, device=tiles.device)[best_mask]


def prune_two_of_four(values, blocks, *, gram=None):
    """Return two values and a lane mask per block, in ascending lane order."""
    tiles = F.pad(values, (0, blocks * 4 - values.shape[-1])).reshape(
        values.shape[0], blocks, 4
    )
    magnitude = tiles.abs()
    first = magnitude.argmax(dim=-1)
    magnitude.scatter_(-1, first.unsqueeze(-1), -1.0)
    second = magnitude.argmax(dim=-1)
    selected = torch.stack(
        (first.minimum(second), first.maximum(second)), dim=-1
    )
    if gram is not None:
        real_blocks = gram.shape[0]
        selected[:, :real_blocks] = _activation_pairs(
            tiles[:, :real_blocks], gram, selected[:, :real_blocks]
        )
    masks = ((1 << selected[..., 0]) | (1 << selected[..., 1])).to(torch.uint8)
    return tiles.gather(-1, selected).flatten(-2), pack_codes(masks, 4)


def sparse_positions(masks, blocks, *, validate=False):
    """Read retained input indices from packed two-of-four masks."""
    if masks.device.type == "cpu":
        mask_bytes = (blocks + 1) // 2
        if (
            masks.dtype == torch.uint8
            and _cpu._numpy_buffers_available()
        ):
            try:
                array = _cpu._read_buffer(masks)
            except _cpu._DLPACK_EXPORT_ERRORS:
                array = None
            if array is not None:
                if validate and (
                    np.any(array[..., mask_bytes:])
                    or (
                        blocks % 2
                        and np.any(array[..., mask_bytes - 1] >> 4)
                    )
                ):
                    raise ValueError("Sparse mask padding must be zero")
                lanes = _CPU_PACKED_MASK_LANES_NUMPY[
                    array[..., :mask_bytes].astype(np.int64)
                ]
                offsets = 8 * np.arange(mask_bytes, dtype=np.int64)
                positions = (
                    (lanes + offsets[:, None])
                    .reshape(array.shape[:-1] + (-1,))[..., : 2 * blocks]
                )
                if (
                    validate
                    and np.any(
                        positions[..., ::2] == positions[..., 1::2]
                    )
                ):
                    raise ValueError(
                        "Every sparse block mask must select two lanes"
                    )
                return torch.from_numpy(positions)
        if validate and (
            masks[..., mask_bytes:].any()
            or (blocks % 2 and (masks[..., mask_bytes - 1] >> 4).any())
        ):
            raise ValueError("Sparse mask padding must be zero")
        lanes = _CPU_PACKED_MASK_LANES[masks[..., :mask_bytes].long()]
        offsets = 8 * torch.arange(mask_bytes, device=masks.device)
        positions = (lanes + offsets[:, None]).flatten(-2)[..., : 2 * blocks]
        if validate and (positions[..., ::2] == positions[..., 1::2]).any():
            raise ValueError("Every sparse block mask must select two lanes")
        return positions

    nibbles = _nibbles(masks)
    lanes = torch.tensor(_LANES, dtype=torch.int64, device=masks.device)[
        nibbles[..., :blocks].long()
    ]
    if validate:
        if nibbles[..., blocks:].any():
            raise ValueError("Sparse mask padding must be zero")
        if (lanes[..., 0] == lanes[..., 1]).any():
            raise ValueError("Every sparse block mask must select two lanes")
    offsets = 4 * torch.arange(blocks, device=masks.device)
    return (lanes + offsets[:, None]).flatten(-2)
