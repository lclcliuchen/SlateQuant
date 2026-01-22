import pytest
import torch

from slatequant import PackedProjection
from slatequant._packing import pack_codes, signed_codes


def test_signed_nibbles_round_trip_every_strided_byte_value():
    storage = torch.empty(512, dtype=torch.uint8)
    source = storage[::2]
    source.copy_(torch.arange(256, dtype=torch.int16).to(torch.uint8))
    expected = []
    for byte in range(256):
        for nibble in (byte % 16, byte // 16):
            expected.append(nibble if nibble < 8 else nibble - 16)
    decoded = signed_codes(source, 4)
    assert decoded.dtype == torch.int8
    assert decoded.tolist() == expected
    torch.testing.assert_close(pack_codes(decoded, 4), source, atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.uint8, torch.int16, torch.int64, torch.bool]
)
def test_nibble_packing_keeps_low_bits_and_zero_pads_strided_rows(dtype):
    storage = torch.arange(-198, 198, dtype=torch.int16).reshape(12, 33).to(dtype)
    values = storage[:, ::2]
    original = storage.clone()
    packed = pack_codes(values, 4)
    expected = []
    for row in values.tolist():
        nibbles = [int(value) % 16 for value in row] + [0]
        expected.append(
            [
                low + 16 * high
                for low, high in zip(nibbles[::2], nibbles[1::2], strict=True)
            ]
        )
    assert packed.dtype == torch.uint8
    assert packed.tolist() == expected
    assert torch.equal(storage, original)


@pytest.mark.parametrize(
    ("mode", "values", "expected_bytes", "metadata_bytes"),
    [
        ("symmetric", [-7, -3, 0, 5, 7], [0xD9, 0x50, 0x07], 4),
        ("affine", [-7, -1.5, 0, 1.5, 8], [0xD8, 0x1F, 0x07], 8),
        ("min-offset", [-7, -1.5, 0, 1.5, 8], [0xE8, 0x0F, 0x07], 12),
    ],
)
def test_a4_preparation_stores_canonical_signed_nibbles(
    mode, values, expected_bytes, metadata_bytes
):
    layer = PackedProjection.from_weight(
        7 * torch.eye(5), activation_bits=4, activation_mode=mode, group_size=8
    )
    rows = torch.tensor([values], dtype=torch.float32)
    prepared = layer.prepare_activations(rows)
    codes = prepared._groups[0]

    assert codes.dtype == torch.uint8
    assert codes.tolist() == [[expected_bytes]]
    assert prepared.code_bytes == 3
    assert prepared.payload_bytes == 3 + metadata_bytes
    torch.testing.assert_close(layer(prepared), layer(rows), atol=0, rtol=0)


@pytest.mark.parametrize("bits", [4, 8])
def test_prepared_payload_counts_every_group_and_float32_residual(bits):
    layer = PackedProjection.from_weight(
        torch.tensor([[7.0, -3.0, 2.0, 6.0, -1.0, 7.0, 3.0, -4.0, 1.0]]),
        bits=4,
        activation_bits=bits,
        activation_mode="affine",
        group_size=5,
        residual_columns=(2, 8),
        bias=torch.tensor([0.125]),
    )
    rows = torch.tensor([[7.0, -2.0, 70000.0, 3.0, 2.0, -3.0, 1.0, 7.0, -40000.0]])
    prepared = layer.prepare_activations(rows)
    codes = prepared._groups[0]
    assert codes.shape == (1, 2, 3 if bits == 4 else 5)
    assert codes.dtype == (torch.uint8 if bits == 4 else torch.int8)
    if bits == 4:
        assert torch.all(codes[..., -1] < 16)
    assert prepared.code_bytes == (6 if bits == 4 else 10)
    assert prepared.payload_bytes == prepared.code_bytes + 16 + 8
    torch.testing.assert_close(layer(prepared), layer(rows), atol=0, rtol=0)
    empty = layer.prepare_activations(rows[:0])
    assert empty.code_bytes == empty.payload_bytes == 0
    assert layer(empty).shape == (0, 1)


def test_packed_a4_sparse_odd_group_width_shares_with_dense_projection():
    weights = torch.tensor([[7.0, 1.0, -3.0, 2.0, -5.0]])
    values = torch.tensor([[10.0, 12.5, 70000.0, 14.0, 25.0], [0.0] * 5])
    options = dict(
        bits=4,
        group_size=8,
        activation_mode="min-offset",
        activation_dtype="bfloat16",
        residual_columns=(2,),
    )
    dense = PackedProjection.from_weight(weights, **options)
    sparse = PackedProjection.from_weight(weights, sparsity="2:4", **options)
    prepared = dense.prepare_activations(values)
    assert prepared.code_bytes == 6
    assert prepared.payload_bytes == 6 + 2 * 12 + 2 * 4
    torch.testing.assert_close(sparse(prepared), sparse(values), atol=0, rtol=0)
