"""Export local dense weights in the same byte order consumed by the stock loader."""

import struct

import pytest
import torch

import quik.stock_export as export


@pytest.mark.parametrize(
    ("dtype", "label", "code"),
    [
        (torch.bool, "BOOL", "?"),
        (torch.uint8, "U8", "B"),
        (torch.int8, "I8", "b"),
        (torch.int16, "I16", "h"),
        (torch.int32, "I32", "i"),
        (torch.int64, "I64", "q"),
        (torch.float16, "F16", "e"),
        (torch.float32, "F32", "f"),
        (torch.float64, "F64", "d"),
    ],
)
def test_tensor_bytes_are_little_endian_and_bounded(dtype, label, code, monkeypatch):
    monkeypatch.setattr(export, "_IO_BYTES", 13)
    tensor = torch.arange(27).to(dtype).reshape(3, 3, 3)
    (field,) = export._export_fields({"first": tensor, "alias": tensor})
    assert field.name == "first" and field.dtype == label
    chunks = list(field.chunks())
    assert max(map(len, chunks)) <= 13
    expected = struct.pack("<27" + code, *tensor.flatten().tolist())
    assert b"".join(chunks) == expected
    assert field.size == len(expected)


def test_scalar_bfloat_and_empty_fields_preserve_exact_bits():
    scalar = torch.tensor(-1.0, dtype=torch.bfloat16)
    fields = export._export_fields(
        {"x": scalar, "empty": torch.empty(0, 5), "copy": scalar.clone()}
    )
    assert [f.size for f in fields] == [2, 0, 2]
    assert fields[0].dtype == "BF16"
    assert b"".join(fields[0].chunks()) == bytes([0x80, 0xBF])
    assert not list(fields[1].chunks())


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"": torch.tensor(1)},
        {"__metadata__": torch.empty(2)},
        {"x": object()},
        {"x": torch.empty(2, device="meta")},
        {"x": torch.nn.parameter.UninitializedParameter()},
        {"x": torch.ones(3, 2).T},
        {"x": torch.ones(2, dtype=torch.complex64)},
    ],
)
def test_invalid_state_has_no_tensor_stream(state):
    with pytest.raises(ValueError):
        export._export_fields(state)


@pytest.mark.parametrize(
    "tensor",
    [
        torch.tensor([1.0, float("inf")]),
        torch.tensor([0, 2], dtype=torch.uint8).view(torch.bool),
    ],
)
def test_tensor_stream_rejects_invalid_scalar_values(tensor):
    (field,) = export._export_fields({"important": tensor})
    with pytest.raises(ValueError, match="important"):
        list(field.chunks())
