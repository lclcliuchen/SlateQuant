"""Check the fused raw-activation symmetric native projection path."""

import numpy as np
import pytest
import torch

from slatequant import PackedProjection, _cpu

native = pytest.importorskip("slatequant._native_cpu")
pytestmark = pytest.mark.skipif(
    _cpu._NATIVE_RAW_ROWS is None,
    reason="Fused raw symmetric projection kernel is unavailable",
)


@pytest.mark.parametrize(
    ("rows", "inputs", "outputs", "bits", "group_size", "columns"),
    [
        (1, 37, 7, 4, 16, ()),
        (2, 64, 33, 8, 32, ()),
        (5, 257, 70, 4, 128, ()),
        (8, 512, 64, 4, 256, ()),
        (3, 66, 40, 8, 33, ()),
        (6, 129, 19, 4, 64, (2, 17)),
    ],
)
def test_fused_raw_symmetric_rows_match_portable_projection(
    monkeypatch, rows, inputs, outputs, bits, group_size, columns
):
    rng = torch.Generator().manual_seed(81731)
    options = {"bits": bits, "group_size": group_size}
    if columns:
        options["residual_columns"] = columns
    layer = PackedProjection.from_weight(
        torch.randn(outputs, inputs, generator=rng), **options
    )
    values = torch.randn(rows, inputs, generator=rng)
    kernel = _cpu._NATIVE_RAW_ROWS
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_RAW_ROWS", None)
        expected = layer(values)

    calls = []

    def track(*arguments):
        calls.append(arguments[-1])
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, "_NATIVE_RAW_ROWS", track)
    actual = layer(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert calls == [rows]


def test_fused_raw_symmetric_rows_reject_nonfinite_activations(monkeypatch):
    layer = PackedProjection.from_weight(
        torch.randn(11, 65, generator=torch.Generator().manual_seed(4417)),
        bits=4,
        group_size=32,
    )
    values = torch.randn(3, 65, generator=torch.Generator().manual_seed(912))
    values[1, 7] = float("nan")
    with pytest.raises(ValueError, match="Activations must be finite in float32"):
        layer(values)


def test_fused_raw_symmetric_kernel_rejects_overlapping_result():
    storage = bytearray(16)
    activations = np.frombuffer(storage, dtype=np.float32).reshape(1, 4)
    result = np.frombuffer(storage, dtype=np.float64).reshape(1, 2)
    weights = np.ones((2, 1, 2), dtype=np.uint8)
    weight_scales = np.ones((2, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="overlaps an input"):
        native.project_raw_symmetric_row(
            activations, weights, weight_scales, result, 4, 2, 1, 4, 4, 1
        )
