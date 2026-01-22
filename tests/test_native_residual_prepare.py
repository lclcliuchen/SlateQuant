"""Verify native residual zeroing through the prepared activation entry point."""

import numpy as np
import pytest
import torch

from slatequant import PackedProjection, _cpu

pytestmark = pytest.mark.skipif(
    not _cpu._NATIVE_MAX_ZEROED_COLUMNS or not _cpu._numpy_buffers_available(),
    reason="Native CPU residual zeroing is unavailable",
)


def _equal_snapshots(actual, reference):
    assert actual.shape == reference.shape
    for left, right in zip(
        (*actual._groups, actual._residual),
        (*reference._groups, reference._residual),
        strict=True,
    ):
        if left is None or right is None:
            assert left is right
        else:
            assert left.shape == right.shape and left.dtype == right.dtype
            assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


@pytest.mark.parametrize("mode", ["symmetric", "affine"])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("all_selected", [False, True])
def test_native_preparation_zeroes_residuals_without_copying_activations(
    monkeypatch, mode, activation_bits, all_selected
):
    if all_selected:
        rows, inputs, width = 1728, 19, 19
        columns = tuple(range(inputs))
    else:
        rows, inputs, width = 128, 257, 64
        columns = (0, 63, 64, 256)
    rng = torch.Generator().manual_seed(29186)
    values = torch.randn(rows, inputs, generator=rng)
    values[:, columns] = 70000
    original = values.clone()
    layer = PackedProjection.from_weight(
        torch.randn(5, inputs, generator=rng),
        group_size=width,
        activation_mode=mode,
        activation_bits=activation_bits,
        residual_columns=columns,
    )
    with monkeypatch.context() as legacy:
        legacy.setattr(_cpu, "_NATIVE_MAX_ZEROED_COLUMNS", 0)
        reference = layer.prepare_activations(values)
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        portable_reference = layer.prepare_activations(values)

    execute = _cpu._NATIVE_QUANTIZE
    calls = []

    def record(*arguments):
        calls.append(arguments)
        return execute(*arguments)

    def reject_copy(_rows):
        pytest.fail("Eligible activation preparation used the full input copy")

    with monkeypatch.context() as native:
        native.setattr(_cpu, "_NATIVE_QUANTIZE", record)
        native.setattr(layer, "_quantization_inputs", reject_copy)
        prepared = layer.prepare_activations(values)
    (arguments,) = calls
    assert arguments[0].ctypes.data == values.data_ptr()
    assert arguments[-1].dtype == np.bool_
    np.testing.assert_array_equal(np.flatnonzero(~arguments[-1]), columns)
    assert torch.equal(values.view(torch.int32), original.view(torch.int32))
    _equal_snapshots(prepared, reference)
    _equal_snapshots(prepared, portable_reference)
    expected = layer(reference)
    assert torch.equal(layer(prepared).view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    "case", ["empty", "dense", "wide", "strided", "short_batch", "small", "older"]
)
def test_native_preparation_keeps_legacy_route_for_other_inputs(monkeypatch, case):
    rows, inputs, width = 128, 257, 64
    columns = (0, 63, 64, 256)
    if case == "empty":
        columns = ()
    elif case == "dense":
        columns = tuple(range(_cpu._NATIVE_MAX_ZEROED_COLUMNS + 1))
    elif case == "wide":
        rows, inputs, width = 64, 513, 513
    elif case == "short_batch":
        rows, inputs = 7, 8193
    elif case == "small":
        inputs = 255
        columns = (0, 63, 64, 254)
    elif case == "older":
        monkeypatch.setattr(_cpu, "_NATIVE_MAX_ZEROED_COLUMNS", 0)
        monkeypatch.setattr(_cpu, "_NATIVE_MAX_ZEROED_GROUP_WIDTH", 0)
    rng = torch.Generator().manual_seed(55887)
    if case == "strided":
        values = torch.randn(rows, inputs * 2, generator=rng)[:, ::2]
    else:
        values = torch.randn(rows, inputs, generator=rng)
    layer = PackedProjection.from_weight(
        torch.randn(5, inputs, generator=rng),
        group_size=width,
        activation_mode="affine",
        residual_columns=columns,
    )
    execute = _cpu._NATIVE_QUANTIZE
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        expected = layer.prepare_activations(values)
    calls = []

    def record(*arguments):
        calls.append(len(arguments))
        return execute(*arguments)

    monkeypatch.setattr(_cpu, "_NATIVE_QUANTIZE", record)
    _equal_snapshots(layer.prepare_activations(values), expected)
    assert calls == [10]


def test_native_preparation_preserves_subclass_activation_override():
    class NegatingProjection(PackedProjection):
        def _quantization_inputs(self, rows):
            return super()._quantization_inputs(-rows)

    rng = torch.Generator().manual_seed(2813)
    weights = torch.randn(9, 257, generator=rng)
    values = torch.randn(128, 257, generator=rng)
    columns = (2, 17)
    weights[:, columns] = 0.0
    options = dict(group_size=64, activation_mode="affine", residual_columns=columns)
    base = PackedProjection.from_weight(weights, **options)
    custom = NegatingProjection.from_weight(weights, **options)
    expected = base(-values)
    assert expected.abs().max() > 0
    assert torch.equal(custom(values).view(torch.int32), expected.view(torch.int32))
    snapshot = custom.prepare_activations(values)
    assert torch.equal(custom(snapshot).view(torch.int32), expected.view(torch.int32))
