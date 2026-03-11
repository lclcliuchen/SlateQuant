"""Check fused minimum-offset raw-activation CPU projection."""

import pytest
import torch

from slatequant import PackedProjection, _cpu, projection, run_projections

pytestmark = pytest.mark.skipif(
    _cpu._NATIVE_RAW_MIN_OFFSET is None
    or _cpu._NATIVE_RAW_MIN_OFFSET_BANK is None
    or _cpu._NATIVE_MIN_OFFSET is None,
    reason="Fused minimum-offset projection kernels are unavailable",
)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("layout", ["dense", "2:4"])
@pytest.mark.parametrize("rows", [1, 5])
def test_fused_raw_min_offset_rows_match_native_fallback(
    monkeypatch, bits, dtype, layout, rows
):
    rng = torch.Generator().manual_seed(3119)
    layer = PackedProjection.from_weight(
        torch.randn(29, 67, generator=rng),
        bits=bits,
        group_size=32,
        activation_mode="min-offset",
        activation_dtype=dtype,
        sparsity=layout,
        residual_columns=(2, 17),
    )
    values = torch.randn(rows, 67, generator=rng)
    values[:, (2, 17)] = 70000
    untouched = values.clone()
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET", None)
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET_BANK", None)
        expected = layer(values)
    group_calls = []
    original_groups = projection.native_activation_groups

    def trace_groups(*args, **kwargs):
        group_calls.append(args[0].shape[0])
        return original_groups(*args, **kwargs)

    raw_calls = []
    original_rows = _cpu.native_raw_rows

    def record(layer, rows, **kwargs):
        raw_calls.append((rows.shape[0], kwargs.get("included") is not None))
        return original_rows(layer, rows, **kwargs)

    monkeypatch.setattr(projection, "native_activation_groups", trace_groups)
    monkeypatch.setattr(_cpu, "native_raw_rows", record)
    actual = layer(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert raw_calls == [(rows, True)]
    assert group_calls == []
    assert torch.equal(values.view(torch.int32), untouched.view(torch.int32))


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(
    "layouts",
    [("dense", "dense"), ("2:4", "2:4"), ("dense", "2:4"), ("2:4", "dense")],
)
@pytest.mark.parametrize("rows", [1, 5])
def test_fused_raw_min_offset_bank_matches_native_fallback(
    monkeypatch, bits, dtype, layouts, rows
):
    rng = torch.Generator().manual_seed(6219)
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 67, generator=rng),
            bits=bits,
            group_size=32,
            activation_mode="min-offset",
            activation_dtype=dtype,
            sparsity=layout,
            residual_columns=(2, 17),
        )
        for name, outputs, layout in zip(
            ("query", "key"), (29, 13), layouts, strict=True
        )
    }
    values = torch.randn(rows, 67, generator=rng)
    values[:, (2, 17)] = 70000
    untouched = values.clone()
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET", None)
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET_BANK", None)
        expected = run_projections(layers, values)
    group_calls = []
    original_groups = projection.native_activation_groups

    def trace_groups(*args, **kwargs):
        group_calls.append(args[0].shape[0])
        return original_groups(*args, **kwargs)

    raw_calls = []
    original_bank = _cpu.native_raw_rows_bank

    def record(layers, rows, **kwargs):
        raw_calls.append(
            (len(layers), rows.shape[0], kwargs.get("included") is not None)
        )
        return original_bank(layers, rows, **kwargs)

    monkeypatch.setattr(projection, "native_activation_groups", trace_groups)
    monkeypatch.setattr(_cpu, "native_raw_rows_bank", record)
    actual = run_projections(layers, values)
    for key in layers:
        assert torch.equal(
            actual[key].view(torch.int32), expected[key].view(torch.int32)
        )
    assert raw_calls == [(2, rows, True)]
    assert group_calls == []
    assert torch.equal(values.view(torch.int32), untouched.view(torch.int32))


def test_fused_raw_min_offset_batches_tile_with_the_inclusion_mask(monkeypatch):
    rng = torch.Generator().manual_seed(7319)
    rows, inputs, columns = 129, 129, (2, 64)
    layer = PackedProjection.from_weight(
        torch.randn(7, inputs, generator=rng),
        bits=4,
        group_size=64,
        activation_mode="min-offset",
        residual_columns=columns,
    )
    values = torch.randn(rows, inputs, generator=rng)
    values[:, columns] = 12000
    untouched = values.clone()
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET", None)
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET_BANK", None)
        expected = layer(values)
    group_calls = []
    original_groups = projection.native_activation_groups

    def trace_groups(*args, **kwargs):
        group_calls.append(args[0].shape[0])
        return original_groups(*args, **kwargs)

    raw_calls = []
    original_rows = _cpu.native_raw_rows

    def record(layer, rows, **kwargs):
        raw_calls.append((rows.shape[0], kwargs.get("included") is not None))
        return original_rows(layer, rows, **kwargs)

    monkeypatch.setattr(projection, "native_activation_groups", trace_groups)
    monkeypatch.setattr(_cpu, "native_raw_rows", record)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert raw_calls == [(128, True), (1, True)]
    assert group_calls == []
    assert torch.equal(values.view(torch.int32), untouched.view(torch.int32))


def test_fused_raw_min_offset_signed_zero_tie_falls_back(monkeypatch):
    layer = PackedProjection.from_weight(
        torch.eye(17),
        bits=4,
        group_size=16,
        activation_mode="min-offset",
    )
    values = torch.ones((1, 17))
    values[0, 1], values[0, 2] = 0.0, -0.0
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET", None)
        fallback.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET_BANK", None)
        expected = layer(values)
    group_calls = []
    original_groups = projection.native_activation_groups

    def trace_groups(*args, **kwargs):
        group_calls.append(args[0].shape[0])
        return original_groups(*args, **kwargs)

    raw_calls = []
    original_rows = _cpu.native_raw_rows

    def record(layer, rows, **kwargs):
        raw_calls.append(kwargs.get("included") is not None)
        return original_rows(layer, rows, **kwargs)

    monkeypatch.setattr(projection, "native_activation_groups", trace_groups)
    monkeypatch.setattr(_cpu, "native_raw_rows", record)
    actual = layer(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert raw_calls == [True, True]
    assert group_calls == [1]


def test_fused_raw_min_offset_rejects_nonfinite_narrowing():
    layer = PackedProjection.from_weight(
        torch.eye(17),
        bits=4,
        group_size=16,
        activation_mode="min-offset",
    )
    values = torch.ones((1, 17))
    values[0, 1] = 70000.0
    with pytest.raises(
        ValueError, match="^Min-offset activations must stay finite in float16$"
    ):
        layer(values)


def test_fused_raw_min_offset_rejects_nonfinite_source():
    layer = PackedProjection.from_weight(
        torch.eye(17),
        bits=4,
        group_size=16,
        activation_mode="min-offset",
    )
    values = torch.ones((1, 17))
    values[0, 1] = float("nan")
    with pytest.raises(
        ValueError, match="^Activations must be finite in float32$"
    ):
        layer(values)


def test_fused_raw_min_offset_bank_rejects_nonfinite_source():
    layers = {
        name: PackedProjection.from_weight(
            torch.eye(17),
            bits=4,
            group_size=16,
            activation_mode="min-offset",
        )
        for name in ("query", "key")
    }
    values = torch.ones((1, 17))
    values[0, 1] = float("inf")
    with pytest.raises(
        ValueError, match="^Activations must be finite in float32$"
    ):
        run_projections(layers, values)
