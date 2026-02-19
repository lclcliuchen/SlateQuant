"""Verify masked CPU quantization for raw single and shared projections."""

import pytest
import torch

from slatequant import PackedProjection, _cpu, projection, run_projections

pytestmark = pytest.mark.skipif(
    not _cpu._NATIVE_MAX_ZEROED_COLUMNS or not _cpu._numpy_buffers_available(),
    reason="Native CPU residual zeroing is unavailable",
)


@pytest.mark.parametrize("mode", ["symmetric", "affine"])
@pytest.mark.parametrize("bank", [False, True])
@pytest.mark.parametrize("force_torch_quantization", [False, True])
def test_raw_residuals_reach_native_quantization_without_a_full_input_copy(
    monkeypatch, mode, bank, force_torch_quantization
):
    rows = _cpu._NATIVE_ROW_LIMIT + 1 if bank else _cpu._NATIVE_ROW_LIMIT
    inputs = 1025 if bank else 1024
    columns = (2, 63, 64, inputs - 1)
    rng = torch.Generator().manual_seed(9285)
    values = torch.randn(rows, inputs, generator=rng)
    values[:, columns] = 70000
    untouched = values.clone()
    options = dict(
        group_size=64,
        activation_mode=mode,
        activation_bits=4,
        residual_columns=columns,
    )
    first = PackedProjection.from_weight(
        torch.randn(31, inputs, generator=rng), **options
    )
    layers = {"query": first}
    if bank:
        layers["key"] = PackedProjection.from_weight(
            torch.randn(19, inputs, generator=rng), bits=8, sparsity="2:4", **options
        )

    def run():
        return (
            tuple(run_projections(layers, values).values())
            if bank
            else (first(values),)
        )

    with monkeypatch.context() as legacy:
        legacy.setattr(_cpu, "_NATIVE_MAX_ZEROED_COLUMNS", 0)
        expected = run()
    original = projection.native_activation_groups
    calls = []

    def trace(source, geometry, included, *, packed, arrays=False):
        calls.append((source.data_ptr(), tuple(torch.where(~included)[0].tolist())))
        if force_torch_quantization:
            return None
        return original(source, geometry, included, packed=packed, arrays=arrays)

    monkeypatch.setattr(projection, "native_activation_groups", trace)
    for actual, reference in zip(run(), expected, strict=True):
        assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
    expected_calls = [(values.data_ptr(), columns)]
    if bank:
        limit = _cpu._NATIVE_ROW_LIMIT
        expected_calls.append((values[limit:].data_ptr(), columns))
    assert calls == expected_calls
    assert torch.equal(values.view(torch.int32), untouched.view(torch.int32))


@pytest.mark.parametrize(
    ("rows", "inputs", "case"),
    [
        (128, 1023, "small"),
        (128, 1025, "dense_residuals"),
        (128, 1025, "no_residuals"),
        (128, 1025, "strided"),
    ],
)
def test_raw_residuals_keep_regular_zeroing_for_other_inputs(
    monkeypatch, rows, inputs, case
):
    rng = torch.Generator().manual_seed(1319)
    columns = (2, 17)
    if case == "dense_residuals":
        columns = tuple(range(_cpu._NATIVE_MAX_ZEROED_COLUMNS + 1))
    elif case == "no_residuals":
        columns = ()
    if case == "strided":
        values = torch.randn(rows, inputs * 2, generator=rng)[:, ::2]
    else:
        values = torch.randn(rows, inputs, generator=rng)
    layer = PackedProjection.from_weight(
        torch.randn(7, inputs, generator=rng),
        group_size=64,
        activation_mode="affine",
        residual_columns=columns,
    )
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        portable.setattr(_cpu, "_NATIVE_ROWS", {})
        expected = layer(values)
    original = projection.native_activation_groups

    def trace(source, geometry, included, *, packed, arrays=False):
        assert included is None
        return original(source, geometry, included, packed=packed, arrays=arrays)

    monkeypatch.setattr(projection, "native_activation_groups", trace)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))


def test_over_budget_raw_batches_use_masked_native_row_tiles(monkeypatch):
    rng = torch.Generator().manual_seed(1319)
    rows, inputs, columns = 129, 2049, (2, 17)
    values = torch.randn(rows, inputs, generator=rng)
    values[:, columns] = 70000
    untouched = values.clone()
    layer = PackedProjection.from_weight(
        torch.randn(7, inputs, generator=rng),
        group_size=64,
        activation_mode="affine",
        residual_columns=columns,
    )
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        portable.setattr(_cpu, "_NATIVE_ROWS", {})
        expected = layer(values)
    original = projection.native_activation_groups
    calls = []

    def trace(source, geometry, included, *, packed, arrays=False):
        assert included is not None
        calls.append((source.shape[0], tuple(torch.where(~included)[0].tolist())))
        return original(source, geometry, included, packed=packed, arrays=arrays)

    monkeypatch.setattr(projection, "native_activation_groups", trace)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert calls == [(124, columns), (5, columns)]
    assert torch.equal(values.view(torch.int32), untouched.view(torch.int32))


def test_raw_residual_fast_path_preserves_subclass_activation_override():
    class NegatingProjection(PackedProjection):
        def _quantization_inputs(self, rows):
            return super()._quantization_inputs(-rows)

    rng = torch.Generator().manual_seed(3908)
    weights = torch.randn(7, 1025, generator=rng)
    values = torch.randn(128, 1025, generator=rng)
    columns = (2, 17)
    weights[:, columns] = 0.0
    options = dict(group_size=64, activation_mode="affine", residual_columns=columns)
    base = PackedProjection.from_weight(weights, **options)
    custom = NegatingProjection.from_weight(weights, **options)
    expected = base(-values)
    assert expected.abs().max() > 0
    assert torch.equal(custom(values).view(torch.int32), expected.view(torch.int32))
