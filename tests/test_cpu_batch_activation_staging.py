"""Check bounded native quantization before large Torch projection products."""

import pytest
import torch

from quik import PackedProjection, _cpu, projection, run_projections

pytestmark = pytest.mark.skipif(
    _cpu._NATIVE_QUANTIZE is None
    or _cpu._NATIVE_MIN_OFFSET is None
    or not _cpu._NATIVE_A4_BYTES
    or not _cpu._numpy_buffers_available(),
    reason="Native CPU activation staging is unavailable",
)


def _exact(actual, expected):
    assert tuple(actual) == tuple(expected)
    for key in actual:
        assert torch.equal(
            actual[key].view(torch.int32), expected[key].view(torch.int32)
        )


@pytest.mark.parametrize(
    ("mode", "bits", "layout"),
    [
        ("symmetric", 4, "dense"),
        ("affine", 4, "2:4"),
        ("affine", 8, "dense"),
        ("min-offset", 4, "2:4"),
        ("min-offset", 8, "dense"),
    ],
)
def test_large_raw_banks_stage_one_native_signed_code_buffer(
    monkeypatch, mode, bits, layout
):
    rows, inputs = _cpu._NATIVE_ROW_LIMIT + 1, 513
    rng = torch.Generator().manual_seed(48118)
    options = dict(
        group_size=64,
        activation_bits=bits,
        activation_mode=mode,
        residual_columns=(2, 17, 512),
    )
    first = PackedProjection.from_weight(
        torch.randn(55, inputs, generator=rng),
        bias=torch.randn(55, generator=rng),
        bits=bits,
        **options,
    )
    second = PackedProjection.from_weight(
        torch.randn(23, inputs, generator=rng),
        bits=8 if bits == 4 and mode != "min-offset" else bits,
        sparsity=layout,
        **options,
    )
    layers = {"query": first, "key": second}
    values = torch.randn(rows, inputs, generator=rng) + 0.625
    values[:, (2, 17, 512)] = 10000
    snapshot = first.prepare_activations(values)
    with monkeypatch.context() as torch_only:
        torch_only.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        torch_only.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        expected = run_projections(layers, values)

    native = projection.native_activation_groups
    calls = []

    def track(source, geometry, included, *, packed):
        grouped = native(source, geometry, included, packed=packed)
        assert grouped is not None
        calls.append((source.shape, packed, grouped[0].dtype, grouped[0].shape))
        return grouped

    monkeypatch.setattr(projection, "native_activation_groups", track)
    _exact(run_projections(layers, values), expected)
    assert calls == [((rows, inputs), False, torch.int8, (rows, 9, 64))]
    calls.clear()
    _exact(run_projections(layers, snapshot), expected)
    assert not calls


@pytest.mark.parametrize(
    ("rows", "inputs", "staged"),
    [(512, 512, True), (513, 512, False), (129, 65, False)],
)
def test_native_staging_respects_the_raw_activation_work_budget(
    monkeypatch, rows, inputs, staged
):
    rng = torch.Generator().manual_seed(41586)
    layer = PackedProjection.from_weight(
        torch.randn(33, inputs, generator=rng),
        group_size=64,
        activation_mode="affine",
    )
    values = torch.randn(rows, inputs, generator=rng)
    with monkeypatch.context() as torch_only:
        torch_only.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        torch_only.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        expected = layer(values)
    original = projection.native_activation_groups
    packed_flags = []

    def trace(source, geometry, included, *, packed):
        packed_flags.append(packed)
        return original(source, geometry, included, packed=packed)

    monkeypatch.setattr(projection, "native_activation_groups", trace)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert packed_flags == ([False] if staged else [])


def test_native_staging_preserves_ambiguous_minimum_offset_fallback(monkeypatch):
    rows = _cpu._NATIVE_ROW_LIMIT + 1
    layer = PackedProjection.from_weight(
        torch.eye(257)[:17], bits=4, group_size=32, activation_mode="min-offset"
    )
    values = torch.ones(rows, 257)
    values[0, 1], values[0, 2] = 0.0, -0.0
    with monkeypatch.context() as torch_only:
        torch_only.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        expected = layer(values)
    kernel = _cpu._NATIVE_MIN_OFFSET
    attempts = []

    def invoke(*arguments):
        result = kernel(*arguments)
        attempts.append(result)
        return result

    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", invoke)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert attempts == [False]
