"""Check bounded native quantization before large Torch projection products."""

import numpy as np
import pytest
import torch

from slatequant import PackedProjection, _cpu, projection, run_projections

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
def test_large_raw_banks_stage_native_code_buffers_in_row_tiles(
    monkeypatch, mode, bits, layout
):
    for name in (
        "_NATIVE_RAW_ROWS",
        "_NATIVE_RAW_AFFINE_ROWS",
        "_NATIVE_RAW_ROWS4",
        "_NATIVE_RAW_AFFINE_ROWS4",
        "_NATIVE_RAW_BANK",
        "_NATIVE_RAW_AFFINE_BANK",
        "_NATIVE_RAW_BANK4",
        "_NATIVE_RAW_AFFINE_BANK4",
        "_NATIVE_RAW_SPARSE_ROWS",
        "_NATIVE_RAW_SPARSE_AFFINE_ROWS",
        "_NATIVE_RAW_SPARSE_ROWS4",
        "_NATIVE_RAW_SPARSE_AFFINE_ROWS4",
        "_NATIVE_RAW_SPARSE_BANK",
        "_NATIVE_RAW_SPARSE_AFFINE_BANK",
        "_NATIVE_RAW_SPARSE_BANK4",
        "_NATIVE_RAW_SPARSE_AFFINE_BANK4",
        "_NATIVE_RAW_MIN_OFFSET",
        "_NATIVE_RAW_MIN_OFFSET_BANK",
    ):
        monkeypatch.setattr(_cpu, name, None)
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

    def track(source, geometry, included, *, packed, arrays=False):
        grouped = native(source, geometry, included, packed=packed, arrays=arrays)
        assert grouped is not None
        calls.append((source.shape, packed, grouped[0].dtype, grouped[0].shape))
        return grouped

    monkeypatch.setattr(projection, "native_activation_groups", track)
    _exact(run_projections(layers, values), expected)
    packed = bits == 4 and layout == "dense"
    storage_bits = 4 if packed else 8
    code_width = (64 * storage_bits + 7) // 8
    dtype = np.uint8 if packed else np.int8
    limit = _cpu._NATIVE_ROW_LIMIT
    assert calls == [
        ((chunk, inputs), packed, dtype, (chunk, 9, code_width))
        for chunk in (limit, rows - limit)
    ]
    calls.clear()
    _exact(run_projections(layers, snapshot), expected)
    assert not calls


def test_single_native_row_tile_skips_output_concatenation(monkeypatch):
    rng = torch.Generator().manual_seed(29514)
    layer = PackedProjection.from_weight(
        torch.randn(17, 65, generator=rng), bits=4, group_size=32
    )
    values = torch.randn(4, 65, generator=rng)

    def unexpected(*args, **kwargs):
        raise AssertionError("single native row tile was concatenated")

    monkeypatch.setattr(projection.torch, "cat", unexpected)
    result = layer(values)
    assert result.shape == (4, 17)


@pytest.mark.parametrize(
    ("rows", "inputs", "width", "mode", "staged_widths"),
    [
        (512, 512, 64, "affine", [512]),
        (513, 513, 64, "affine", [448, 65]),
        (513, 449, 64, "affine", [448]),
        (513, 512, 64, "symmetric", []),
        (257, 1025, 1024, "affine", []),
        (129, 65, 64, "affine", []),
    ],
)
def test_native_staging_respects_the_raw_activation_work_budget(
    monkeypatch, rows, inputs, width, mode, staged_widths
):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    rng = torch.Generator().manual_seed(41586)
    layer = PackedProjection.from_weight(
        torch.randn(33, inputs, generator=rng),
        group_size=width,
        activation_mode=mode,
    )
    values = torch.randn(rows, inputs, generator=rng)
    with monkeypatch.context() as torch_only:
        torch_only.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        torch_only.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        expected = layer(values)
    original = projection.native_activation_groups
    observed_widths = []

    def trace(source, geometry, included, *, packed, arrays=False):
        assert not packed
        assert rows * geometry.groups * geometry.stored_width <= 262144
        observed_widths.append(source.shape[1])
        return original(source, geometry, included, packed=packed, arrays=arrays)

    monkeypatch.setattr(projection, "native_activation_groups", trace)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert observed_widths == staged_widths


@pytest.mark.parametrize("windowed", [False, True])
def test_native_staging_preserves_ambiguous_minimum_offset_fallback(
    monkeypatch, windowed
):
    if windowed:
        rows, inputs, width = 513, 513, 64
        columns = (3, 447, 448, 512)
        expected_attempts = [(448, False), (65, True)]
    else:
        rows, inputs, width = _cpu._NATIVE_ROW_LIMIT + 1, 257, 32
        columns = (3, 256)
        expected_attempts = [(inputs, False)]
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    rng = torch.Generator().manual_seed(26841)
    layer = PackedProjection.from_weight(
        torch.randn(17, inputs, generator=rng),
        bits=4,
        group_size=width,
        activation_mode="min-offset",
        residual_columns=columns,
    )
    values = torch.ones(rows, inputs)
    values[0, 1], values[0, 2] = 0.0, -0.0
    values[:, columns] = 12000
    with monkeypatch.context() as torch_only:
        torch_only.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        expected = layer(values)
    kernel = _cpu._NATIVE_MIN_OFFSET
    attempts = []

    def invoke(*arguments):
        result = kernel(*arguments)
        attempts.append((arguments[0].shape[1], result))
        return result

    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", invoke)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert attempts == expected_attempts
