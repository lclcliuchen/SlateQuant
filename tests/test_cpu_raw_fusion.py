"""Check the fused raw-activation native projection path."""

import numpy as np
import pytest
import torch

from slatequant import PackedProjection, _cpu, run_projections

native = pytest.importorskip("slatequant._native_cpu")
pytestmark = pytest.mark.skipif(
    any(
        getattr(_cpu, name) is None
        for name in (
            "_NATIVE_RAW_ROWS",
            "_NATIVE_RAW_AFFINE_ROWS",
            "_NATIVE_RAW_ROWS4",
            "_NATIVE_RAW_AFFINE_ROWS4",
            "_NATIVE_RAW_BANK",
            "_NATIVE_RAW_AFFINE_BANK",
            "_NATIVE_RAW_BANK4",
            "_NATIVE_RAW_AFFINE_BANK4",
        )
    ),
    reason="Fused raw projection kernels are unavailable",
)

SPARSE_RAW_NAMES = (
    "_NATIVE_RAW_SPARSE_ROWS",
    "_NATIVE_RAW_SPARSE_AFFINE_ROWS",
    "_NATIVE_RAW_SPARSE_ROWS4",
    "_NATIVE_RAW_SPARSE_AFFINE_ROWS4",
    "_NATIVE_RAW_SPARSE_BANK",
    "_NATIVE_RAW_SPARSE_AFFINE_BANK",
    "_NATIVE_RAW_SPARSE_BANK4",
    "_NATIVE_RAW_SPARSE_AFFINE_BANK4",
)
sparse_native = pytest.mark.skipif(
    any(getattr(_cpu, name) is None for name in SPARSE_RAW_NAMES),
    reason="Fused 2:4 raw projection kernels are unavailable",
)


@pytest.mark.parametrize(
    ("mode", "rows", "inputs", "outputs", "bits", "group_size", "columns"),
    [
        (mode, 1, 37, 7, 4, 16, ())
        for mode in ("symmetric", "affine")
    ]
    + [
        (mode, 2, 64, 33, 8, 32, ())
        for mode in ("symmetric", "affine")
    ]
    + [
        (mode, 5, 257, 70, 4, 128, ())
        for mode in ("symmetric", "affine")
    ]
    + [
        (mode, 8, 512, 64, 4, 256, ())
        for mode in ("symmetric", "affine")
    ]
    + [
        (mode, 3, 66, 40, 8, 33, ())
        for mode in ("symmetric", "affine")
    ]
    + [
        (mode, 6, 129, 19, 4, 64, (2, 17))
        for mode in ("symmetric", "affine")
    ],
)
def test_fused_raw_rows_match_portable_projection(
    monkeypatch, mode, rows, inputs, outputs, bits, group_size, columns
):
    rng = torch.Generator().manual_seed(81731)
    options = {
        "bits": bits,
        "group_size": group_size,
        "activation_mode": mode,
    }
    if columns:
        options["residual_columns"] = columns
    layer = PackedProjection.from_weight(
        torch.randn(outputs, inputs, generator=rng), **options
    )
    values = torch.randn(rows, inputs, generator=rng)
    name = "_NATIVE_RAW_ROWS" if mode == "symmetric" else "_NATIVE_RAW_AFFINE_ROWS"
    kernel = getattr(_cpu, name)
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_RAW_ROWS", None)
        portable.setattr(_cpu, "_NATIVE_RAW_AFFINE_ROWS", None)
        expected = layer(values)

    calls = []

    def track(*arguments):
        calls.append(arguments[-2])
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = layer(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert calls == [rows]


@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_fused_raw_rows_reject_nonfinite_activations(mode):
    layer = PackedProjection.from_weight(
        torch.randn(11, 65, generator=torch.Generator().manual_seed(4417)),
        bits=4,
        group_size=32,
        activation_mode=mode,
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


@pytest.mark.parametrize("mode", ["symmetric", "affine"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("rows", [1, 3, 8])
def test_fused_raw_bank_rows_match_portable_projection(
    monkeypatch, mode, bits, rows
):
    rng = torch.Generator().manual_seed(58201)
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 67, generator=rng),
            bits=bits,
            group_size=32,
            activation_mode=mode,
        )
        for name, outputs in (("query", 31), ("key", 17), ("value", 5))
    }
    values = torch.randn(rows, 67, generator=rng)
    with monkeypatch.context() as portable:
        for name in (
            "_NATIVE_RAW_ROWS",
            "_NATIVE_RAW_AFFINE_ROWS",
            "_NATIVE_RAW_BANK",
            "_NATIVE_RAW_AFFINE_BANK",
        ):
            portable.setattr(_cpu, name, None)
        expected = run_projections(layers, values)

    name = "_NATIVE_RAW_BANK" if mode == "symmetric" else "_NATIVE_RAW_AFFINE_BANK"
    kernel = getattr(_cpu, name)
    calls = []

    def track(*arguments):
        calls.append(arguments[-3])
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = run_projections(layers, values)
    for key in layers:
        assert torch.equal(
            actual[key].view(torch.int32), expected[key].view(torch.int32)
        )
    assert calls == [rows]


@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_fused_raw_bank_rejects_nonfinite_activations(mode):
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 19, generator=torch.Generator().manual_seed(1103)),
            bits=4,
            group_size=16,
            activation_mode=mode,
        )
        for name, outputs in (("query", 7), ("key", 5))
    }
    values = torch.randn(3, 19, generator=torch.Generator().manual_seed(99))
    values[1, 4] = float("nan")
    with pytest.raises(ValueError, match="Activations must be finite in float32"):
        run_projections(layers, values)


@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_fused_raw_four_bit_rows_match_portable_projection(monkeypatch, mode):
    rng = torch.Generator().manual_seed(31007)
    layer = PackedProjection.from_weight(
        torch.randn(29, 67, generator=rng),
        bits=4,
        group_size=32,
        activation_bits=4,
        activation_mode=mode,
    )
    values = torch.randn(5, 67, generator=rng)
    with monkeypatch.context() as portable:
        for name in (
            "_NATIVE_RAW_ROWS",
            "_NATIVE_RAW_AFFINE_ROWS",
            "_NATIVE_RAW_ROWS4",
            "_NATIVE_RAW_AFFINE_ROWS4",
            "_NATIVE_RAW_BANK",
            "_NATIVE_RAW_AFFINE_BANK",
            "_NATIVE_RAW_BANK4",
            "_NATIVE_RAW_AFFINE_BANK4",
        ):
            portable.setattr(_cpu, name, None)
        expected = layer(values)

    name = "_NATIVE_RAW_ROWS4" if mode == "symmetric" else "_NATIVE_RAW_AFFINE_ROWS4"
    kernel = getattr(_cpu, name)
    calls = []

    def track(*arguments):
        calls.append(arguments[-2])
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = layer(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert calls == [5]


@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_fused_raw_four_bit_bank_matches_portable_projection(monkeypatch, mode):
    rng = torch.Generator().manual_seed(7733)
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 67, generator=rng),
            bits=4,
            group_size=32,
            activation_bits=4,
            activation_mode=mode,
        )
        for name, outputs in (("query", 29), ("key", 13), ("value", 5))
    }
    values = torch.randn(5, 67, generator=rng)
    with monkeypatch.context() as portable:
        for name in (
            "_NATIVE_RAW_ROWS",
            "_NATIVE_RAW_AFFINE_ROWS",
            "_NATIVE_RAW_ROWS4",
            "_NATIVE_RAW_AFFINE_ROWS4",
            "_NATIVE_RAW_BANK",
            "_NATIVE_RAW_AFFINE_BANK",
            "_NATIVE_RAW_BANK4",
            "_NATIVE_RAW_AFFINE_BANK4",
        ):
            portable.setattr(_cpu, name, None)
        expected = run_projections(layers, values)

    name = "_NATIVE_RAW_BANK4" if mode == "symmetric" else "_NATIVE_RAW_AFFINE_BANK4"
    kernel = getattr(_cpu, name)
    calls = []

    def track(*arguments):
        calls.append(arguments[-3])
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = run_projections(layers, values)
    for key in layers:
        assert torch.equal(
            actual[key].view(torch.int32), expected[key].view(torch.int32)
        )
    assert calls == [5]


@sparse_native
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("rows", [1, 3, 6])
def test_fused_raw_sparse_rows_match_portable_projection(
    monkeypatch, mode, bits, activation_bits, rows
):
    rng = torch.Generator().manual_seed(24017)
    layer = PackedProjection.from_weight(
        torch.randn(29, 67, generator=rng),
        bits=bits,
        activation_bits=activation_bits,
        group_size=32,
        activation_mode=mode,
        sparsity="2:4",
    )
    values = torch.randn(rows, 67, generator=rng)
    with monkeypatch.context() as portable:
        for name in SPARSE_RAW_NAMES:
            portable.setattr(_cpu, name, None)
        expected = layer(values)

    prefix = "_NATIVE_RAW_SPARSE_AFFINE" if mode == "affine" else "_NATIVE_RAW_SPARSE"
    name = f"{prefix}_ROWS4" if activation_bits == 4 else f"{prefix}_ROWS"
    kernel = getattr(_cpu, name)
    calls = []

    def track(*arguments):
        calls.append((arguments[-2], arguments[-3]))
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = layer(values)
    assert torch.equal(
        actual.contiguous().view(torch.int32),
        expected.contiguous().view(torch.int32),
    )
    assert calls == [(rows, bits)]


@sparse_native
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_fused_raw_sparse_rows_match_with_bias_and_residuals(monkeypatch, mode):
    rng = torch.Generator().manual_seed(33179)
    layer = PackedProjection.from_weight(
        torch.randn(19, 133, generator=rng),
        bias=torch.randn(19, generator=rng),
        bits=4,
        activation_bits=4,
        group_size=64,
        activation_mode=mode,
        residual_columns=(2, 17),
        sparsity="2:4",
    )
    values = torch.randn(4, 133, generator=rng)
    with monkeypatch.context() as portable:
        for name in SPARSE_RAW_NAMES:
            portable.setattr(_cpu, name, None)
        expected = layer(values)

    name = (
        "_NATIVE_RAW_SPARSE_AFFINE_ROWS4"
        if mode == "affine"
        else "_NATIVE_RAW_SPARSE_ROWS4"
    )
    kernel = getattr(_cpu, name)
    calls = []

    def track(*arguments):
        calls.append(arguments[-1])
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = layer(values)
    assert torch.equal(
        actual.contiguous().view(torch.int32),
        expected.contiguous().view(torch.int32),
    )
    assert calls == [0]


@sparse_native
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_fused_raw_sparse_rows_reject_nonfinite_activations(mode):
    layer = PackedProjection.from_weight(
        torch.randn(11, 65, generator=torch.Generator().manual_seed(4417)),
        bits=4,
        group_size=32,
        activation_mode=mode,
        sparsity="2:4",
    )
    values = torch.randn(3, 65, generator=torch.Generator().manual_seed(912))
    values[1, 7] = float("nan")
    with pytest.raises(ValueError, match="Activations must be finite in float32"):
        layer(values)


@sparse_native
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("rows", [1, 5])
def test_fused_raw_sparse_bank_rows_match_portable_projection(
    monkeypatch, mode, bits, activation_bits, rows
):
    rng = torch.Generator().manual_seed(58201)
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 67, generator=rng),
            bits=bits,
            activation_bits=activation_bits,
            group_size=32,
            activation_mode=mode,
            sparsity="2:4",
        )
        for name, outputs in (("query", 29), ("key", 13), ("value", 5))
    }
    values = torch.randn(rows, 67, generator=rng)
    with monkeypatch.context() as portable:
        for name in SPARSE_RAW_NAMES:
            portable.setattr(_cpu, name, None)
        expected = run_projections(layers, values)

    prefix = "_NATIVE_RAW_SPARSE_AFFINE" if mode == "affine" else "_NATIVE_RAW_SPARSE"
    name = f"{prefix}_BANK4" if activation_bits == 4 else f"{prefix}_BANK"
    kernel = getattr(_cpu, name)
    calls = []

    def track(*arguments):
        calls.append((arguments[-3], arguments[-2]))
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = run_projections(layers, values)
    for key in layers:
        assert torch.equal(
            actual[key].contiguous().view(torch.int32),
            expected[key].contiguous().view(torch.int32),
        )
    assert calls == [(rows, bits)]


@sparse_native
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_fused_raw_sparse_bank_rejects_nonfinite_activations(mode):
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 19, generator=torch.Generator().manual_seed(1103)),
            bits=4,
            group_size=16,
            activation_mode=mode,
            sparsity="2:4",
        )
        for name, outputs in (("query", 7), ("key", 5))
    }
    values = torch.randn(3, 19, generator=torch.Generator().manual_seed(99))
    values[1, 4] = float("nan")
    with pytest.raises(ValueError, match="Activations must be finite in float32"):
        run_projections(layers, values)


@sparse_native
def test_fused_raw_sparse_kernel_rejects_bad_masks_before_writes():
    rng = np.random.default_rng(631)
    inputs = 64
    layer = PackedProjection.from_weight(
        torch.eye(inputs),
        bits=4,
        activation_bits=4,
        group_size=32,
        activation_mode="affine",
        sparsity="2:4",
    )
    activations = rng.standard_normal((1, inputs)).astype(np.float32)
    weights = layer.codes.detach().contiguous().numpy()
    masks = layer.masks.detach().contiguous().numpy().copy()
    masks[-1, -1, -1] = 0
    scales = layer.scales.detach().contiguous().numpy()
    result = np.full((1, inputs), 17.0, dtype=np.float64)
    original = result.copy()
    with pytest.raises(ValueError, match="Sparse masks"):
        native.project_raw_sparse_affine_row4(
            activations,
            weights,
            masks,
            scales,
            result,
            inputs,
            inputs,
            2,
            32,
            4,
            1,
        )
    np.testing.assert_array_equal(result, original)


@sparse_native
def test_fused_raw_sparse_kernel_rejects_unaligned_groups():
    activations = np.ones((1, 66), dtype=np.float32)
    weights = np.full((1, 2, 1), 0x33, dtype=np.uint8)
    masks = np.full((1, 2, 1), 0x33, dtype=np.uint8)
    scales = np.ones((1, 2), dtype=np.float32)
    result = np.zeros((1, 1), dtype=np.float64)
    with pytest.raises(ValueError, match="geometry"):
        native.project_raw_sparse_symmetric_row(
            activations,
            weights,
            masks,
            scales,
            result,
            66,
            1,
            2,
            33,
            4,
            1,
        )


@sparse_native
def test_fused_raw_sparse_kernel_rejects_overlapping_masks_and_result():
    storage = bytearray(64)
    activations = np.ones((1, 4), dtype=np.float32)
    weights = np.full((1, 1, 1), 0x33, dtype=np.uint8)
    masks = np.frombuffer(storage, dtype=np.uint8, count=1).reshape(1, 1, 1)
    scales = np.ones((1, 1), dtype=np.float32)
    result = np.frombuffer(storage, dtype=np.float64, count=1).reshape(1, 1)
    with pytest.raises(ValueError, match="overlaps an input"):
        native.project_raw_sparse_symmetric_row(
            activations,
            weights,
            masks,
            scales,
            result,
            4,
            1,
            1,
            4,
            4,
            1,
        )


@sparse_native
def test_fused_raw_sparse_bank_rejects_bad_masks_before_writes():
    rng = np.random.default_rng(521)
    layers = [
        PackedProjection.from_weight(
            torch.eye(19),
            bits=4,
            activation_bits=4,
            group_size=16,
            activation_mode="symmetric",
            sparsity="2:4",
        )
        for _ in range(2)
    ]
    inputs, groups, width = 19, 2, 16
    activations = rng.standard_normal((2, inputs)).astype(np.float32)
    weights = [layer.codes.detach().contiguous().numpy() for layer in layers]
    masks = [layer.masks.detach().contiguous().numpy().copy() for layer in layers]
    masks[1][-1, -1, -1] = 0
    scales = [layer.scales.detach().contiguous().numpy() for layer in layers]
    results = [np.full((2, 19), 5.0, dtype=np.float64) for _ in layers]
    originals = [result.copy() for result in results]
    with pytest.raises(ValueError, match="Sparse masks"):
        native.project_raw_sparse_symmetric_bank4(
            activations,
            weights,
            masks,
            scales,
            results,
            [19, 19],
            inputs,
            groups,
            width,
            2,
            4,
            0,
        )
    for result, original in zip(results, originals, strict=True):
        np.testing.assert_array_equal(result, original)


@sparse_native
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("rows", [1, 5])
def test_fused_raw_mixed_bank_rows_match_portable_projection(
    monkeypatch, mode, bits, activation_bits, rows
):
    rng = torch.Generator().manual_seed(91307)
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 67, generator=rng),
            bits=bits,
            activation_bits=activation_bits,
            group_size=32,
            activation_mode=mode,
            sparsity=layout,
        )
        for name, outputs, layout in (
            ("query", 29, "dense"),
            ("key", 13, "2:4"),
            ("value", 5, "dense"),
        )
    }
    values = torch.randn(rows, 67, generator=rng)
    with monkeypatch.context() as portable:
        for name in SPARSE_RAW_NAMES:
            portable.setattr(_cpu, name, None)
        expected = run_projections(layers, values)

    prefix = "_NATIVE_RAW_SPARSE_AFFINE" if mode == "affine" else "_NATIVE_RAW_SPARSE"
    name = f"{prefix}_BANK4" if activation_bits == 4 else f"{prefix}_BANK"
    kernel = getattr(_cpu, name)
    calls = []

    def track(*arguments):
        calls.append(
            (
                arguments[-3],
                arguments[-2],
                tuple(mask is None for mask in arguments[2]),
            )
        )
        return kernel(*arguments)

    monkeypatch.setattr(_cpu, name, track)
    actual = run_projections(layers, values)
    for key in layers:
        assert torch.equal(
            actual[key].contiguous().view(torch.int32),
            expected[key].contiguous().view(torch.int32),
        )
    assert calls == [(rows, bits, (True, False, True))]


@sparse_native
def test_fused_raw_mixed_bank_rejects_bad_masks_before_writes():
    rng = np.random.default_rng(947)
    layers = [
        PackedProjection.from_weight(
            torch.eye(19),
            bits=4,
            activation_bits=4,
            group_size=16,
            activation_mode="symmetric",
            sparsity=layout,
        )
        for layout in ("dense", "2:4")
    ]
    inputs, groups, width = 19, 2, 16
    activations = rng.standard_normal((2, inputs)).astype(np.float32)
    weights = [layer.codes.detach().contiguous().numpy() for layer in layers]
    masks = layers[1].masks.detach().contiguous().numpy().copy()
    masks[-1, -1, -1] = 0
    scales = [layer.scales.detach().contiguous().numpy() for layer in layers]
    results = [np.full((2, 19), 5.0, dtype=np.float64) for _ in layers]
    originals = [result.copy() for result in results]
    with pytest.raises(ValueError, match="Sparse masks"):
        native.project_raw_sparse_symmetric_bank4(
            activations,
            weights,
            [None, masks],
            scales,
            results,
            [19, 19],
            inputs,
            groups,
            width,
            2,
            4,
            0,
        )
    for result, original in zip(results, originals, strict=True):
        np.testing.assert_array_equal(result, original)
