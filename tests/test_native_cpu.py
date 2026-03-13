import numpy as np
import pytest
import torch

from slatequant import PackedProjection, _cpu, projection, run_projections

native = pytest.importorskip("slatequant._native_cpu")


@pytest.mark.parametrize("count", [1, 3, 4, 5, 31, 32, 33, 65, 257])
def test_native_finiteness_classifies_float32_bits_without_modification(count):
    words = np.array(
        [0, 0x80000000, 1, 0x80000001, 0x00800000, 0x80800000, 0x7F7FFFFF, 0xFF7FFFFF],
        dtype=np.uint32,
    )
    values = np.resize(words, count).view(np.float32)
    values.flags.writeable = False
    assert native.finite_float32(values, count)
    for index in (0, count // 2, count - 1):
        for word in (0x7F800000, 0xFF800000, 0x7F800001, 0xFFC00000):
            invalid = values.copy().view(np.uint32)
            invalid[index] = word
            assert not native.finite_float32(invalid.view(np.float32), count)
            expected = values.copy().view(np.uint32)
            expected[index] = word
            np.testing.assert_array_equal(invalid, expected)


def test_native_finiteness_rejects_incompatible_buffers():
    values = np.arange(16, dtype=np.float32)
    for invalid, count in (
        (values.astype(np.float64), 16),
        (values, 17),
        (values.reshape(4, 4), 16),
    ):
        with pytest.raises(ValueError, match="shape or format"):
            native.finite_float32(invalid, count)
    with pytest.raises((BufferError, ValueError)):
        native.finite_float32(values[::2], 8)


def test_native_float_validation_preserves_storage_and_cast_checks(monkeypatch):
    values = torch.arange(256.0, requires_grad=True).reshape(4, 64)
    storage = values.untyped_storage()
    calls = []

    def track(array, count):
        calls.append((array.ctypes.data, count))
        return native.finite_float32(array, count)

    monkeypatch.setattr(_cpu, "_NATIVE_FINITE_FLOAT32", track)
    validated = projection._finite_float(values, "Activations")
    assert calls == [(values.data_ptr(), 256)]
    assert validated.data_ptr() == values.data_ptr() and not validated.requires_grad
    assert storage.resizable()

    invalid = torch.ones((4, 64), dtype=torch.float64)
    invalid[-1, -1] = torch.finfo(torch.float64).max
    with pytest.raises(ValueError, match="Activations must be finite in float32"):
        projection._finite_float(invalid, "Activations")
    assert len(calls) == 2


def test_native_float_validation_uses_torch_for_other_layouts(monkeypatch):
    class TensorSubclass(torch.Tensor):
        pass

    def unexpected(*args):
        pytest.fail("Validation should preserve the Torch tensor contract")

    monkeypatch.setattr(_cpu, "_NATIVE_FINITE_FLOAT32", unexpected)
    source = torch.arange(256.0).reshape(4, 64)
    for values in (
        source[:0],
        source[:1],
        source.T,
        torch._neg_view(source),
        source.as_subclass(TensorSubclass),
    ):
        actual = projection._finite_float(values, "Activations")
        assert type(actual) is type(values)
        assert actual.stride() == values.stride()
        assert torch.equal(actual, values)

    def unavailable(tensor):
        raise BufferError("DLPack export is unavailable")

    monkeypatch.setattr(_cpu.np, "from_dlpack", unavailable)
    assert torch.equal(projection._finite_float(source, "Activations"), source)


def _pack_nibbles(values):
    if values.shape[-1] % 2:
        values = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(0, 1)])
    nibbles = values.astype(np.int16) % 16
    return (nibbles[..., ::2] + 16 * nibbles[..., 1::2]).astype(np.uint8)


def _quantization_outputs(values, width, bits, affine):
    rows, inputs = values.shape
    groups = (inputs + width - 1) // width
    code_shape = (rows, groups, (width * bits + 7) // 8)
    codes = np.full(code_shape, 31, dtype=np.uint8 if bits == 4 else np.int8)
    scales = np.full((rows, groups), 17.5, dtype=np.float32)
    shifts = np.full((rows, groups), 22, dtype=np.int32) if affine else None
    return codes, scales, shifts


@pytest.mark.parametrize(("inputs", "width"), [(1, 1), (67, 33), (133, 65), (153, 64)])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("affine", [False, True])
def test_native_quantizer_matches_independent_codes_scales_and_rounding(
    inputs, width, bits, affine
):
    rows = 5
    rng = np.random.default_rng(471)
    values = rng.standard_normal((rows, inputs), dtype=np.float32)
    groups = (inputs + width - 1) // width
    shift = 1 << (bits - 1)
    maximum = np.finfo(np.float32).max
    smallest = np.finfo(np.float32).tiny
    values[0, 0], values[0, -1] = -maximum, maximum
    if width > 1:
        values[0, 1] = maximum
    values[1].fill(0)
    values[2].fill(0)
    values[3].fill(0)
    values[3, 0] = np.nextafter(np.float32(0), np.float32(1))
    if inputs >= 6:
        values[2, :6] = [
            1 - shift,
            -1.5,
            -0.5,
            0.5,
            1.5,
            shift if affine else shift - 1,
        ]
    original = values.copy()
    grouped = np.pad(values, ((0, 0), (0, groups * width - inputs))).reshape(
        rows, groups, width
    )
    if affine:
        lower = np.minimum(grouped.min(axis=-1).astype(np.float64), 0)
        upper = np.maximum(grouped.max(axis=-1).astype(np.float64), 0)
        limit = 2 * shift - 1
        span = upper - lower
        scales = np.where(span == 0, 1.0, np.maximum(span / limit, smallest)).astype(
            np.float32
        )
        zero = np.where(span == 0, shift, np.rint(-lower / scales).clip(0, limit))
        rounded = np.rint(grouped.astype(np.float64) / scales[..., None])
        expected = (rounded + zero[..., None]).clip(0, limit) - shift
        signed_zero = (zero - shift).astype(np.int32)
    else:
        limit = shift - 1
        peak = np.abs(grouped).max(axis=-1)
        scales = np.where(
            peak == 0, np.float32(1), np.maximum(peak / np.float32(limit), smallest)
        )
        expected = np.rint(grouped / scales[..., None]).clip(-limit, limit)

    codes, actual_scales, offsets = _quantization_outputs(values, width, bits, affine)
    native.quantize_activations(
        values, codes, actual_scales, offsets, rows, inputs, groups, width, bits, affine
    )
    signed = expected.astype(np.int8)
    np.testing.assert_array_equal(codes, _pack_nibbles(signed) if bits == 4 else signed)
    np.testing.assert_array_equal(actual_scales.view(np.int32), scales.view(np.int32))
    if affine:
        np.testing.assert_array_equal(offsets, signed_zero)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("rows", [511, 512, 513])
def test_native_quantizer_cache_boundary_matches_chunked_rows(rows):
    inputs, width, groups = 63, 4, 16
    rng = np.random.default_rng(8123)
    values = rng.standard_normal((rows, inputs), dtype=np.float32)
    for bits, storage_bits, affine in (
        (4, 4, False),
        (4, 4, True),
        (8, 8, True),
    ):
        actual = _quantization_outputs(values, width, storage_bits, affine)
        native.quantize_activations(
            values, *actual, rows, inputs, groups, width, bits, affine, storage_bits
        )
        chunks = []
        for start in range(0, rows, 17):
            chunk = values[start : start + 17]
            outputs = _quantization_outputs(chunk, width, storage_bits, affine)
            native.quantize_activations(
                chunk,
                *outputs,
                chunk.shape[0],
                inputs,
                groups,
                width,
                bits,
                affine,
                storage_bits,
            )
            chunks.append(outputs)
        for index, combined in enumerate(actual):
            if combined is None:
                assert all(part[index] is None for part in chunks)
                continue
            expected = np.concatenate(
                [part[index] for part in chunks], axis=0
            )
            np.testing.assert_array_equal(
                combined.view(np.uint8), expected.view(np.uint8)
            )


@pytest.mark.parametrize("rows", [511, 512, 513])
def test_native_quantizer_cache_boundary_zeroes_residual_columns(rows):
    inputs, width, groups = 63, 4, 16
    columns = (0, 15, 62)
    rng = np.random.default_rng(9317)
    values = rng.standard_normal((rows, inputs), dtype=np.float32)
    values[:, columns] = 70000.0
    original = values.copy()
    included = np.ones(inputs, dtype=np.bool_)
    included[list(columns)] = False
    actual = _quantization_outputs(values, width, 4, True)
    native.quantize_activations(
        values, *actual, rows, inputs, groups, width, 4, True, 4, included
    )
    zeroed = np.where(included, values, np.float32(0))
    chunks = []
    for start in range(0, rows, 17):
        chunk = zeroed[start : start + 17]
        outputs = _quantization_outputs(chunk, width, 4, True)
        native.quantize_activations(
            chunk,
            *outputs,
            chunk.shape[0],
            inputs,
            groups,
            width,
            4,
            True,
            4,
        )
        chunks.append(outputs)
    for index, combined in enumerate(actual):
        expected = np.concatenate([part[index] for part in chunks], axis=0)
        np.testing.assert_array_equal(
            combined.view(np.uint8), expected.view(np.uint8)
        )
    np.testing.assert_array_equal(values.view(np.uint32), original.view(np.uint32))


@pytest.mark.parametrize("rows", [511, 512, 513])
def test_native_quantizer_cache_boundary_rejects_nonfinite_atomically(rows):
    inputs, width, groups = 63, 4, 16
    values = np.ones((rows, inputs), dtype=np.float32)
    values[-1, -1] = np.inf
    buffers = _quantization_outputs(values, width, 4, True)
    originals = [array.copy() for array in buffers]
    with pytest.raises(ValueError, match="^Activations must be finite in float32$"):
        native.quantize_activations(
            values, *buffers, rows, inputs, groups, width, 4, True, 4
        )
    for observed, expected in zip(buffers, originals, strict=True):
        np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize("index", [0, 31, 32, 63, 64, 137])
def test_native_quantizers_reject_nonfinite_input_before_any_output(bad_value, index):
    values = np.ones((2, 69), dtype=np.float32)
    values.flat[index] = bad_value
    codes, scales, zeros = _quantization_outputs(values, 32, 4, True)
    minimums = np.full_like(scales, 23.0)
    buffers = codes, scales, zeros, minimums
    originals = [array.copy() for array in buffers]
    message = "^Activations must be finite in float32$"
    with pytest.raises(ValueError, match=message):
        native.quantize_activations(values, codes, scales, zeros, 2, 69, 3, 32, 4, True)
    for actual, expected in zip(buffers, originals, strict=True):
        np.testing.assert_array_equal(actual, expected)

    included = np.ones(69, dtype=np.bool_)
    included[index % 69] = False
    with pytest.raises(ValueError, match=message):
        native.quantize_min_offset(values, included, *buffers, 2, 69, 3, 32, 4, False)
    for actual, expected in zip(buffers, originals, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_native_quantizer_rejects_overlapping_writable_buffers():
    values = np.ones((2, 9), dtype=np.float32)
    codes, scales, _ = _quantization_outputs(values, 8, 4, True)
    expected = (codes.copy(), scales.copy())
    with pytest.raises(ValueError, match="overlap"):
        native.quantize_activations(
            values, codes, scales, scales.view(np.int32), 2, 9, 2, 8, 4, True
        )
    np.testing.assert_array_equal(codes, expected[0])
    np.testing.assert_array_equal(scales, expected[1])


@pytest.mark.parametrize("affine", [False, True])
def test_native_quantizer_can_store_a4_codes_in_signed_bytes(affine):
    rng = np.random.default_rng(5493)
    values = rng.standard_normal((5, 71), dtype=np.float32)
    width = 33
    groups = 3
    packed, scales, zeros = _quantization_outputs(values, width, 4, affine)
    native.quantize_activations(
        values, packed, scales, zeros, 5, 71, groups, width, 4, affine
    )
    lanes = np.empty((5, groups, width), dtype=np.int8)
    lane_scales = np.empty_like(scales)
    lane_zeros = np.empty_like(zeros) if affine else None
    native.quantize_activations(
        values, lanes, lane_scales, lane_zeros, 5, 71, groups, width, 4, affine, 8
    )
    expected = np.stack((packed % 16, packed // 16), axis=-1).reshape(5, groups, -1)
    expected = expected[..., :width].astype(np.int8)
    expected[expected >= 8] -= 16
    np.testing.assert_array_equal(lanes, expected)
    np.testing.assert_array_equal(lane_scales.view(np.int32), scales.view(np.int32))
    if affine:
        np.testing.assert_array_equal(lane_zeros, zeros)


def test_native_quantizer_rejects_lossy_activation_storage():
    values = np.ones((2, 9), dtype=np.float32)
    codes, scales, zeros = _quantization_outputs(values, 8, 8, True)
    expected = [array.copy() for array in (codes, scales, zeros)]
    with pytest.raises(ValueError, match="geometry"):
        native.quantize_activations(
            values, codes, scales, zeros, 2, 9, 2, 8, 8, True, 4
        )
    for actual, original in zip((codes, scales, zeros), expected, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize(
    ("inputs", "width", "columns"),
    [
        (133, 65, ()),
        (19, 19, tuple(range(19))),
        (65, 32, tuple(range(32))),
        (133, 65, (0, 64, 65, 130, 132)),
        (1025, 512, (15, 16, 511, 512, 1024)),
    ],
)
@pytest.mark.parametrize(("bits", "storage_bits"), [(4, 4), (4, 8), (8, 8)])
@pytest.mark.parametrize("affine", [False, True])
def test_native_quantizer_zeroes_residuals_without_changing_source(
    inputs, width, columns, bits, storage_bits, affine
):
    rows = 3
    rng = np.random.default_rng(6912)
    values = rng.standard_normal((rows, inputs), dtype=np.float32)
    values[0] += 20
    values[1] -= 20
    values[:, columns] = np.float32(70000)
    original = values.copy()
    included = np.ones(inputs, dtype=np.bool_)
    included[list(columns)] = False
    included.flags.writeable = False
    zeroed = np.where(included, values, np.float32(0))
    actual = _quantization_outputs(values, width, storage_bits, affine)
    expected = _quantization_outputs(values, width, storage_bits, affine)
    groups = (inputs + width - 1) // width
    geometry = (rows, inputs, groups, width, bits, affine, storage_bits)
    native.quantize_activations(zeroed, *expected, *geometry)
    assert native.quantize_activations(values, *actual, *geometry, included) is None
    for observed, reference in zip(actual, expected, strict=True):
        if observed is not None:
            np.testing.assert_array_equal(
                observed.view(np.uint8), reference.view(np.uint8)
            )
    np.testing.assert_array_equal(values.view(np.uint32), original.view(np.uint32))


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("size", "Activation mask"),
        ("stride", None),
        ("dtype", "Activation mask"),
        ("overlap", "Activation buffers overlap"),
        ("columns", "Activation residual geometry"),
        ("width", "Activation residual geometry"),
        ("nonfinite", "Activations must be finite"),
    ],
)
def test_native_quantizer_rejects_invalid_residual_masks_before_writes(
    problem, message
):
    width = native.MAX_ZEROED_GROUP_WIDTH + 1 if problem == "width" else 33
    inputs = max(width, 101)
    values = np.ones((2, inputs), dtype=np.float32)
    buffers = _quantization_outputs(values, width, 4, True)
    originals = [buffer.copy() for buffer in buffers]
    included = np.ones(inputs, dtype=np.bool_)
    included[0] = False
    if problem == "size":
        included = included[:-1]
    elif problem == "stride":
        included = np.ones(2 * inputs, dtype=np.bool_)[::2]
    elif problem == "dtype":
        included = included.astype(np.uint8)
    elif problem == "overlap":
        included = buffers[0].reshape(-1)[:inputs].view(np.bool_)
    elif problem == "columns":
        included[: native.MAX_ZEROED_COLUMNS + 1] = False
    elif problem == "nonfinite":
        values[0, 0] = np.inf
    groups = (inputs + width - 1) // width
    with pytest.raises((ValueError, BufferError), match=message):
        native.quantize_activations(
            values, *buffers, 2, inputs, groups, width, 4, True, 4, included
        )
    for observed, original in zip(buffers, originals, strict=True):
        np.testing.assert_array_equal(observed, original)


def test_native_symmetric_a4_stores_signed_nibbles_and_zero_tail():
    values = np.array([[-7, -6, -1, 0, 1, 2, 6, 7, -3]], dtype=np.float32)
    codes, scales, _ = _quantization_outputs(values, 9, 4, False)
    native.quantize_activations(values, codes, scales, None, 1, 9, 1, 9, 4, False)
    np.testing.assert_array_equal(codes[0, 0], [0xA9, 0x0F, 0x21, 0x76, 0x0D])
    assert scales.item() == 1.0


def _narrow_float32(values, bfloat):
    source = np.asarray(values, dtype=np.float32)
    if not bfloat:
        return source.astype(np.float16).astype(np.float32)
    words = source.view(np.uint32)
    rounded = words + np.uint32(0x7FFF) + (words >> np.uint32(16) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


@pytest.mark.parametrize(("inputs", "width"), [(1, 1), (71, 33), (136, 64)])
@pytest.mark.parametrize(("bits", "storage"), [(4, 4), (4, 8), (8, 8)])
@pytest.mark.parametrize("bfloat", [False, True])
def test_native_min_offset_matches_independent_narrow_rounding(
    inputs, width, bits, storage, bfloat
):
    rng = np.random.default_rng(514982)
    rows = 5
    groups = (inputs + width - 1) // width
    shift = 1 << (bits - 1)
    limit = np.float32(2 * shift - 1)
    included = np.ones(inputs, dtype=np.bool_)
    included[6::13] = False
    included[width : 2 * width] = False
    values = rng.standard_normal((rows, inputs), dtype=np.float32) * 3
    values[1] = np.linspace(1.0001, 1.0003, inputs, dtype=np.float32)
    values[2].fill(np.float32(2**-24))
    values[3].fill(np.float32(-0.0))
    if inputs >= 6:
        values[0, :6] = [1 - shift, -1.5, -0.5, 0.5, 1.5, shift]
    values[:, ~included] = 70000

    signed = np.full((rows, groups, width), -shift, dtype=np.int8)
    expected_scales = np.empty((rows, groups), dtype=np.float32)
    expected_offsets = np.empty_like(expected_scales)
    for row in range(rows):
        for group in range(groups):
            start = group * width
            stop = min(start + width, inputs)
            selected = np.flatnonzero(included[start:stop])
            narrowed = _narrow_float32(values[row, start + selected], bfloat)
            lower = narrowed.min() if narrowed.size else np.float32(0)
            upper = narrowed.max() if narrowed.size else np.float32(0)
            scale = _narrow_float32(
                max((upper - lower) / limit, np.float32(1e-6)), bfloat
            )
            diff = _narrow_float32(narrowed - lower, bfloat)
            quotient = _narrow_float32(diff / scale, bfloat)
            signed[row, group, selected] = np.rint(quotient).clip(0, limit) - shift
            expected_scales[row, group] = scale
            expected_offsets[row, group] = lower

    codes, scales, zeros = _quantization_outputs(values, width, storage, True)
    minimums = np.full_like(scales, 23)
    assert native.quantize_min_offset(
        values,
        included,
        codes,
        scales,
        zeros,
        minimums,
        rows,
        inputs,
        groups,
        width,
        bits,
        bfloat,
        storage,
    )
    np.testing.assert_array_equal(
        codes, _pack_nibbles(signed) if storage == 4 else signed
    )
    np.testing.assert_array_equal(scales.view(np.int32), expected_scales.view(np.int32))
    np.testing.assert_array_equal(
        minimums.view(np.int32), expected_offsets.view(np.int32)
    )
    np.testing.assert_array_equal(zeros, np.full_like(zeros, -shift))


@pytest.mark.parametrize(
    ("low", "high", "bfloat"),
    [(1, 65520, False), (-32768, 32768, False), (-3.38953139e38, 3.38953139e38, True)],
)
def test_native_min_offset_rejects_overflow_without_partial_output(low, high, bfloat):
    values = np.ones((2, 33), dtype=np.float32)
    values[-1, -2:] = low, high
    included = np.ones(33, dtype=np.bool_)
    codes, scales, zeros = _quantization_outputs(values, 17, 4, True)
    minimums = np.full_like(scales, 23)
    outputs = codes, scales, zeros, minimums
    original = tuple(array.copy() for array in outputs)
    with pytest.raises(ValueError, match="finite in"):
        native.quantize_min_offset(values, included, *outputs, 2, 33, 2, 17, 4, bfloat)
    for observed, expected in zip(outputs, original, strict=True):
        np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize(("bfloat", "near_zero"), [(False, 2**-26), (True, 2**-140)])
def test_native_min_offset_preserves_signed_zero_fallback_and_checks_aliases(
    bfloat, near_zero
):
    values = np.ones((2, 17), dtype=np.float32)
    values[-1, -3:-1] = near_zero, -near_zero
    included = np.ones(17, dtype=np.bool_)
    codes, scales, zeros = _quantization_outputs(values, 8, 4, True)
    minimums = np.full_like(scales, 23)
    outputs = codes, scales, zeros, minimums
    original = tuple(array.copy() for array in outputs)
    geometry = 2, 17, 3, 8, 4, bfloat
    with pytest.raises(ValueError, match="overlap"):
        native.quantize_min_offset(
            values, included, codes, scales, zeros, scales, *geometry
        )
    with pytest.raises(ValueError, match="mask"):
        native.quantize_min_offset(values, included.view(np.uint8), *outputs, *geometry)
    assert not native.quantize_min_offset(values, included, *outputs, *geometry)
    for observed, expected in zip(outputs, original, strict=True):
        np.testing.assert_array_equal(observed, expected)


def test_native_min_offset_rejects_nonfinite_source_before_narrowing():
    # Source finiteness takes precedence even when an earlier group overflows.
    values = np.ones((1, 32), dtype=np.float32)
    values[0, 0] = 70000.0
    values[0, 20] = np.nan
    included = np.ones(32, dtype=np.bool_)
    codes, scales, zeros = _quantization_outputs(values, 16, 4, True)
    minimums = np.full_like(scales, 23.0)
    outputs = codes, scales, zeros, minimums
    original = tuple(array.copy() for array in outputs)
    with pytest.raises(ValueError, match="^Activations must be finite in float32$"):
        native.quantize_min_offset(
            values, included, *outputs, 1, 32, 2, 16, 4, False
        )
    for observed, expected in zip(outputs, original, strict=True):
        np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("rows", [511, 512, 513])
def test_native_min_offset_metadata_preserves_group_order_and_atomic_validation(rows):
    # Sixteen groups per row exercise both sides of the 8192-entry cache.
    inputs, groups, width = 63, 16, 4
    grid = np.arange(rows)[:, None] + np.arange(groups)
    expected_scales = (1 + grid % 3).astype(np.float32)
    expected_minimums = (grid - 4).astype(np.float32)
    maxima = expected_minimums + 15 * expected_scales
    values = np.stack((expected_minimums, maxima) * 2, axis=-1).reshape(rows, -1)
    values = np.ascontiguousarray(values[:, :inputs])
    included = np.ones(inputs, dtype=np.bool_)
    included[3::4] = False
    codes, scales, zeros = _quantization_outputs(values, width, 4, True)
    minimums = np.full_like(scales, 23.0)
    outputs = codes, scales, zeros, minimums
    args = values, included, *outputs, rows, inputs, groups, width, 4, False
    original = tuple(array.copy() for array in outputs)
    first_group, last = values[0, :width].copy(), values[-1, -1]
    values[0, :width] = [-(2**-28), 2**-28, 0.0, 15.0]

    assert not native.quantize_min_offset(*args)
    for actual, expected in zip(outputs, original, strict=True):
        np.testing.assert_array_equal(actual, expected)

    values[-1, -1] = 70000.0
    with pytest.raises(
        ValueError, match="^Min-offset activations must stay finite in float16$"
    ):
        native.quantize_min_offset(*args)
    for actual, expected in zip(outputs, original, strict=True):
        np.testing.assert_array_equal(actual, expected)

    values[0, :width], values[-1, -1] = first_group, last
    assert native.quantize_min_offset(*args)
    np.testing.assert_array_equal(scales, expected_scales)
    np.testing.assert_array_equal(minimums, expected_minimums)
    np.testing.assert_array_equal(zeros, np.full_like(zeros, -8))
    np.testing.assert_array_equal(codes, np.broadcast_to([0x78, 0x88], codes.shape))


def _arrays(inputs, width, activation_bits, mode, weight_bits=4, *, rows=1, outputs=3):
    rng = np.random.default_rng(15734)
    groups = (inputs + width - 1) // width
    bound = 1 << (activation_bits - 1)
    weight_bound = 1 << (weight_bits - 1)
    activation = rng.integers(-bound, bound, (rows, groups, width), dtype=np.int8)
    weights = rng.integers(
        -weight_bound, weight_bound, (outputs, groups, width), dtype=np.int8
    )
    activation_scales = rng.uniform(0.25, 2.0, (rows, groups)).astype(np.float32)
    weight_scales = rng.uniform(0.25, 2.0, (outputs, groups)).astype(np.float32)
    zeros = (
        rng.integers(-bound, bound, (rows, groups), dtype=np.int32)
        if mode != "symmetric"
        else None
    )
    minimums = (
        rng.uniform(-4, 1, (rows, groups)).astype(np.float32)
        if mode == "min-offset"
        else None
    )
    result = np.full((rows, outputs), 17.0, dtype=np.float64)
    arguments = [
        _pack_nibbles(activation) if activation_bits == 4 else activation,
        _pack_nibbles(weights) if weight_bits == 4 else weights.view(np.uint8),
        activation_scales,
        weight_scales,
        zeros,
        minimums,
        result,
        inputs,
        outputs,
        groups,
        width,
        activation_bits,
    ]
    return arguments, activation, weights


def _reference(args, activations, weights):
    (
        _,
        _,
        scales,
        weight_scales,
        zeros,
        minimums,
        _,
        inputs,
        outputs,
        groups,
        width,
        _,
    ) = args
    expected = []
    for output in range(outputs):
        accumulated = 0.0
        for group in range(groups):
            live = min(width, inputs - group * width)
            weights_in_group = weights[output, group, :live].tolist()
            activations_in_group = activations[0, group, :live].tolist()
            offset = 0 if zeros is None else int(zeros[0, group])
            dot = sum(
                (activation - offset) * weight
                for activation, weight in zip(
                    activations_in_group, weights_in_group, strict=True
                )
            )
            scale = float(weight_scales[output, group])
            term = dot * float(scales[0, group]) * scale
            if minimums is not None:
                term += float(minimums[0, group]) * sum(weights_in_group) * scale
            accumulated += term
        expected.append(accumulated)
    return np.array(expected, dtype=np.float64)


@pytest.mark.parametrize(
    ("inputs", "width"),
    [
        (1, 1),
        (15, 15),
        (16, 16),
        (17, 17),
        (33, 33),
        (48, 48),
        (81, 64),
        (97, 32),
        (131, 65),
    ],
)
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("weight_bits", [4, 8])
@pytest.mark.parametrize("mode", ["symmetric", "affine", "min-offset"])
def test_native_row_matches_independent_integer_and_float64_oracle(
    inputs, width, activation_bits, weight_bits, mode
):
    args, activations, weights = _arrays(
        inputs, width, activation_bits, mode, weight_bits
    )
    expected = _reference(args, activations, weights)
    for array in args[:6]:
        if array is not None:
            array.flags.writeable = False
    execute = native.project_w4_row if weight_bits == 4 else native.project_w8_row
    assert execute(*args) is None
    np.testing.assert_array_equal(args[6][0].view(np.int64), expected.view(np.int64))


@pytest.mark.parametrize(
    ("rows", "inputs", "width", "outputs"),
    [
        (1, 32, 32, 32),
        (3, 33, 32, 32),
        (2, 224, 64, 33),
        (3, 352, 128, 35),
        (8, 256, 64, 65),
        (2, 320, 160, 36),
        (2, 197, 65, 33),
        (3, 221, 63, 35),
        (4, 244, 48, 34),
        (3, 309, 80, 37),
        (2, 353, 128, 35),
        (min(17, native.MAX_ROWS), 257, 64, 64),
        (4, 513, 256, 63),
        (5, 513, 256, 64),
        (6, 1025, 512, 65),
        (2, 256, 64, 31),
        (3, 61, 31, 32),
    ],
)
@pytest.mark.parametrize("weight_bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("mode", ["symmetric", "affine", "min-offset"])
def test_native_dense_column_tiles_preserve_each_row_and_column(
    rows, inputs, width, outputs, weight_bits, activation_bits, mode
):
    args, activations, weights = _arrays(
        inputs, width, activation_bits, mode, weight_bits, rows=rows, outputs=outputs
    )
    for field in (0, 1):
        packed = args[field]
        args[field] = np.pad(packed.ravel(), (1, 0))[1:].reshape(packed.shape)
    expected = []
    for row in range(rows):
        single = args.copy()
        for field in (2, 4, 5):
            if args[field] is not None:
                single[field] = args[field][row : row + 1]
        expected.append(_reference(single, activations[row : row + 1], weights))
    execute = native.project_w4_row if weight_bits == 4 else native.project_w8_row
    assert execute(*args, rows) is None
    np.testing.assert_array_equal(
        args[6].view(np.int64), np.stack(expected).view(np.int64)
    )


@pytest.mark.parametrize("weight_bits", [4, 8])
@pytest.mark.parametrize("activation_bits", [4, 8])
def test_native_dense_column_tiles_widen_zero_point_correction(
    weight_bits, activation_bits
):
    inputs, outputs, rows = 131072, 33, 2
    activation_bound = 1 << (activation_bits - 1)
    activation_codes = np.array(
        [-activation_bound, activation_bound - 1], dtype=np.int64
    )
    bound = 1 << (weight_bits - 1)
    weight_codes = np.resize(np.array([-bound, bound - 1], dtype=np.int64), outputs)
    if activation_bits == 4:
        stored_activations = ((activation_codes % 16) * 17).astype(np.uint8)
        activation_width = inputs // 2
    else:
        stored_activations = activation_codes.astype(np.int8)
        activation_width = inputs
    activation_bytes = np.broadcast_to(
        stored_activations[:, None, None], (rows, 1, activation_width)
    ).copy()
    if weight_bits == 4:
        stored_codes = ((weight_codes % 16) * 17).astype(np.uint8)
        stored_width = inputs // 2
    else:
        stored_codes = weight_codes.astype(np.int8).view(np.uint8)
        stored_width = inputs
    weight_bytes = np.broadcast_to(
        stored_codes[:, None, None], (outputs, 1, stored_width)
    ).copy()
    activation_scales = np.array([[0.25], [0.375]], dtype=np.float32)
    weight_scales = ((1 + np.arange(outputs)) / 8).astype(np.float32)[:, None]
    zeros = np.array([[-(2**31)], [2**31 - 1]], dtype=np.int32)
    minimums = np.array([[-0.625], [0.875]], dtype=np.float32)
    result = np.full((rows, outputs), 17.0, dtype=np.float64)
    weight_sums = weight_codes[None, :] * inputs
    corrected = (activation_codes[:, None] - zeros) * weight_sums
    expected = corrected.astype(np.float64) * activation_scales * weight_scales.T
    expected += minimums.astype(np.float64) * weight_sums * weight_scales.T
    execute = native.project_w4_row if weight_bits == 4 else native.project_w8_row
    execute(
        activation_bytes,
        weight_bytes,
        activation_scales,
        weight_scales,
        zeros,
        minimums,
        result,
        inputs,
        outputs,
        1,
        inputs,
        activation_bits,
        rows,
    )
    np.testing.assert_array_equal(result.view(np.int64), expected.view(np.int64))


def _sparse_arrays(inputs, width, activation_bits, weight_bits, mode):
    args, activations, weights = _arrays(
        inputs, width, activation_bits, mode, weight_bits
    )
    outputs, groups, _ = weights.shape
    quartets = (width + 3) // 4
    rng = np.random.default_rng(31493)
    masks = rng.choice(
        np.array([3, 5, 6, 9, 10, 12], dtype=np.uint8), (outputs, groups, quartets)
    )
    bound = 1 << (weight_bits - 1)
    retained = rng.integers(
        -bound, bound, (outputs, groups, quartets, 2), dtype=np.int8
    )
    expanded = np.zeros_like(weights)
    for output, group, quartet in np.ndindex(masks.shape):
        mask = int(masks[output, group, quartet])
        lanes = [lane for lane in range(4) if mask & (1 << lane)]
        for slot, lane in enumerate(lanes):
            column = quartet * 4 + lane
            if column < width:
                expanded[output, group, column] = retained[output, group, quartet, slot]
    expected = _reference(args, activations, expanded)
    values = retained.reshape(outputs, groups, quartets * 2)
    args[1] = _pack_nibbles(values) if weight_bits == 4 else values.view(np.uint8)
    args.insert(2, _pack_nibbles(masks))
    return args, expected


@pytest.mark.parametrize(
    ("inputs", "width"),
    [(1, 1), (31, 31), (32, 32), (33, 33), (96, 96), (131, 64), (133, 132), (161, 128)],
)
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("weight_bits", [4, 8])
@pytest.mark.parametrize("mode", ["symmetric", "affine", "min-offset"])
def test_native_sparse_row_matches_independent_retained_lane_oracle(
    inputs, width, activation_bits, weight_bits, mode
):
    args, expected = _sparse_arrays(inputs, width, activation_bits, weight_bits, mode)
    execute = (
        native.project_sparse_w4_row
        if weight_bits == 4
        else native.project_sparse_w8_row
    )
    assert execute(*args) is None
    np.testing.assert_array_equal(args[7][0].view(np.int64), expected.view(np.int64))


@pytest.mark.parametrize("mask", [0x00, 0x01, 0x0F, 0x33])
def test_native_sparse_masks_validate_every_quartet_and_padding_before_writes(mask):
    args, _ = _sparse_arrays(133, 132, 4, 4, "affine")
    args[2][-1, -1, -1] = mask
    original = args[7].copy()
    with pytest.raises(ValueError, match="Sparse masks"):
        native.project_sparse_w4_row(*args)
    np.testing.assert_array_equal(args[7], original)


def test_native_sparse_rejects_unaligned_quartets_across_groups():
    args, _ = _sparse_arrays(69, 33, 8, 8, "symmetric")
    original = args[7].copy()
    with pytest.raises(ValueError, match="geometry"):
        native.project_sparse_w8_row(*args)
    np.testing.assert_array_equal(args[7], original)


@pytest.mark.parametrize("rows", sorted({2, 3, 5, 16, native.MAX_ROWS}))
@pytest.mark.parametrize(
    ("sparse", "weight_bits", "activation_bits", "mode", "width"),
    [
        (False, 4, 4, "symmetric", 16),
        (False, 4, 4, "affine", 65),
        (False, 4, 4, "min-offset", 48),
        (False, 4, 8, "affine", 48),
        (False, 8, 4, "symmetric", 48),
        (False, 8, 8, "affine", 17),
        (False, 8, 8, "symmetric", 65),
        (False, 8, 8, "affine", 65),
        (False, 8, 8, "min-offset", 48),
        (True, 4, 4, "min-offset", 128),
        (True, 4, 8, "affine", 128),
        (True, 8, 4, "symmetric", 64),
        (True, 8, 8, "affine", 128),
    ],
)
def test_native_batch_uses_each_rows_codes_and_metadata(
    rows, sparse, weight_bits, activation_bits, mode, width
):
    if sparse:
        args, _ = _sparse_arrays(133, width, activation_bits, weight_bits, mode)
        prefix = "project_sparse"
    else:
        args, _, _ = _arrays(133, width, activation_bits, mode, weight_bits)
        prefix = "project"
    execute = getattr(native, f"{prefix}_w{weight_bits}_row")
    scales_index = 2 + sparse
    zeros_index = 4 + sparse
    minimums_index = 5 + sparse
    result_index = 6 + sparse
    batch_args = args.copy()
    batch_args[0] = np.concatenate(
        [np.roll(args[0], index, axis=-1) for index in range(rows)]
    )
    batch_args[scales_index] = np.concatenate(
        [args[scales_index] * np.float32(1 + index / 8) for index in range(rows)]
    )
    if args[zeros_index] is not None:
        batch_args[zeros_index] = np.concatenate(
            [args[zeros_index] + index for index in range(rows)]
        )
    if args[minimums_index] is not None:
        batch_args[minimums_index] = np.concatenate(
            [args[minimums_index] - np.float32(index / 16) for index in range(rows)]
        )

    expected = []
    for index in range(rows):
        single_args = args.copy()
        for field in (0, scales_index, zeros_index, minimums_index):
            if batch_args[field] is not None:
                single_args[field] = batch_args[field][index : index + 1]
        single_args[result_index] = np.empty_like(args[result_index])
        execute(*single_args)
        expected.append(single_args[result_index])
    batch_args[result_index] = np.empty((rows, args[result_index].shape[1]), np.float64)
    execute(*batch_args, rows)
    np.testing.assert_array_equal(
        batch_args[result_index].view(np.int64), np.concatenate(expected).view(np.int64)
    )


@pytest.mark.parametrize("rows", [0, 2])
def test_native_batch_checks_row_count_before_writing(rows):
    args, _, _ = _arrays(47, 17, 8, "affine", 8)
    original = args[6].copy()
    with pytest.raises(ValueError):
        native.project_w8_row(*args, rows)
    np.testing.assert_array_equal(args[6], original)


def test_native_batch_rejects_129_rows_with_matching_buffers():
    rows = 129
    args, _, _ = _arrays(47, 17, 8, "affine", 8, rows=rows)
    original = args[6].copy()
    with pytest.raises(ValueError, match="Packed row geometry is invalid"):
        native.project_w8_row(*args, rows)
    np.testing.assert_array_equal(args[6], original)


@pytest.mark.parametrize(
    ("field", "name"), [(5, "Zero points"), (6, "Activation minimums")]
)
def test_native_sparse_batch_rejects_metadata_with_missing_rows(field, name):
    args, _ = _sparse_arrays(133, 64, 4, 4, "min-offset")
    for index in (0, 3, 5, 6, 7):
        if index != field:
            args[index] = np.repeat(args[index], 2, axis=0)
    original = args[7].copy()
    with pytest.raises(ValueError, match=name):
        native.project_sparse_w4_row(*args, 2)
    np.testing.assert_array_equal(args[7], original)


@pytest.mark.parametrize("rows", [3, 5])
def test_native_sparse_w8_batch_preserves_widened_per_row_corrections(rows):
    width = 131072
    signed = np.array([-128, 127, -12, -128, 127][:rows], dtype=np.int8)
    activations = np.repeat(signed[:, None, None], width, axis=-1)
    weights = np.full((1, 1, width // 2), 0x80, dtype=np.uint8)
    masks = np.full((1, 1, width // 8), 0x33, dtype=np.uint8)
    scales = np.array(
        [0.25, 0.5, 0.125, 0.625, 0.375][:rows], dtype=np.float32
    ).reshape(rows, 1)
    weight_scale = np.array([[0.375]], dtype=np.float32)
    shifts = np.array(
        [-(2**31), 2**31 - 1, 0, -65536, 65536][:rows], dtype=np.int32
    ).reshape(rows, 1)
    minimums = np.array(
        [-0.125, 0.625, -0.25, 0.0625, -0.375][:rows], dtype=np.float32
    ).reshape(rows, 1)
    result = np.zeros((rows, 1), dtype=np.float64)
    native.project_sparse_w8_row(
        activations,
        weights,
        masks,
        scales,
        weight_scale,
        shifts,
        minimums,
        result,
        width,
        1,
        1,
        width,
        8,
        rows,
    )
    reduced = -128 * (width // 2)
    expected = [
        (int(signed[row]) - int(shifts[row, 0]))
        * reduced
        * float(scales[row, 0])
        * 0.375
        + float(minimums[row, 0]) * reduced * 0.375
        for row in range(rows)
    ]
    np.testing.assert_array_equal(result[:, 0], expected)


@pytest.mark.parametrize("rows", [1, 3])
def test_native_row_widens_affine_shift_at_the_group_limit(rows):
    width = 131072
    signed = np.array([-128, 127, -12][:rows], dtype=np.int8)
    activations = np.repeat(signed[:, None, None], width, axis=-1)
    weights = np.full((1, 1, width // 2), 0x88, dtype=np.uint8)
    scales = np.ones((1, 1), dtype=np.float32)
    activation_scales = np.ones((rows, 1), dtype=np.float32)
    zeros = np.array([2**31 - 1, -(2**31), 0][:rows], dtype=np.int32).reshape(rows, 1)
    result = np.zeros((rows, 1), dtype=np.float64)
    native.project_w4_row(
        activations,
        weights,
        activation_scales,
        scales,
        zeros,
        None,
        result,
        width,
        1,
        1,
        width,
        8,
        rows,
    )
    expected = [
        (int(signed[row]) - int(zeros[row, 0])) * -8 * width for row in range(rows)
    ]
    np.testing.assert_array_equal(result[:, 0], expected)


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("shift", [None, -(2**31)])
def test_native_w8_row_widens_a_saturated_group_dot(rows, shift):
    width = 131072
    activations = np.full((rows, 1, width), -128, dtype=np.int8)
    activations[1::2].fill(127)
    weights = np.full((1, 1, width), 0x80, dtype=np.uint8)
    scales = np.ones((1, 1), dtype=np.float32)
    activation_scales = np.ones((rows, 1), dtype=np.float32)
    zeros = None if shift is None else np.full((rows, 1), shift, dtype=np.int32)
    result = np.zeros((rows, 1), dtype=np.float64)
    native.project_w8_row(
        activations,
        weights,
        activation_scales,
        scales,
        zeros,
        None,
        result,
        width,
        1,
        1,
        width,
        8,
        rows,
    )
    expected = [
        float((int(values[0, 0]) - (shift or 0)) * -128 * width)
        for values in activations
    ]
    np.testing.assert_array_equal(result[:, 0], expected)


@pytest.mark.parametrize("weight_bits", [4, 8])
def test_native_row_rejects_the_other_weight_storage_width(weight_bits):
    args, _, _ = _arrays(47, 17, 8, "affine", weight_bits)
    original = args[6].copy()
    execute = native.project_w8_row if weight_bits == 4 else native.project_w4_row
    with pytest.raises(ValueError, match="Weight codes"):
        execute(*args)
    np.testing.assert_array_equal(args[6], original)


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, lambda value: value.astype(np.uint8)),
        (0, lambda value: value[0]),
        (1, lambda value: np.repeat(value, 2, axis=-1)[..., ::2]),
        (2, lambda value: value.astype(np.dtype("float32").newbyteorder("S"))),
        (3, lambda value: value.astype(np.float64)),
        (4, lambda value: value.astype(np.int64)),
        (4, lambda value: None),
        (6, lambda value: value.astype(np.float32)),
        (7, lambda value: 0),
        (9, lambda value: value + 1),
        (10, lambda value: 131073),
        (11, lambda value: 16),
    ],
)
def test_native_row_rejects_invalid_buffers_before_writing_result(index, change):
    args, _, _ = _arrays(47, 17, 8, "min-offset")
    result = args[6]
    original = result.copy()
    args[index] = change(args[index])
    with pytest.raises((BufferError, ValueError)):
        native.project_w4_row(*args)
    np.testing.assert_array_equal(result, original)


def test_native_row_rejects_unaligned_read_and_readonly_output():
    args, _, _ = _arrays(47, 17, 4, "symmetric")
    result = args[6]
    original = result.copy()
    scales = args[2]
    backing = np.zeros(scales.nbytes + 1, dtype=np.uint8)
    args[2] = np.ndarray(scales.shape, dtype=np.float32, buffer=backing, offset=1)
    with pytest.raises(ValueError, match="Activation scales"):
        native.project_w4_row(*args)
    np.testing.assert_array_equal(result, original)
    args[2] = scales
    result.flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        native.project_w4_row(*args)
    np.testing.assert_array_equal(result, original)


def test_native_row_rejects_result_aliasing_an_input():
    args, _, _ = _arrays(2, 2, 4, "symmetric")
    result = args[6]
    args[3] = result.view(np.float32)[:, :3].reshape(3, 1)
    original = result.copy()
    with pytest.raises(ValueError, match="overlaps an input"):
        native.project_w4_row(*args)
    np.testing.assert_array_equal(result, original)


@pytest.mark.parametrize(
    ("weight_bits", "activation_bits", "mode", "dtype", "group_size"),
    [
        ((4, 4, 4), 4, "symmetric", None, 71),
        ((8, 8, 8), 8, "symmetric", None, 33),
        ((4, 8, 4), 4, "affine", None, 33),
        ((8, 4, 8), 8, "affine", None, 33),
        ((4, 4, 4), 4, "min-offset", "float16", 33),
        ((4, 4, 4), 4, "min-offset", "bfloat16", 33),
        ((8, 8, 8), 8, "min-offset", "float16", 33),
        ((8, 8, 8), 8, "min-offset", "bfloat16", 33),
    ],
)
def test_native_dispatch_matches_portable_raw_and_prepared_projection(
    monkeypatch, weight_bits, activation_bits, mode, dtype, group_size
):
    monkeypatch.setattr(_cpu, "_NATIVE_QUANTIZE", None)
    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
    rng = torch.Generator().manual_seed(55398)
    options = {
        "activation_bits": activation_bits,
        "activation_mode": mode,
        "activation_dtype": dtype,
        "group_size": group_size,
        "residual_columns": (3, 70),
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 71, generator=rng),
            bias=torch.randn(outputs, generator=rng),
            bits=bits,
            **options,
        )
        for name, outputs, bits in zip(
            ("query", "key", "value"), (35, 13, 7), weight_bits, strict=True
        )
    }
    query = layers["query"]
    saved = query.state_dict()
    saved["codes"] = torch.stack((saved["codes"], saved["codes"]), dim=-1)[..., 0]
    saved["scales"] = torch._neg_view(-saved["scales"])
    query.load_state_dict(saved, assign=True)
    assert not query.codes.is_contiguous() and query.scales.is_neg()

    raw = torch.randn(142, generator=rng)[::2]
    raw[0] = -255
    raw[3] = 70000
    prepared = query.prepare_activations(raw)
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_ROWS", {})
        expected = run_projections(layers, raw)

    calls = []
    assert set(_cpu._NATIVE_ROWS) == {4, 8}

    def track(precision, operation):
        def record(*args):
            calls.append((precision, args[1].shape[0], args[-1]))
            return operation(*args)

        return record

    monkeypatch.setattr(
        _cpu,
        "_NATIVE_ROWS",
        {bits: track(bits, operation) for bits, operation in _cpu._NATIVE_ROWS.items()},
    )
    for argument in (raw, prepared):
        actual = run_projections(layers, argument)
        for name in layers:
            assert torch.equal(
                actual[name].contiguous().view(torch.int32),
                expected[name].contiguous().view(torch.int32),
            )
    assert calls == [
        (weight_precision, outputs, activation_storage)
        for activation_storage in (8, activation_bits)
        for weight_precision, outputs in zip(weight_bits, (35, 13, 7), strict=True)
    ]
    assert torch.equal(
        query(raw).view(torch.int32), expected["query"].view(torch.int32)
    )


def test_native_dispatch_leaves_ineligible_projections_to_portable_kernels(monkeypatch):
    raw = torch.randn(2, 17, generator=torch.Generator().manual_seed(1931))
    weights = torch.arange(51.0).reshape(3, 17) - 27.0
    dense = PackedProjection.from_weight(weights, bits=4, group_size=8)
    sparse = PackedProjection.from_weight(weights, group_size=8, sparsity="2:4")
    w8 = PackedProjection.from_weight(weights, bits=8, group_size=8)
    bank = {"dense": dense, "sparse": sparse, "w8": w8}
    expected_bank = run_projections(bank, raw[0])
    expected_batch = dense(raw)
    expected_one = dense(raw[0])

    def unexpected(*args):
        pytest.fail("The native kernel received an ineligible projection")

    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {4: unexpected, 8: unexpected})
    monkeypatch.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
    monkeypatch.setattr(projection, "_CPU_ACTIVATION_TILE_ELEMENTS", 16)
    torch.testing.assert_close(dense(raw), expected_batch, atol=0, rtol=0)
    torch.testing.assert_close(dense(raw[0]), expected_one, atol=0, rtol=0)
    for name, actual in run_projections(bank, raw[0]).items():
        torch.testing.assert_close(actual, expected_bank[name], atol=0, rtol=0)
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {4: unexpected})
    partial = {"dense": dense, "w8": w8}
    for name, actual in run_projections(
        partial, dense.prepare_activations(raw[0])
    ).items():
        torch.testing.assert_close(actual, expected_bank[name], atol=0, rtol=0)


@pytest.mark.parametrize(
    ("weight_bits", "activation_bits", "mode", "dtype"),
    [
        ((4, 8, 4), 4, "affine", None),
        ((8, 8, 8), 8, "min-offset", "bfloat16"),
    ],
)
@pytest.mark.parametrize("rows", [1, 2, 8])
def test_native_sparse_and_dense_projections_share_activation_groups(
    monkeypatch, weight_bits, activation_bits, mode, dtype, rows
):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 8)
    monkeypatch.setattr(_cpu, "_NATIVE_QUANTIZE", None)
    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
    rng = torch.Generator().manual_seed(54763)
    names = ("query", "key", "value")
    widths = (35, 13, 7)
    layouts = ("dense", "2:4", "2:4")
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 133, generator=rng),
            bias=torch.randn(outputs, generator=rng),
            bits=bits,
            sparsity=layout,
            group_size=64,
            activation_bits=activation_bits,
            activation_mode=mode,
            activation_dtype=dtype,
            residual_columns=(3, 132),
        )
        for name, outputs, bits, layout in zip(
            names, widths, weight_bits, layouts, strict=True
        )
    }
    key = layers["key"]
    saved = key.state_dict()
    saved["masks"] = torch.stack((saved["masks"], saved["masks"]), dim=-1)[..., 0]
    key.load_state_dict(saved, assign=True)
    assert not key.masks.is_contiguous()
    values = torch.randn(rows, 266, generator=rng)[:, ::2]
    values[0, 0] = -255
    values[:, 3] = 70000
    values[:, -1] = -70000
    prepared = layers["query"].prepare_activations(values)
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_ROWS", {})
        portable.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
        expected = run_projections(layers, values)
    calls = []

    def track(layout, bits, operation):
        def record(*args):
            if rows > 1:
                assert args[-1] == rows
            calls.append(
                (layout, bits, args[1].shape[0], args[-2] if rows > 1 else args[-1])
            )
            if layout == "2:4":
                assert args[2].dtype == np.uint8
                assert args[2].flags.c_contiguous
            return operation(*args)

        return record

    for name, operators, layout in (
        ("_NATIVE_ROWS", _cpu._NATIVE_ROWS, "dense"),
        ("_NATIVE_SPARSE_ROWS", _cpu._NATIVE_SPARSE_ROWS, "2:4"),
    ):
        assert set(operators) == {4, 8}
        monkeypatch.setattr(
            _cpu,
            name,
            {bits: track(layout, bits, op) for bits, op in operators.items()},
        )
    for argument in (values, prepared):
        actual = run_projections(layers, argument)
        for name in names:
            assert torch.equal(
                actual[name].contiguous().view(torch.int32),
                expected[name].contiguous().view(torch.int32),
            )
    assert calls == [
        (layout, bits, outputs, activation_storage)
        for activation_storage in (8, activation_bits)
        for layout, bits, outputs in zip(layouts, weight_bits, widths, strict=True)
    ]
    assert torch.equal(key(values).view(torch.int32), expected["key"].view(torch.int32))


@pytest.mark.parametrize(
    ("bits", "precision", "rows", "width", "inputs"),
    [
        (4, "float16", 3, 32, 133),
        (8, "bfloat16", 4, 96, 133),
        (8, "bfloat16", 5, 128, 161),
    ],
)
def test_native_sparse_min_offset_batches_use_contiguous_slices_with_offsets(
    monkeypatch, bits, precision, rows, width, inputs
):
    monkeypatch.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET", None)
    monkeypatch.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET_BANK", None)
    rng = torch.Generator().manual_seed(628183)
    layer = PackedProjection.from_weight(
        torch.randn(19, inputs, generator=rng),
        bits=bits,
        group_size=width,
        activation_mode="min-offset",
        activation_dtype=precision,
        sparsity="2:4",
        residual_columns=(3, 132),
    )
    supplied = layer.state_dict()
    for name in ("codes", "scales", "masks"):
        original = supplied[name]
        shifted = torch.empty(original.numel() + 1, dtype=original.dtype)[1:]
        supplied[name] = shifted.view_as(original).copy_(original)
        assert supplied[name].is_contiguous() and supplied[name].storage_offset() == 1
    layer.load_state_dict(supplied, assign=True)
    raw = torch.randn(rows * inputs + 1, generator=rng)[1:].reshape(rows, inputs)
    raw[:, 3] = 70000
    raw[:, 132] = -70000
    assert raw.is_contiguous() and raw.storage_offset() == 1

    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        portable.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
        expected = layer(raw)

    quantized = []
    projected = []
    operator = _cpu._NATIVE_SPARSE_ROWS[bits]

    def quantize(*args):
        assert args[0].ctypes.data == raw.data_ptr()
        quantized.append(args[0].shape)
        return native.quantize_min_offset(*args)

    def project(*args):
        for buffer, name in zip(args[1:3], ("codes", "masks"), strict=True):
            assert buffer.ctypes.data == supplied[name].data_ptr()
        assert args[4].ctypes.data == supplied["scales"].data_ptr()
        projected.append((args[-1], args[-2]))
        return operator(*args)

    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", quantize)
    monkeypatch.setattr(_cpu, "_NATIVE_A4_BYTES", True)
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 8)
    monkeypatch.setitem(_cpu._NATIVE_SPARSE_ROWS, bits, project)
    snapshot = layer.prepare_activations(raw)
    for argument in (raw, snapshot):
        assert torch.equal(
            layer(argument).view(torch.int32), expected.view(torch.int32)
        )
    assert quantized == [(rows, inputs)] * 2
    assert projected == [(rows, 8), (rows, bits)]


@pytest.mark.parametrize("rows", [1, 4])
def test_native_sparse_projection_rejects_a_mutated_mask(monkeypatch, rows):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 8)
    layer = PackedProjection.from_weight(
        torch.eye(69), bits=4, group_size=64, sparsity="2:4"
    )
    prepared = layer.prepare_activations(torch.arange(69.0).repeat(rows, 1))
    layer.masks[-1, -1, -1] = 0
    with pytest.raises(ValueError, match="Sparse masks"):
        layer(prepared)


def test_native_batch_limits_respect_compiled_features_and_raw_buffer_size(monkeypatch):
    limit = _cpu._NATIVE_ROW_LIMIT
    assert limit == (min(128, native.MAX_ROWS) if native.ARM_DOTPROD else 1)
    layer = PackedProjection.from_weight(torch.eye(17), bits=4, group_size=8)
    values = torch.arange(17.0).repeat(limit + 1, 1)
    prepared = layer.prepare_activations(values[:limit])
    expected = layer(values)

    calls = []
    operation = _cpu._NATIVE_ROWS[4]

    def record(*args):
        calls.append(args[0].shape[0])
        return operation(*args)

    monkeypatch.setitem(_cpu._NATIVE_ROWS, 4, record)
    raw_operation = _cpu._NATIVE_RAW_ROWS
    if raw_operation is not None:

        def record_raw(*args):
            calls.append(args[-2])
            return raw_operation(*args)

        monkeypatch.setattr(_cpu, "_NATIVE_RAW_ROWS", record_raw)
    groups = layer.shape.groups
    bound = limit * groups * layer.shape.stored_width
    monkeypatch.setattr(projection, "_CPU_ACTIVATION_TILE_ELEMENTS", bound)
    torch.testing.assert_close(layer(values[:limit]), expected[:limit], atol=0, rtol=0)
    assert calls == [limit]
    calls.clear()
    torch.testing.assert_close(layer(values), expected, atol=0, rtol=0)
    assert calls == [limit, 1]
    calls.clear()
    monkeypatch.setattr(projection, "_CPU_ACTIVATION_TILE_ELEMENTS", bound - 1)
    torch.testing.assert_close(layer(values[:limit]), expected[:limit], atol=0, rtol=0)
    assert calls == [limit - 1, 1]
    calls.clear()
    torch.testing.assert_close(layer(prepared), expected[:limit], atol=0, rtol=0)
    assert calls == [limit]


@pytest.mark.skipif(not native.ARM_DOTPROD, reason="ARM dot-product row dispatch")
def test_native_row_kernels_tile_larger_batches(monkeypatch):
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
        monkeypatch.setattr(_cpu, name, None)
    limit = _cpu._NATIVE_ROW_LIMIT
    assert limit > 1
    rng = torch.Generator().manual_seed(7314)
    layer = PackedProjection.from_weight(
        torch.randn(67, 129, generator=rng),
        bits=4,
        group_size=64,
        activation_bits=4,
        activation_mode="affine",
        residual_columns=(3, 128),
    )
    values = torch.randn(limit * 2 + 1, 129, generator=rng)
    prepared = layer.prepare_activations(values)
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_ROWS", {})
        fallback.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
        expected = layer(values)
        expected_prepared = layer(prepared)

    calls = []
    operation = _cpu._NATIVE_ROWS[4]

    def record(*args):
        calls.append(args[0].shape[0])
        return operation(*args)

    monkeypatch.setitem(_cpu._NATIVE_ROWS, 4, record)
    for argument, reference in ((values, expected), (prepared, expected_prepared)):
        actual = layer(argument)
        assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
        assert calls == [limit, limit, 1]
        calls.clear()


@pytest.mark.skipif(not native.ARM_DOTPROD, reason="ARM dot-product row dispatch")
def test_native_raw_row_tiles_bound_the_activation_work_buffer(monkeypatch):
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
        monkeypatch.setattr(_cpu, name, None)
    limit = _cpu._NATIVE_ROW_LIMIT
    rng = torch.Generator().manual_seed(9183)
    layer = PackedProjection.from_weight(
        torch.randn(33, 1025, generator=rng),
        bits=4,
        group_size=64,
        activation_bits=4,
        activation_mode="symmetric",
    )
    values = torch.randn(limit + 1, 1025, generator=rng)
    prepared = layer.prepare_activations(values)
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_ROWS", {})
        expected = layer(values)
        expected_prepared = layer(prepared)
    elements = layer.shape.groups * layer.shape.stored_width
    budget = elements * 24
    monkeypatch.setattr(projection, "_CPU_ACTIVATION_TILE_ELEMENTS", budget)
    calls = []
    operation = _cpu._NATIVE_ROWS[4]

    def record(*args):
        calls.append(args[0].shape[0])
        return operation(*args)

    monkeypatch.setitem(_cpu._NATIVE_ROWS, 4, record)
    actual = layer(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert calls == [24] * 5 + [9]
    calls.clear()
    actual = layer(prepared)
    assert torch.equal(actual.view(torch.int32), expected_prepared.view(torch.int32))
    assert calls == [limit, 1]


@pytest.mark.skipif(not native.ARM_DOTPROD, reason="ARM dot-product row dispatch")
@pytest.mark.parametrize(
    ("inputs", "layouts", "output_widths", "use_native"),
    [
        (8, ("dense", "dense"), (16, 16), True),
        (8, ("dense", "dense"), (32, 32), False),
        (8, ("dense", "2:4"), (64, 64), True),
        (16, ("dense", "dense"), (64, 64), True),
    ],
)
def test_large_native_banks_keep_narrow_dense_work_on_the_portable_path(
    monkeypatch, inputs, layouts, output_widths, use_native
):
    monkeypatch.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET", None)
    monkeypatch.setattr(_cpu, "_NATIVE_RAW_MIN_OFFSET_BANK", None)
    rows = 35
    rng = torch.Generator().manual_seed(6810)
    values = torch.randn(rows, inputs, generator=rng)
    bank = {
        str(index): PackedProjection.from_weight(
            torch.randn(outputs, inputs, generator=rng),
            bits=4,
            activation_bits=4,
            activation_mode="min-offset",
            activation_dtype="bfloat16",
            group_size=inputs,
            residual_columns=(2,),
            sparsity=layout,
        )
        for index, (layout, outputs) in enumerate(
            zip(layouts, output_widths, strict=True)
        )
    }
    prepared = bank["0"].prepare_activations(values)
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_ROW_LIMIT", 16)
        expected = run_projections(bank, values)

    calls = []

    def record(operators, layout):
        kernel = operators[4]

        def execute(*args):
            calls.append((layout, args[0].shape[0]))
            return kernel(*args)

        monkeypatch.setitem(operators, 4, execute)

    record(_cpu._NATIVE_ROWS, "dense")
    record(_cpu._NATIVE_SPARSE_ROWS, "2:4")
    for given in (values, prepared):
        result = run_projections(bank, given)
        assert tuple(result) == tuple(expected)
        for name, output in result.items():
            assert torch.equal(
                output.view(torch.int32), expected[name].view(torch.int32)
            )
        assert calls == ([(layout, rows) for layout in layouts] if use_native else [])
        calls.clear()


@pytest.mark.parametrize("key_layout", ["dense", "2:4"])
@pytest.mark.parametrize(
    ("mode", "bits", "dtype", "a4_byte_support"),
    [
        ("symmetric", 4, None, True),
        ("symmetric", 8, None, True),
        ("affine", 4, None, True),
        ("affine", 8, None, True),
        ("affine", 4, None, False),
        ("min-offset", 4, "bfloat16", True),
        ("min-offset", 4, "float16", True),
        ("min-offset", 8, "bfloat16", True),
        ("min-offset", 8, "float16", True),
    ],
)
def test_native_quantizer_is_shared_by_prepare_and_raw_banks(
    monkeypatch, mode, bits, dtype, a4_byte_support, key_layout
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
    rng = torch.Generator().manual_seed(1861)
    residual = (3, 70)
    if mode == "min-offset":
        residual = (*residual, *range(32, 64))
    options = {
        "bits": bits if mode == "min-offset" else 4,
        "group_size": 32,
        "activation_bits": bits,
        "activation_mode": mode,
        "activation_dtype": dtype,
        "residual_columns": residual,
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 71, generator=rng),
            bias=torch.randn(outputs, generator=rng),
            sparsity=layout,
            **options,
        )
        for name, outputs, layout in (("query", 17, "dense"), ("key", 9, key_layout))
    }
    values = torch.randn(3, 142, dtype=torch.float64, generator=rng)[:, ::2]
    values[:, list(residual)] = 70000
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 8)
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        portable.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        reference = layers["query"].prepare_activations(values)
        expected = run_projections(layers, values)

    calls = []

    def record(source, codes, logical_bits, storage_bits):
        calls.append((source.shape, logical_bits, storage_bits))
        assert source.dtype == np.float32 and source.flags.c_contiguous
        assert codes.dtype == (np.uint8 if storage_bits == 4 else np.int8)
        assert codes.shape == (3, 3, 16 if storage_bits == 4 else 32)

    def track(*args):
        logical_bits, affine = args[8:10]
        if not a4_byte_support:
            assert len(args) == 10
        storage_bits = args[10] if len(args) == 11 else logical_bits
        assert affine == (mode == "affine")
        record(args[0], args[1], logical_bits, storage_bits)
        return native.quantize_activations(*args)

    def track_minimum(*args):
        logical_bits, bfloat = args[10:12]
        storage_bits = args[12] if len(args) == 13 else logical_bits
        assert bfloat == (dtype == "bfloat16")
        assert args[1].dtype == np.bool_
        np.testing.assert_array_equal(np.flatnonzero(~args[1]), sorted(residual))
        record(args[0], args[2], logical_bits, storage_bits)
        return native.quantize_min_offset(*args)

    monkeypatch.setattr(_cpu, "_NATIVE_QUANTIZE", track)
    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", track_minimum)
    monkeypatch.setattr(_cpu, "_NATIVE_A4_BYTES", a4_byte_support)
    snapshot = layers["query"].prepare_activations(values)
    for observed, prior in zip(snapshot._groups, reference._groups, strict=True):
        if prior is None:
            assert observed is None
        elif prior.dtype == torch.float32:
            assert torch.equal(observed.view(torch.int32), prior.view(torch.int32))
        else:
            assert torch.equal(observed, prior)
    for argument in (values, snapshot):
        actual = run_projections(layers, argument)
        for name, output in actual.items():
            assert torch.equal(
                output.view(torch.int32), expected[name].view(torch.int32)
            )
    expected_calls = [((3, 71), bits, bits)]
    storage = bits if key_layout == "dense" else 8
    if bits == storage or a4_byte_support:
        expected_calls.append(((3, 71), bits, storage))
    assert calls == expected_calls


def test_native_min_offset_uses_torch_for_ambiguous_signed_zero(monkeypatch):
    layer = PackedProjection.from_weight(
        torch.eye(17), bits=4, group_size=16, activation_mode="min-offset"
    )
    values = torch.ones((1, 17))
    values[0, 1], values[0, 2] = 0.0, -0.0
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        reference = layer.prepare_activations(values)
        expected = layer(values)

    attempts = []

    def track(*args):
        accepted = native.quantize_min_offset(*args)
        attempts.append(accepted)
        return accepted

    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", track)
    actual = layer.prepare_activations(values)
    for observed, prior in zip(actual._groups, reference._groups, strict=True):
        if prior.dtype == torch.float32:
            assert torch.equal(observed.view(torch.int32), prior.view(torch.int32))
        else:
            assert torch.equal(observed, prior)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert attempts == [False, False]


@pytest.mark.parametrize(
    ("mode", "layout", "residual_columns"),
    [("symmetric", "dense", ()), ("affine", "2:4", ()), ("min-offset", "2:4", (3,))],
)
def test_native_read_buffers_leave_caller_storage_resizable(
    monkeypatch, mode, layout, residual_columns
):
    rng = torch.Generator().manual_seed(63153)
    layer = PackedProjection.from_weight(
        torch.randn(19, 129, generator=rng),
        bits=4,
        activation_bits=4,
        group_size=64,
        activation_mode=mode,
        sparsity=layout,
        residual_columns=residual_columns,
    )
    supplied = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
    supplied["scales"].requires_grad_(True)
    layer.load_state_dict(supplied, assign=True)
    raw = torch.arange(129.0).reshape(1, 129)
    storage = [
        raw.untyped_storage(),
        *(value.untyped_storage() for value in supplied.values()),
    ]
    assert all(value.resizable() for value in storage)
    monkeypatch.setattr(_cpu, "_NATIVE_QUANTIZE", native.quantize_activations)
    monkeypatch.setattr(_cpu, "_NATIVE_MIN_OFFSET", native.quantize_min_offset)
    monkeypatch.setattr(_cpu, "_NATIVE_A4_BYTES", True)

    snapshot = layer.prepare_activations(raw)
    expected = layer(raw)
    assert torch.equal(layer(snapshot).view(torch.int32), expected.view(torch.int32))
    assert all(value.resizable() for value in storage)
    assert supplied["scales"].requires_grad
    raw.resize_(2, 129)
    assert torch.equal(layer(snapshot).view(torch.int32), expected.view(torch.int32))


def test_native_bank_uses_torch_when_a_read_only_buffer_export_fails(monkeypatch):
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
        monkeypatch.setattr(_cpu, name, None)
    rng = torch.Generator().manual_seed(83923)
    bank = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 129, generator=rng),
            bits=4,
            activation_bits=4,
            group_size=64,
            activation_mode="affine",
        )
        for name, outputs in (("query", 23), ("value", 19))
    }
    raw = torch.randn((1, 129), generator=rng)
    snapshot = bank["query"].prepare_activations(raw)
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_ROWS", {})
        expected = run_projections(bank, raw)

    export = _cpu.np.from_dlpack
    failures = []

    def fail_second_layer(tensor):
        if tensor.data_ptr() == bank["value"].scales.data_ptr():
            failures.append(tensor.shape)
            raise BufferError("Backend cannot export these scales")
        return export(tensor)

    monkeypatch.setattr(_cpu.np, "from_dlpack", fail_second_layer)
    for argument in (raw, snapshot):
        actual = run_projections(bank, argument)
        for name in bank:
            assert torch.equal(
                actual[name].view(torch.int32), expected[name].view(torch.int32)
            )
    assert failures == [(19, 3), (19, 3)]


def test_native_dispatch_falls_back_when_torch_has_no_numpy_adapter(monkeypatch):
    layer = PackedProjection.from_weight(torch.eye(9), bits=4, group_size=4)
    values = torch.arange(9.0)
    with monkeypatch.context() as portable:
        portable.setattr(_cpu, "_NATIVE_ROWS", {})
        expected = layer(values)

    attempts = []

    def no_numpy(tensor):
        attempts.append(tensor.shape)
        raise RuntimeError("Numpy is not available")

    def unexpected(*args):
        pytest.fail("Native inference requires PyTorch's NumPy buffer adapter")

    _cpu._numpy_buffers_available.cache_clear()
    try:
        monkeypatch.setattr(torch.Tensor, "numpy", no_numpy)
        monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {4: unexpected})
        for _ in range(2):
            assert torch.equal(
                layer(values).view(torch.int32), expected.view(torch.int32)
            )
        assert attempts == [(0,)]
    finally:
        _cpu._numpy_buffers_available.cache_clear()


@pytest.mark.parametrize("assign", [False, True])
def test_native_weight_buffer_cache_refreshes_after_state_load(assign):
    rng = torch.Generator().manual_seed(87131)
    source = PackedProjection.from_weight(
        torch.randn(23, 65, generator=rng), bits=4, group_size=32
    )
    target = PackedProjection.from_weight(
        torch.randn(23, 65, generator=rng), bits=4, group_size=32
    )
    values = torch.randn(7, 65, generator=rng)
    expected = target(values)
    source(values)
    assert "_native_buffer_cache" in source.__dict__
    source.load_state_dict(target.state_dict(), assign=assign)
    actual = source(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.skipif(
    _cpu._NATIVE_ROW_LIMIT < 3, reason="Native CPU row tiles are unavailable"
)
def test_prepared_cpu_groups_avoid_repeated_dlpack_exports(monkeypatch):
    rng = torch.Generator().manual_seed(4951)
    layer = PackedProjection.from_weight(
        torch.randn(11, 33, generator=rng), bits=4, group_size=16
    )
    values = torch.randn(3, 33, generator=rng)
    prepared = layer.prepare_activations(values)
    assert prepared._native_groups is not None
    expected = layer(prepared)

    calls = []
    export = _cpu.np.from_dlpack

    def track(tensor):
        calls.append(tensor.shape)
        return export(tensor)

    monkeypatch.setattr(_cpu.np, "from_dlpack", track)
    actual = layer(prepared)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert calls == []
