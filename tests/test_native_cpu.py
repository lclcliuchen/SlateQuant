import numpy as np
import pytest

native = pytest.importorskip("quik._native_cpu")


def _pack_nibbles(values):
    if values.shape[-1] % 2:
        values = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(0, 1)])
    nibbles = values.astype(np.int16) % 16
    return (nibbles[..., ::2] + 16 * nibbles[..., 1::2]).astype(np.uint8)


def _arrays(inputs, width, activation_bits, mode):
    rng = np.random.default_rng(15734)
    outputs = 3
    groups = (inputs + width - 1) // width
    bound = 1 << (activation_bits - 1)
    activation = rng.integers(-bound, bound, (1, groups, width), dtype=np.int8)
    weights = rng.integers(-8, 8, (outputs, groups, width), dtype=np.int8)
    activation_scales = rng.uniform(0.25, 2.0, (1, groups)).astype(np.float32)
    weight_scales = rng.uniform(0.25, 2.0, (outputs, groups)).astype(np.float32)
    zeros = (
        rng.integers(-bound, bound, (1, groups), dtype=np.int32)
        if mode != "symmetric"
        else None
    )
    minimums = (
        rng.uniform(-4, 1, (1, groups)).astype(np.float32)
        if mode == "min-offset"
        else None
    )
    result = np.full((1, outputs), 17.0, dtype=np.float64)
    arguments = [
        _pack_nibbles(activation) if activation_bits == 4 else activation,
        _pack_nibbles(weights),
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


@pytest.mark.parametrize(("inputs", "width"), [(1, 1), (33, 33), (97, 32), (131, 65)])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("mode", ["symmetric", "affine", "min-offset"])
def test_native_row_matches_independent_integer_and_float64_oracle(
    inputs, width, activation_bits, mode
):
    args, activations, weights = _arrays(inputs, width, activation_bits, mode)
    _, _, scales, weight_scales, zeros, minimums, result, _, outputs, groups, _, _ = (
        args
    )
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

    for array in args[:6]:
        if array is not None:
            array.flags.writeable = False
    assert native.project_w4_row(*args) is None
    np.testing.assert_array_equal(
        result[0].view(np.int64), np.array(expected).view(np.int64)
    )


def test_native_row_widens_affine_shift_at_the_group_limit():
    width = 131072
    activations = np.full((1, 1, width), -128, dtype=np.int8)
    weights = np.full((1, 1, width // 2), 0x88, dtype=np.uint8)
    scales = np.ones((1, 1), dtype=np.float32)
    shift = 2**31 - 1
    zeros = np.array([[shift]], dtype=np.int32)
    result = np.zeros((1, 1), dtype=np.float64)
    native.project_w4_row(
        activations, weights, scales, scales, zeros, None, result, width, 1, 1, width, 8
    )
    assert result.item() == (-128 - shift) * -8 * width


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
