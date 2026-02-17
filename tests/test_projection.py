import pytest
import torch

from slatequant import (
    PackedProjection,
    ProjectionShape,
    _cpu,
    projection,
    rank_residual_columns,
)


def test_int4_packs_two_signed_values_per_byte_with_tail_padding():
    layer = PackedProjection.from_weight(
        torch.tensor([[-7.0, 2.0, 1.0, 7.0]]), bits=4, group_size=3
    )
    assert layer.codes.tolist() == [[[0x29, 0x01], [0x07, 0x00]]]
    assert layer.codes.dtype == torch.uint8
    torch.testing.assert_close(
        layer.dequantized_weight(), torch.tensor([[-7.0, 2.0, 1.0, 7.0]])
    )


def test_int8_preserves_signed_codes_and_odd_widths():
    layer = PackedProjection.from_weight(
        torch.tensor([[-127.0, 3.0, 127.0]]), bits=8, group_size=3
    )
    assert layer.codes.tolist() == [[[129, 3, 127]]]
    torch.testing.assert_close(
        layer.dequantized_weight(), torch.tensor([[-127.0, 3.0, 127.0]])
    )


def test_default_groups_do_not_pad_narrow_projections_to_the_full_group_size():
    layer = PackedProjection.from_weight(torch.tensor([[7.0, 2.0, 4.0]]))
    assert layer.shape.group_size == 128
    assert layer.codes.tolist() == [[[0x27, 0x04]]]


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("width", [7, 8])
def test_dense_weight_group_batching_matches_streaming(monkeypatch, bits, width):
    generator = torch.Generator().manual_seed(652)
    outputs, inputs = 7, 4 * width - 3
    weights = torch.randn(
        outputs, 2 * inputs, generator=generator, dtype=torch.float64
    )[:, ::2]
    weights[0, :width] = 0
    weights[1, :width] = torch.finfo(torch.float32).tiny / 8
    weights[2, 2 * width] = torch.finfo(torch.float32).max / 2
    options = {
        "bits": bits,
        "group_size": width,
        "residual_columns": (1, inputs - 1),
        "weight_clip": 0.625,
        "bias": torch.arange(outputs, dtype=torch.float32),
    }
    with monkeypatch.context() as streaming:
        streaming.setattr(projection, "_CPU_WEIGHT_TILE_ELEMENTS", outputs * width - 1)
        expected = PackedProjection.from_weight(weights, **options)
    monkeypatch.setattr(projection, "_CPU_WEIGHT_TILE_ELEMENTS", 2 * outputs * width)
    quantize = projection._row_quantize
    calls = []

    def checked(values, limit, clip):
        assert values.numel() <= projection._CPU_WEIGHT_TILE_ELEMENTS
        calls.append(values.shape)
        return quantize(values, limit, clip)

    monkeypatch.setattr(projection, "_row_quantize", checked)
    actual = PackedProjection.from_weight(weights, **options)
    assert calls == [(outputs, 2, width)] * 2
    torch.testing.assert_close(
        actual.state_dict(), expected.state_dict(), rtol=0, atol=0
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_grouped_integer_gemm_matches_an_independent_reference(bits):
    generator = torch.Generator().manual_seed(42)
    weights = torch.randn(5, 11, generator=generator)
    inputs = torch.randn(2, 3, 11, generator=generator, dtype=torch.float64)
    bias = torch.randn(5, generator=generator)
    layer = PackedProjection.from_weight(weights, bits=bits, group_size=3, bias=bias)
    rows = inputs.float().flatten(0, 1)
    weights = layer.dequantized_weight()
    result = bias.double().expand(rows.shape[0], -1).clone()
    for group in range(4):
        part = slice(group * 3, (group + 1) * 3)
        values = rows[:, part]
        scale = values.abs().amax(1, keepdim=True) / 127
        rounded = (values / scale).round().clamp(-127, 127).double() * scale
        result += rounded @ weights[:, part].double().T
    torch.testing.assert_close(
        layer(inputs), result.float().reshape(2, 3, 5), atol=1e-6, rtol=1e-6
    )
    assert layer(torch.empty(0, 11)).shape == (0, 5)


def test_integer_reference_recovers_exact_projection_when_values_fit_the_codes():
    weight = torch.tensor([[-7.0, 3.0, 1.0, 0.0]])
    inputs = torch.tensor([127.0, -64.0, 64.0, 0.0])
    layer = PackedProjection.from_weight(
        weight, bits=4, group_size=4, bias=torch.tensor([0.5])
    )
    torch.testing.assert_close(layer(inputs), torch.tensor([-1016.5]), atol=0, rtol=0)


def test_outlier_column_runs_in_float_and_does_not_set_the_integer_activation_scale():
    weight = torch.tensor([[7.0, 2.0, 4.0]])
    inputs = torch.tensor([[127.0, 10000.0, 1.0]])
    keep = rank_residual_columns(weight, inputs, 1)
    assert keep == (1,)
    layer = PackedProjection.from_weight(
        weight, bits=4, group_size=3, residual_columns=keep
    )
    assert layer.codes.tolist() == [[[0x07, 0x04]]]
    torch.testing.assert_close(layer(inputs), torch.tensor([[20893.0]]), atol=0, rtol=0)


def test_every_outlier_can_use_an_exact_float_projection_with_bias():
    weight = torch.tensor([[3.0, 1.0]])
    layer = PackedProjection.from_weight(
        weight, residual_columns=(0, 1), bias=torch.tensor([1.0])
    )
    assert not layer.codes.any()
    torch.testing.assert_close(layer(torch.tensor([[1.0, 5.0]])), torch.tensor([[9.0]]))


def test_rescaling_keeps_large_and_small_finite_operands_in_range():
    weight = torch.tensor([[1e-30, 1e-30]])
    inputs = torch.tensor([[1e37, 1e37]])
    layer = PackedProjection.from_weight(weight, bits=8, group_size=2)
    torch.testing.assert_close(
        layer(inputs), torch.tensor([[2e7]]), rtol=1e-6, atol=1e-6
    )


def test_packed_projection_replaces_torch_linear_in_a_cpu_module():
    dense = torch.nn.Linear(4, 3)
    with torch.no_grad():
        dense.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    converted = torch.nn.Sequential(
        PackedProjection.from_linear(dense, bits=8), torch.nn.ReLU()
    )
    assert not tuple(converted.parameters())
    assert converted(torch.ones(2, 4)).shape == (2, 3)


@pytest.mark.parametrize(
    "field,value",
    [("bits", 3), ("group_size", 0), ("group_size", 131073), ("inputs", False)],
)
def test_geometry_rejects_invalid_layouts(field, value):
    args = {"bits": 4, "group_size": 3, "inputs": 5, "outputs": 2}
    args[field] = value
    with pytest.raises(ValueError):
        ProjectionShape(**args)


def test_runtime_validates_float_geometry_and_finite_inputs():
    with pytest.raises(ValueError, match="materialized dense CPU"):
        PackedProjection.from_linear(torch.nn.LazyLinear(2))
    with pytest.raises(ValueError, match="real floating-point"):
        PackedProjection.from_weight(torch.ones(2, 3, dtype=torch.int64))
    with pytest.raises(ValueError, match="unique"):
        PackedProjection.from_weight(torch.ones(2, 3), residual_columns=(1, 1))
    layer = PackedProjection.from_weight(torch.ones(2, 3))
    with pytest.raises(ValueError, match="trailing width"):
        layer(torch.ones(1, 4))
    with pytest.raises(ValueError, match="finite"):
        layer(torch.tensor([1.0, float("nan"), 0.0]))


@pytest.mark.parametrize("action", ["forward", "prepare"])
def test_deferred_activation_validation_rejects_nonfinite_in_torch_fallback(
    monkeypatch, action
):
    layer = PackedProjection.from_weight(torch.ones(3, 64), bits=4, group_size=32)
    values = torch.ones(2, 64)
    values[0, 0] = float("nan")
    with monkeypatch.context() as torch_only:
        torch_only.setattr(_cpu, "_NATIVE_QUANTIZE", None)
        torch_only.setattr(_cpu, "_NATIVE_MIN_OFFSET", None)
        call = layer if action == "forward" else layer.prepare_activations
        with pytest.raises(
            ValueError, match="Activations must be finite in float32"
        ):
            call(values)
