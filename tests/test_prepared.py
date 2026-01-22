from dataclasses import FrozenInstanceError

import pytest
import torch

import slatequant.projection as projection_runtime
from slatequant import PackedProjection, PreparedActivations, _cpu


@pytest.mark.parametrize("inputs", [5, 13])
@pytest.mark.parametrize(
    ("mode", "precision", "input_dtype"),
    [
        ("symmetric", None, torch.float32),
        ("affine", None, torch.float64),
        ("min-offset", "float16", torch.float16),
        ("min-offset", "bfloat16", torch.bfloat16),
    ],
)
def test_prepared_activations_share_across_dense_and_sparse_targets(
    inputs, mode, precision, input_dtype
):
    generator = torch.Generator().manual_seed(2409)
    source = torch.randn(2, 3, inputs * 2, generator=generator).to(input_dtype)
    values = source[..., 1::2]
    options = {
        "group_size": 8,
        "activation_mode": mode,
        "activation_dtype": precision,
        "residual_columns": (1, inputs - 1),
    }
    dense = PackedProjection.from_weight(
        torch.randn(3, inputs, generator=generator), bits=4, **options
    )
    sparse = PackedProjection.from_weight(
        torch.randn(5, inputs, generator=generator),
        bits=4 if mode == "min-offset" else 8,
        sparsity="2:4",
        bias=torch.arange(5.0),
        **options,
    )
    for activation in (values, values[0, 0], values[:, :0]):
        prepared = dense.prepare_activations(activation)
        assert isinstance(prepared, PreparedActivations)
        assert (
            prepared.shape == activation.shape and prepared.device == activation.device
        )
        torch.testing.assert_close(dense(prepared), dense(activation), rtol=0, atol=0)
        torch.testing.assert_close(
            sparse(input=prepared, fuse_cuda_epilogue=True),
            sparse(activation),
            rtol=0,
            atol=0,
        )


def test_prepared_qkv_quantizes_each_group_once(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_QUANTIZE", None)
    generator = torch.Generator().manual_seed(572)
    qkv = [
        PackedProjection.from_weight(
            torch.randn(outputs, 19, generator=generator),
            bits=8,
            group_size=8,
            activation_mode="affine",
            residual_columns=(2, 17),
        )
        for outputs in (7, 5, 5)
    ]
    values = torch.randn(6, 19, generator=generator)
    original = projection_runtime._activation_parameters
    groups = []

    def count(values, shape, included):
        groups.append(values.shape[-2] if values.ndim == 3 else 1)
        return original(values, shape, included)

    monkeypatch.setattr(projection_runtime, "_activation_parameters", count)
    expected = [layer(values) for layer in qkv]
    assert sum(groups) == 9
    groups.clear()
    prepared = qkv[0].prepare_activations(values)
    for actual, reference in zip(
        (layer(prepared) for layer in qkv), expected, strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert groups == [3]


def test_prepared_input_keeps_a_snapshot_and_residual_identity():
    layer = PackedProjection.from_weight(
        torch.tensor([[7.0, 5.0, -1.0, 6.0]]),
        activation_mode="min-offset",
        residual_columns=(2,),
    )
    values = torch.tensor([[3.5, 5.1, 70000.0, 9.0]])
    expected = layer(values)
    with torch.inference_mode():
        prepared = layer.prepare_activations(values)
    values.zero_()
    torch.testing.assert_close(layer(prepared), expected, rtol=0, atol=0)
    with pytest.raises(FrozenInstanceError):
        prepared._shape = values.shape
    with pytest.raises(TypeError, match="prepare_activations"):
        PreparedActivations()
    layer.residual_columns.fill_(3)
    with pytest.raises(ValueError, match="layout does not match"):
        layer(prepared)


@pytest.mark.parametrize(
    ("inputs", "overrides"),
    [
        (10, {}),
        (9, {"group_size": 4}),
        (9, {"activation_mode": "affine"}),
        (9, {"activation_dtype": "bfloat16"}),
        (9, {"bits": 8}),
        (9, {"residual_columns": (3,)}),
    ],
)
def test_prepared_input_rejects_a_different_activation_layout(inputs, overrides):
    options = {
        "bits": 4,
        "group_size": 8,
        "activation_mode": "min-offset",
        "residual_columns": (2,),
    }
    source = PackedProjection.from_weight(torch.ones(2, 9), **options)
    prepared = source.prepare_activations(torch.linspace(-4.0, 4.0, 9))
    target = PackedProjection.from_weight(
        torch.ones(3, inputs), **(options | overrides)
    )
    with pytest.raises(ValueError, match="layout does not match"):
        target(prepared)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (torch.tensor([1, 2, 3]), "floating-point tensor"),
        (torch.tensor([1.0, torch.nan, 3.0]), "finite in float32"),
        (torch.tensor(5.0), "trailing width"),
        (torch.ones(2, 2), "trailing width"),
        (torch.ones(3).to_sparse(), "materialized dense"),
    ],
)
def test_preparation_and_raw_forward_validate_the_same_inputs(values, message):
    layer = PackedProjection.from_weight(torch.ones(1, 3))
    with pytest.raises(ValueError, match=message):
        layer(values)
    with pytest.raises(ValueError, match=message):
        layer.prepare_activations(values)
