import pytest
import torch

import quik.projection as runtime
from quik import PackedProjection
from quik.projection import run_projections


def _projections(inputs, group_size, mode, bits, precision=None):
    generator = torch.Generator().manual_seed(73031)
    weights = (4, 4, 4) if mode == "min-offset" else (8, 4, 8)
    options = {
        "group_size": group_size,
        "activation_mode": mode,
        "activation_bits": bits,
        "activation_dtype": precision,
        "residual_columns": (0, inputs - 1),
    }
    return {
        name: PackedProjection.from_weight(
            torch.randn(outputs, inputs, generator=generator),
            bits=weight_bits,
            sparsity=sparsity,
            bias=(torch.randn(outputs, generator=generator) if name != "key" else None),
            **options,
        )
        for name, outputs, weight_bits, sparsity in zip(
            ("query", "key", "value"),
            (5, 2, 3),
            weights,
            ("dense", "2:4", "dense"),
            strict=True,
        )
    }


@pytest.mark.parametrize("inputs", [5, 13])
@pytest.mark.parametrize(
    ("mode", "bits", "precision"),
    [
        ("symmetric", 4, None),
        ("symmetric", 8, None),
        ("affine", 4, None),
        ("affine", 8, None),
        ("min-offset", 4, "float16"),
        ("min-offset", 4, "bfloat16"),
    ],
)
def test_group_execution_matches_each_packed_projection(inputs, mode, bits, precision):
    layers = _projections(inputs, 8, mode, bits, precision)
    generator = torch.Generator().manual_seed(413)
    storage = torch.randn(2, 3, 2 * inputs, generator=generator, dtype=torch.float64)
    values = storage[..., 1::2]
    values[0, 1, -1] = 70000.0
    for x in (values, values[0, 0], values[:, :0]):
        expected = {name: layer(x) for name, layer in layers.items()}
        snapshot = layers["query"].prepare_activations(x)
        for argument in (x, snapshot):
            actual = run_projections(layers, argument, fuse_cuda_epilogue=True)
            assert list(actual) == list(layers)
            for name, output in actual.items():
                assert output.dtype == torch.float32
                torch.testing.assert_close(output, expected[name], atol=0, rtol=0)


def test_cpu_run_projections_shares_raw_quantization_and_prepared_a4_decode(
    monkeypatch,
):
    layers = _projections(21, 8, "affine", 4)
    values = torch.arange(63.0).reshape(3, 21) - 19.5
    prepared = layers["query"].prepare_activations(values)
    codes = prepared._groups[0]
    address = codes.untyped_storage().data_ptr()
    original_decode = runtime.signed_codes
    original_quantize = runtime._activation_parameters
    quantizations = []
    decodes = []

    def count_quantization(rows, geometry, included):
        quantizations.append(rows.shape)
        return original_quantize(rows, geometry, included)

    def count_decode(values, bits):
        if values.untyped_storage().data_ptr() == address:
            assert bits == 4
            decodes.append(values.shape)
        return original_decode(values, bits)

    monkeypatch.setattr(runtime, "_activation_parameters", count_quantization)
    monkeypatch.setattr(runtime, "signed_codes", count_decode)
    raw = run_projections(layers, values)
    assert quantizations == [(3, 3, 8)]
    assert not decodes
    quantizations.clear()
    with monkeypatch.context() as bounded:
        bounded.setattr(runtime, "_CPU_ACTIVATION_TILE_ELEMENTS", 1)
        streamed = run_projections(layers, values)
    assert quantizations == [(3, 8), (3, 8), (3, 5)]
    quantizations.clear()
    reused = run_projections(layers, prepared)
    assert not quantizations
    assert decodes == [(3, 4)] * 3
    for name in layers:
        torch.testing.assert_close(streamed[name], raw[name], atol=0, rtol=0)
        torch.testing.assert_close(reused[name], raw[name], atol=0, rtol=0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"activation_bits": 8},
        {"activation_mode": "symmetric"},
        {"group_size": 4},
        {"residual_columns": (1,)},
    ],
)
def test_run_projections_preflights_all_layouts_before_execution(
    overrides, monkeypatch
):
    values = torch.arange(13.0).reshape(1, 13)
    options = {"group_size": 8, "activation_mode": "affine", "activation_bits": 4}
    query = PackedProjection.from_weight(torch.ones(5, 13), **options)
    mismatch = PackedProjection.from_weight(torch.ones(3, 13), **(options | overrides))
    prepared = query.prepare_activations(values)

    def unexpected(*args):
        pytest.fail("Incompatible projections should fail before execution")

    monkeypatch.setattr(runtime, "_cpu_group_products", unexpected)
    monkeypatch.setattr(runtime, "_activation_parameters", unexpected)
    for argument in (values, prepared):
        with pytest.raises(
            ValueError, match="Projection 'value': Prepared activation layout"
        ):
            run_projections({"query": query, "value": mismatch}, argument)


def test_run_projections_validates_mapping_residual_indices_and_option():
    layer = PackedProjection.from_weight(torch.ones(2, 5), residual_columns=(1,))
    values = torch.ones(2, 5)
    with pytest.raises(ValueError, match="nonempty mapping"):
        run_projections({}, values)
    with pytest.raises(TypeError, match="Projection 'key' must be a PackedProjection"):
        run_projections({"query": layer, "key": torch.nn.Linear(5, 2)}, values)
    with pytest.raises(TypeError, match="must be a boolean"):
        run_projections({"query": layer}, values, fuse_cuda_epilogue="true")
    with pytest.raises(TypeError, match="cuda_mma must be a boolean"):
        run_projections({"query": layer}, values, cuda_mma="true")
    with pytest.raises(TypeError, match="cuda_quantize must be a boolean"):
        run_projections({"query": layer}, values, cuda_quantize="true")
    layer.residual_columns.fill_(5)
    with pytest.raises(ValueError, match="Projection 'query': Residual columns"):
        run_projections({"query": layer}, values)


@pytest.mark.parametrize(
    ("request_tiling", "request_mma", "request_quantization"),
    [(False, False, False), (True, False, True), (True, True, True)],
)
def test_cuda_run_projections_dispatches_one_snapshot_through_existing_calls(
    monkeypatch,
    request_tiling,
    request_mma,
    request_quantization,
):
    layers = _projections(5, 8, "affine", 4)
    values = torch.ones(3, 5)
    snapshot = object()
    prepared = []
    executed = []

    def prepare(layer, inputs, *, cuda_quantize=False):
        assert cuda_quantize == request_quantization
        prepared.append((layer, inputs))
        return snapshot

    def forward(
        layer, activations, *, fuse_cuda_epilogue, cuda_tiled=False, cuda_mma=False
    ):
        assert activations is snapshot and fuse_cuda_epilogue
        assert cuda_tiled == request_tiling
        assert cuda_mma == request_mma
        executed.append(layer)
        return torch.zeros(3, layer.shape.outputs)

    monkeypatch.setattr(
        PackedProjection,
        "_execution_device",
        lambda self, **kwargs: torch.device("cuda:0"),
    )
    monkeypatch.setattr(PackedProjection, "prepare_activations", prepare)
    monkeypatch.setattr(PackedProjection, "forward", forward)
    result = run_projections(
        layers,
        values,
        fuse_cuda_epilogue=True,
        cuda_tiled=request_tiling,
        cuda_mma=request_mma,
        cuda_quantize=request_quantization,
    )
    assert len(prepared) == 1 and prepared[0][0] is layers["query"]
    assert prepared[0][1] is values
    assert executed == list(layers.values())
    assert [output.shape for output in result.values()] == [(3, 5), (3, 2), (3, 3)]
