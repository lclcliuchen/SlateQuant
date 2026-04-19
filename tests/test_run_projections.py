import pytest
import torch

import slatequant.projection as runtime
from slatequant import PackedProjection, _cpu
from slatequant.projection import run_projections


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
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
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


def test_single_row_reuses_decoded_full_weights(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    rng = torch.Generator().manual_seed(39413)
    options = {
        "group_size": 16,
        "activation_mode": "min-offset",
        "activation_bits": 4,
        "activation_dtype": "float16",
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(count, 35, generator=rng), bits=4, **options
        )
        for name, count in (("query", 17), ("key", 9))
    }
    values = torch.randn(1, 35, generator=rng)
    expected = {name: layer(values) for name, layer in layers.items()}
    for layer in layers.values():
        layer.__dict__.pop("_integer_weight_cache", None)
    codes = {
        layer.codes.untyped_storage().data_ptr() for layer in layers.values()
    }
    original_decode = runtime.signed_codes
    decoded = []

    def count_decode(tensor, bits):
        if tensor.untyped_storage().data_ptr() in codes:
            decoded.append(tensor.shape)
        return original_decode(tensor, bits)

    monkeypatch.setattr(runtime, "signed_codes", count_decode)
    first = run_projections(layers, values)
    assert len(decoded) == len(layers)
    decoded.clear()
    second = run_projections(layers, values)
    assert not decoded
    for name in layers:
        for actual in (first, second):
            torch.testing.assert_close(
                actual[name], expected[name], atol=0, rtol=0
            )


@pytest.mark.parametrize(
    ("mode", "weight_bits", "activation_bits", "dtype"),
    [
        ("symmetric", (4, 4, 4), 4, None),
        ("symmetric", (8, 4, 8), 8, None),
        ("affine", (4, 8, 4), 4, None),
        ("affine", (8, 8, 8), 8, None),
        ("min-offset", (4, 4, 4), 4, "bfloat16"),
        ("min-offset", (8, 8, 8), 8, "float16"),
    ],
)
def test_joint_dense_uses_one_integer_product_per_group(
    monkeypatch, mode, weight_bits, activation_bits, dtype
):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    rng = torch.Generator().manual_seed(17333)
    options = {
        "group_size": 33,
        "activation_mode": mode,
        "activation_bits": activation_bits,
        "activation_dtype": dtype,
        "residual_columns": (3, 69),
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(count, 71, generator=rng),
            bits=bits,
            bias=torch.randn(count, generator=rng) if name != "key" else None,
            **options,
        )
        for name, count, bits in zip(
            ("query", "key", "value"), (37, 13, 11), weight_bits, strict=True
        )
    }
    values = torch.randn(2, 3, 142, generator=rng)[..., ::2]
    values[0, 0, :33] = -99
    values[0, 0, 1] = -255
    values[..., 3] = 70000
    expected = {name: layer(values) for name, layer in layers.items()}
    prepared = layers["query"].prepare_activations(values)
    observed = []
    dot = runtime.integer_mm

    def check_product(activations, weights):
        assert activations.dtype == weights.dtype == torch.int8
        expected_dot = activations.long() @ weights.long().T
        result = dot(activations, weights)
        assert torch.equal(result.long(), expected_dot)
        observed.append((activations.shape, weights.shape, int(activations.min())))
        return result

    monkeypatch.setattr(runtime, "integer_mm", check_product)
    for argument in (values, prepared):
        actual = run_projections(layers, argument)
        assert list(actual) == list(layers)
        for name in layers:
            assert torch.equal(
                actual[name].contiguous().view(torch.int32),
                expected[name].contiguous().view(torch.int32),
            )

    assert [(left, right) for left, right, _ in observed] == [
        ((6, 33), (61, 33)),
        ((6, 33), (61, 33)),
        ((6, 5), (61, 5)),
    ] * 2
    if mode != "symmetric":
        assert any(
            minimum == -(1 << (activation_bits - 1)) for _, _, minimum in observed
        )


def test_joint_dense_reuses_decoded_weight_groups(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    rng = torch.Generator().manual_seed(27451)
    options = {
        "group_size": 16,
        "activation_mode": "min-offset",
        "activation_bits": 4,
        "activation_dtype": "float16",
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(count, 35, generator=rng),
            bits=4,
            **options,
        )
        for name, count in (("query", 17), ("key", 9))
    }
    values = torch.randn(3, 35, generator=rng)
    expected = {name: layer(values) for name, layer in layers.items()}
    for layer in layers.values():
        layer.__dict__.pop("_integer_weight_cache", None)
    codes = {
        layer.codes.untyped_storage().data_ptr(): layer.shape.groups
        for layer in layers.values()
    }
    original_decode = runtime.signed_codes
    decoded = []

    def count_decode(tensor, bits):
        if tensor.untyped_storage().data_ptr() in codes:
            decoded.append((tensor.shape, bits))
        return original_decode(tensor, bits)

    monkeypatch.setattr(runtime, "signed_codes", count_decode)
    first = run_projections(layers, values)
    assert len(decoded) == len(layers)
    decoded.clear()
    second = run_projections(layers, values)
    assert not decoded
    for name in layers:
        for actual in (first, second):
            torch.testing.assert_close(
                actual[name], expected[name], atol=0, rtol=0
            )


def test_joined_dense_cache_reuses_tensors_and_tracks_buffer_changes():
    rng = torch.Generator().manual_seed(61921)
    options = {
        "group_size": 16,
        "activation_mode": "min-offset",
        "activation_bits": 4,
        "activation_dtype": "float16",
    }
    layers = tuple(
        PackedProjection.from_weight(
            torch.randn(count, 35, generator=rng), bits=4, **options
        )
        for count in (17, 9)
    )
    width = layers[0].shape.stored_width
    first = runtime._cpu_joined_dense_full(layers, width)
    second = runtime._cpu_joined_dense_full(layers, width)
    assert all(left is right for left, right in zip(first, second, strict=True))
    assert first[0].shape == (layers[0].shape.groups, 26, width)
    assert first[1].shape == (26, layers[0].shape.groups)
    assert first[2].shape == (layers[0].shape.groups, 26)
    layers[1]._apply(lambda tensor: tensor.clone())
    third = runtime._cpu_joined_dense_full(layers, width)
    assert third[0] is not first[0]
    assert torch.equal(third[0], first[0])
    assert torch.equal(third[1], first[1])
    assert torch.equal(third[2], first[2])
    layers[1].scales.mul_(2.0)
    fourth = runtime._cpu_joined_dense_full(layers, width)
    assert fourth[1] is not third[1]
    assert fourth[2] is not third[2]
    assert torch.equal(fourth[1], torch.cat([layer.scales for layer in layers]))
    assert torch.equal(
        fourth[2], torch.cat([layer.scales.T for layer in layers], dim=1)
    )


def test_joint_dense_reuses_weight_sums(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    rng = torch.Generator().manual_seed(5189)
    options = {
        "group_size": 16,
        "activation_mode": "affine",
        "activation_bits": 4,
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(count, 35, generator=rng), bits=4, **options
        )
        for name, count in (("query", 17), ("key", 9))
    }
    values = torch.randn(3, 35, generator=rng)
    first = run_projections(layers, values)
    cache = layers["query"].__dict__.get(runtime._JOINT_SUM_CACHE)
    assert cache is not None
    assert set(cache[1]) == {(0, 16), (1, 16), (2, 3)}
    assert all(sums.shape == (26,) for sums in cache[1].values())
    second = run_projections(layers, values)
    assert layers["query"].__dict__[runtime._JOINT_SUM_CACHE] is cache
    for name in layers:
        assert torch.equal(second[name], first[name])


def test_dense_group_reuses_weight_sums(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    rng = torch.Generator().manual_seed(2219)
    layer = PackedProjection.from_weight(
        torch.randn(17, 35, generator=rng),
        bits=4,
        group_size=16,
        activation_mode="affine",
        activation_bits=4,
    )
    values = torch.randn(3, 35, generator=rng)
    first = layer(values)
    cache = layer.__dict__.get("_weight_sum_cache")
    assert cache is not None
    assert set(cache) == {
        (0, 16, None, None, None),
        (1, 16, None, None, None),
        (2, 3, None, None, None),
    }
    second = layer(values)
    assert layer.__dict__["_weight_sum_cache"] is cache
    torch.testing.assert_close(second, first, atol=0, rtol=0)
    layer._apply(lambda tensor: tensor.clone())
    assert "_weight_sum_cache" not in layer.__dict__
    torch.testing.assert_close(layer(values), first, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("rows", "group_size", "weight_budget", "dot_budget", "sparsity", "expected_joint"),
    [
        (6, 8, 8 * 9, 6 * 9, "dense", True),
        (6, 8, 8 * 9 - 1, 6 * 9, "dense", False),
        (6, 8, 8 * 9, 6 * 9 - 1, "dense", False),
        (6, 5, 5 * 9, 6 * 9, "dense", False),
        (6, 5, 6 * 9, 6 * 9, "dense", True),
        (1, 8, 8 * 9, 6 * 9, "dense", False),
        (0, 8, 8 * 9, 6 * 9, "dense", False),
        (6, 8, 8 * 9, 6 * 9, "2:4", False),
    ],
)
def test_joint_dense_respects_weight_and_dot_bounds(
    monkeypatch, rows, group_size, weight_budget, dot_budget, sparsity, expected_joint
):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    rng = torch.Generator().manual_seed(18385)
    values = torch.randn(rows, 17, generator=rng)
    query = PackedProjection.from_weight(
        torch.randn(5, 17, generator=rng), group_size=group_size
    )
    key = PackedProjection.from_weight(
        torch.randn(4, 17, generator=rng), group_size=group_size, sparsity=sparsity
    )
    expected = {"query": query(values), "key": key(values)}
    joint = runtime._cpu_joint_dense_products
    observed = []

    def check_joint(layers, groups, row_count, widths):
        observed.append((row_count, widths))
        decoded_width = layers[0].codes.shape[-1] * (8 // layers[0].shape.bits)
        assert sum(widths) * decoded_width <= weight_budget
        assert sum(widths) * row_count <= dot_budget
        return joint(layers, groups, row_count, widths)

    monkeypatch.setattr(runtime, "_CPU_JOINT_WEIGHT_ELEMENTS", weight_budget)
    monkeypatch.setattr(runtime, "_CPU_JOINT_DOT_ELEMENTS", dot_budget)
    monkeypatch.setattr(runtime, "_cpu_joint_dense_products", check_joint)
    actual = run_projections({"query": query, "key": key}, values)
    assert observed == ([(6, (5, 4))] if expected_joint else [])
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("prepared", [False, True])
def test_shared_cpu_execution_preserves_custom_weight_decoding(
    monkeypatch, rows, prepared
):
    class ReversedProjection(PackedProjection):
        def _integer_weights(self, group, width):
            return super()._integer_weights(group, width).neg()

    monkeypatch.setattr(runtime, "_CPU_DENSE_DOT_TILE_ELEMENTS", 3)
    weights = torch.tensor(
        [
            [7.0, -4, 2, 0, -7, 2, 3, 4],
            [1.0, 2, 3, 7, 2, 7, 0, -1],
            [-7.0, 0, -3, 2, 7, -2, -6, 1],
        ]
    )
    values = torch.tensor([7.0, 1, -4, 0, -7, -2, 1, 3])
    values = values * torch.arange(1, rows + 1)[:, None]
    reference = (values.long() @ weights.long().T).float()
    options = {"group_size": 4, "bits": 4, "activation_bits": 4}
    standard = PackedProjection.from_weight(weights, **options)
    reversed_layer = ReversedProjection.from_weight(weights, **options)
    argument = standard.prepare_activations(values) if prepared else values
    actual = run_projections(
        {"standard": standard, "reversed": reversed_layer}, argument
    )
    assert torch.equal(actual["standard"], reference)
    assert torch.equal(actual["reversed"], reference.neg())
    assert torch.equal(reversed_layer(argument), reference.neg())


@pytest.mark.parametrize(
    ("mode", "weight_bits", "activation_bits", "dtype"),
    [
        ("symmetric", (4, 4, 4), 4, None),
        ("affine", (4, 8, 4), 4, None),
        ("min-offset", (8, 8, 8), 8, "float16"),
        ("min-offset", (4, 4, 4), 4, "bfloat16"),
    ],
)
def test_single_row_joins_dense_weights_only_within_the_decode_budget(
    monkeypatch, mode, weight_bits, activation_bits, dtype
):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    rng = torch.Generator().manual_seed(8911)
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(count, 71, generator=rng),
            bits=bits,
            group_size=33,
            activation_bits=activation_bits,
            activation_mode=mode,
            activation_dtype=dtype,
            residual_columns=(3, 69),
            bias=torch.randn(count, generator=rng),
        )
        for name, count, bits in zip(
            ("query", "key", "value"), (11, 5, 3), weight_bits, strict=True
        )
    }
    values = torch.randn(142, generator=rng)[::2]
    values[0], values[3] = -255, 70000
    prepared = layers["query"].prepare_activations(values)
    expected = {name: layer(values) for name, layer in layers.items()}
    decoded = sum(
        layer.codes.numel() * (8 // layer.shape.bits) for layer in layers.values()
    )
    observed = []
    bmm = torch.bmm

    def check_bmm(weights, activations):
        assert activations.dtype == weights.dtype == torch.int32
        assert activations.shape == (3, 33, 1)
        expected_dot = weights.long() @ activations.long()
        try:
            actual_dot = bmm(weights, activations)
        except NotImplementedError:
            actual_dot = expected_dot.int()
        assert torch.equal(actual_dot.long(), expected_dot)
        observed.append(weights.shape)
        return actual_dot

    monkeypatch.setattr(torch, "bmm", check_bmm)
    for budget, shapes in (
        (decoded, [(3, 19, 33)]),
        (decoded - 1, [(3, 11, 33), (3, 5, 33), (3, 3, 33)]),
    ):
        monkeypatch.setattr(runtime, "_CPU_SINGLE_ROW_WEIGHT_ELEMENTS", budget)
        for argument in (values, prepared):
            observed.clear()
            actual = run_projections(layers, argument)
            assert observed == shapes
            for name in layers:
                assert torch.equal(
                    actual[name].contiguous().view(torch.int32),
                    expected[name].contiguous().view(torch.int32),
                )


def test_single_row_join_falls_back_on_an_unsupported_batched_dot(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    values = torch.arange(7.0)
    layers = {
        "query": PackedProjection.from_weight(torch.eye(7), group_size=3),
        "key": PackedProjection.from_weight(torch.ones(3, 7), group_size=3),
    }
    expected = {name: layer(values) for name, layer in layers.items()}
    observed = []

    def unavailable(weights, activations):
        observed.append((weights.shape, activations.shape))
        raise NotImplementedError("CPU integer batched matmul is unavailable")

    monkeypatch.setattr(torch, "bmm", unavailable)
    actual = run_projections(layers, values)
    assert observed == [((3, 10, 3), (3, 3, 1))]
    for name in layers:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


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


def test_prepare_validates_cpu_layouts_and_run_projections_defers_them(monkeypatch):
    layers = _projections(13, 8, "affine", 4)
    generator = torch.Generator().manual_seed(7143)
    values = torch.randn(2, 13, generator=generator)
    calls = []
    original = PackedProjection._validate_layout

    def track(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PackedProjection, "_validate_layout", track)
    prepared = layers["query"].prepare_activations(values)
    assert calls == [layers["query"]]
    calls.clear()
    run_projections(layers, values)
    run_projections(layers, prepared)
    assert calls == []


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
