import pytest
import torch

from slatequant import PackedProjection, _cpu, projection, run_projections


@pytest.mark.parametrize(
    ("rows", "width", "outputs", "dtype", "device", "expected"),
    [
        (4, 32, 32, torch.int8, "cpu", True),
        (3, 32, 32, torch.int8, "cpu", False),
        (4, 31, 32, torch.int8, "cpu", False),
        (4, 32, 31, torch.int8, "cpu", False),
        (4, 131_071, 32, torch.int8, "cpu", True),
        (4, 131_072, 32, torch.int8, "cpu", False),
        (4, 32, 32, torch.int32, "cpu", False),
        (4, 32, 32, torch.int8, "meta", False),
    ],
)
def test_cpu_int8_dispatch_thresholds(
    monkeypatch, rows, width, outputs, dtype, device, expected
):
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
    monkeypatch.setattr(_cpu, "_INT8_MM", object())
    activations = torch.empty((rows, width), dtype=dtype, device=device)
    assert _cpu.use_int8_mm(activations, outputs) is expected


def test_widened_build_uses_native_int8_only_for_large_output_tiles(monkeypatch):
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", True)
    monkeypatch.setattr(_cpu, "_INT8_MM", object())
    monkeypatch.setattr(_cpu.torch, "get_num_threads", lambda: 8)
    narrow = torch.empty((4, 128), dtype=torch.int8)
    wide = torch.empty((32, 128), dtype=torch.int8)
    assert not _cpu.use_int8_mm(narrow, 511)
    assert not _cpu.use_int8_mm(narrow, 1024)
    assert not _cpu.use_int8_mm(narrow, 2048)
    assert not _cpu.use_int8_mm(narrow, 4096)
    assert _cpu.use_int8_mm(wide, 512)
    assert not _cpu.use_int8_mm(torch.empty((16, 128), dtype=torch.int8), 511)
    assert not _cpu.use_int8_mm(torch.empty((8, 128), dtype=torch.int8), 2048)
    assert _cpu.use_int8_mm(torch.empty((8, 128), dtype=torch.int8), 4096)
    assert _cpu.use_int8_mm(torch.empty((16, 128), dtype=torch.int8), 2048)
    assert not _cpu.use_int8_mm(torch.empty((16, 31), dtype=torch.int8), 2048)
    assert not _cpu.use_int8_mm(torch.empty((16, 128), dtype=torch.int32), 2048)
    with monkeypatch.context() as single:
        single.setattr(_cpu.torch, "get_num_threads", lambda: 1)
        assert not _cpu.use_int8_mm(wide, 512)
        assert not _cpu.use_int8_mm(wide, 4096)


def test_widened_build_matches_weight_widening_to_selected_dots(monkeypatch):
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", True)
    monkeypatch.setattr(_cpu, "_INT8_MM", object())
    monkeypatch.setattr(_cpu.torch, "get_num_threads", lambda: 8)
    activations = torch.empty((16, 128), dtype=torch.int8)
    large = torch.ones((2048, 128), dtype=torch.int8)
    small = torch.ones((512, 128), dtype=torch.int8)
    assert _cpu.sparse_tile_weights(large, activations) is large
    widened = _cpu.sparse_tile_weights(small, activations)
    assert widened.dtype == torch.int32
    torch.testing.assert_close(widened, small.to(torch.int32), rtol=0, atol=0)
    int32 = torch.empty((4, 128), dtype=torch.int32)
    assert _cpu.sparse_tile_weights(large, int32).dtype == torch.int32
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
    assert _cpu.sparse_tile_weights(small, activations) is small


@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
def test_large_output_tiles_reach_native_int8_with_exact_outputs(monkeypatch, sparsity):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    monkeypatch.setattr(_cpu.torch, "get_num_threads", lambda: 8)
    rng = torch.Generator().manual_seed(9417)
    layer = PackedProjection.from_weight(
        torch.randn(512, 512, generator=rng),
        bits=4,
        group_size=128,
        sparsity=sparsity,
        activation_bits=4,
    )
    values = torch.randn(32, 512, generator=rng)
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", True)
        fallback.setattr(_cpu, "_INT8_MM", None)
        expected = layer(values)

    def native(left, right):
        calls.append((left.shape, right.shape))
        return (left.to(torch.int64) @ right.to(torch.int64)).to(torch.int32)

    calls = []
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", True)
    monkeypatch.setattr(_cpu, "_INT8_MM", native)
    actual = layer(values)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert calls == [((32, 128), (128, 512))] * 4


def test_signed_int8_dot_stays_exact_at_the_accumulator_bound():
    width = 131_071
    activations = torch.full((4, width), -128, dtype=torch.int8)
    weights = torch.full((32, width), -128, dtype=torch.int8)
    weights[0].fill_(127)
    dots = _cpu.integer_mm(activations, weights)
    expected = torch.full((4, 32), 128 * 128 * width, dtype=torch.int32)
    expected[:, 0] = -128 * 127 * width
    torch.testing.assert_close(dots, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("mode", "bits", "activation_bits", "precision"),
    [
        ("symmetric", 4, 4, None),
        ("affine", 4, 8, None),
        ("min-offset", 8, 8, "float16"),
        ("min-offset", 8, 8, "bfloat16"),
    ],
)
def test_dense_native_products_match_int32_for_shared_prepared_and_raw_inputs(
    monkeypatch, mode, bits, activation_bits, precision
):
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
    monkeypatch.setattr(projection, "_CPU_JOINT_WEIGHT_ELEMENTS", 0)
    rng = torch.Generator().manual_seed(1923)
    options = {
        "group_size": 33,
        "bits": bits,
        "activation_bits": activation_bits,
        "activation_mode": mode,
        "activation_dtype": precision,
        "residual_columns": (3, 69),
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(count, 71, generator=rng),
            bias=torch.randn(count, generator=rng),
            **options,
        )
        for name, count in (("query", 35), ("key", 33), ("value", 5))
    }
    values = torch.randn(2, 3, 142, generator=rng)[..., ::2]
    values[0, 0, :33] = 0
    values[0, 0, 0] = -255
    values[0, 0, 3] = 70000
    snapshot = layers["query"].prepare_activations(values)

    native = _cpu._INT8_MM
    with monkeypatch.context() as disabled:
        disabled.setattr(_cpu, "_INT8_MM", None)
        expected = run_projections(layers, values)

    calls = []

    def check(left, right):
        assert left.dtype == right.dtype == torch.int8
        assert left.is_contiguous() and right.t().is_contiguous()
        calls.append((left.shape, right.shape, int(left.min())))
        reference = (left.to(torch.int64) @ right.to(torch.int64)).to(torch.int32)
        if native is not None:
            try:
                actual = native(left, right)
            except NotImplementedError:
                return reference
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            return actual
        return reference

    monkeypatch.setattr(_cpu, "_INT8_MM", check)
    for given in (values, snapshot):
        actual = run_projections(layers, given)
        for name in layers:
            assert torch.equal(
                actual[name].view(torch.int32), expected[name].view(torch.int32)
            )
    assert [(left, right) for left, right, _ in calls] == [
        ((6, 33), (33, 35)),
        ((6, 33), (33, 33)),
    ] * 4
    if mode != "symmetric":
        assert any(minimum == -128 for _, _, minimum in calls)


def test_unsupported_int8_backend_falls_back_without_changing_products(monkeypatch):
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
    activations = torch.arange(160, dtype=torch.int32).to(torch.int8).reshape(4, 40)
    weights = torch.arange(1280, dtype=torch.int32).to(torch.int8).reshape(32, 40)
    expected = activations.to(torch.int32) @ weights.to(torch.int32).T
    calls = []

    def unsupported(left, right):
        calls.append((left.shape, right.shape))
        raise NotImplementedError("CPU int8 backend is unavailable")

    monkeypatch.setattr(_cpu, "_INT8_MM", unsupported)
    torch.testing.assert_close(
        _cpu.integer_mm(activations, weights), expected, rtol=0, atol=0
    )
    assert calls == [((4, 40), (40, 32))]


@pytest.mark.parametrize(
    ("bits", "mode", "activation_bits", "precision"),
    [
        (4, "symmetric", 4, None),
        (4, "affine", 8, None),
        (4, "min-offset", 4, "bfloat16"),
        (8, "min-offset", 8, "float16"),
    ],
)
def test_dense_integer_tiles_bound_decoding_and_dots_at_odd_group_tails(
    monkeypatch, bits, mode, activation_bits, precision
):
    rng = torch.Generator().manual_seed(89223)
    values = torch.randn(13, 262, generator=rng)[:, ::2]
    values[0, :65] = -93
    values[0, 1] = -255
    values[:, 3] = 70000
    layer = PackedProjection.from_weight(
        torch.randn(67, 131, generator=rng),
        bits=bits,
        group_size=65,
        bias=torch.randn(67, generator=rng),
        activation_mode=mode,
        activation_bits=activation_bits,
        activation_dtype=precision,
        residual_columns=(3, 129),
    )
    prepared = layer.prepare_activations(values)
    expected = layer(values)
    # Keep the default dispatch as the oracle. The instrumented calls below
    # must reach the portable tiler even on builds supporting 13 native rows.
    monkeypatch.setattr(_cpu, "_NATIVE_ROW_LIMIT", 1)
    decoded_width = layer.codes.shape[-1] * (8 // bits)
    weight_limit = 33 * decoded_width - 1
    dot_limit = 160
    decoded = []
    dotted = []
    weights = PackedProjection._integer_weights
    dot = projection.integer_mm

    def check_decode(self, group, width, columns=slice(None)):
        count = self.codes[columns, group].shape[0]
        assert count * decoded_width <= weight_limit
        decoded.append((group, count))
        return weights(self, group, width, columns)

    def check_dot(activations, weights):
        rows = activations.shape[0]
        columns = weights.shape[0]
        assert rows * columns <= dot_limit
        result = dot(activations, weights)
        assert torch.equal(result.long(), activations.long() @ weights.long().T)
        dotted.append((activations.shape[1], rows, columns))
        return result

    monkeypatch.setattr(projection, "_CPU_DENSE_WEIGHT_TILE_ELEMENTS", weight_limit)
    monkeypatch.setattr(projection, "_CPU_DENSE_DOT_TILE_ELEMENTS", dot_limit)
    monkeypatch.setattr(PackedProjection, "_integer_weights", check_decode)
    monkeypatch.setattr(projection, "integer_mm", check_dot)
    for argument in (values, prepared):
        actual = layer(argument)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert (
        decoded == [(group, count) for group in range(3) for count in (32, 32, 3)] * 2
    )
    assert (
        dotted
        == [
            (width, rows, columns)
            for width in (65, 65, 1)
            for columns in (32, 32, 3)
            for rows in (5, 5, 3)
        ]
        * 2
    )


@pytest.mark.parametrize(
    ("bits", "mode", "activation_bits", "precision"),
    [
        (4, "symmetric", 4, None),
        (4, "affine", 8, None),
        (8, "min-offset", 8, "float16"),
        (8, "min-offset", 8, "bfloat16"),
    ],
)
def test_sparse_int8_expands_bounded_tiles_and_keeps_outputs_exact(
    monkeypatch, bits, mode, activation_bits, precision
):
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
    rng = torch.Generator().manual_seed(8247)
    values = torch.randn(35, 266, generator=rng)[:, ::2]
    values[0, :64] = 0.0
    values[0, 1] = -255.0
    values[:, 3] = 70000
    layer = PackedProjection.from_weight(
        torch.randn(69, 133, generator=rng),
        bits=bits,
        group_size=64,
        bias=torch.randn(69, generator=rng),
        sparsity="2:4",
        activation_mode=mode,
        activation_bits=activation_bits,
        activation_dtype=precision,
        residual_columns=(3, 129, 132),
    )
    prepared = layer.prepare_activations(values)
    original_buffers = {key: value.clone() for key, value in layer.state_dict().items()}
    with monkeypatch.context() as disabled:
        disabled.setattr(_cpu, "_INT8_MM", None)
        expected = layer(prepared)

    native = _cpu._INT8_MM
    weights = PackedProjection._integer_weights
    expansions = []
    calls = []

    def track_weight_tile(self, group, width, columns=slice(None)):
        result = weights(self, group, width, columns)
        assert result.dtype == torch.int8
        assert result.numel() <= projection._SPARSE_TILE_ELEMENTS
        expansions.append((group, width, result.shape[0]))
        return result

    def track_integer_dot(left, right):
        calls.append((left.shape, right.shape, int(left.min())))
        reference = (left.to(torch.int64) @ right.to(torch.int64)).to(torch.int32)
        if native is not None:
            try:
                actual = native(left, right)
            except NotImplementedError:
                return reference
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            return actual
        return reference

    monkeypatch.setattr(projection, "_SPARSE_TILE_ELEMENTS", 2048)
    monkeypatch.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
    monkeypatch.setattr(_cpu, "_INT8_MM", track_integer_dot)
    monkeypatch.setattr(PackedProjection, "_integer_weights", track_weight_tile)
    for given in (values, prepared):
        assert torch.equal(layer(given).view(torch.int32), expected.view(torch.int32))
    assert (
        expansions
        == [(group, 64, size) for group in (0, 1) for size in (32, 32, 5)] * 2
    )
    assert [(left, right) for left, right, _ in calls] == [((32, 64), (64, 32))] * 8
    if mode != "symmetric":
        assert any(minimum == -128 for _, _, minimum in calls)
    assert all(
        torch.equal(value, original_buffers[key])
        for key, value in layer.state_dict().items()
    )


def test_sparse_int8_uses_gather_when_budget_cannot_hold_native_width(monkeypatch):
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
    generator = torch.Generator().manual_seed(4134)
    layer = PackedProjection.from_weight(
        torch.randn(50, 77, generator=generator),
        group_size=64,
        sparsity="2:4",
    )
    values = torch.randn(8, 77, generator=generator)
    with monkeypatch.context() as disabled:
        disabled.setattr(_cpu, "_INT8_MM", None)
        expected = layer(values)

    def unexpected(*args):
        pytest.fail("The dense scratch budget should select the sparse gather path")

    monkeypatch.setattr(projection, "_SPARSE_TILE_ELEMENTS", 31 * 64)
    monkeypatch.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
    monkeypatch.setattr(_cpu, "_INT8_MM", unexpected)
    monkeypatch.setattr(PackedProjection, "_integer_weights", unexpected)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))


def test_macos_torch28_keeps_bounded_sparse_tiles_and_widens_dot_products(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    monkeypatch.setattr(_cpu, "_NATIVE_SPARSE_ROWS", {})
    generator = torch.Generator().manual_seed(8093)
    values = torch.randn(39, 129, generator=generator)
    values[0, 0] = -255
    values[:, 3] = 70000
    options = {
        "bits": 8,
        "group_size": 64,
        "activation_mode": "min-offset",
        "residual_columns": (3, 128),
    }
    layers = {
        "query": PackedProjection.from_weight(
            torch.randn(67, 129, generator=generator), **options
        ),
        "key": PackedProjection.from_weight(
            torch.randn(67, 129, generator=generator), sparsity="2:4", **options
        ),
    }
    with monkeypatch.context() as fallback:
        fallback.setattr(_cpu, "_INT8_MM", None)
        fallback.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
        expected_batch = run_projections(layers, values)
        expected_row = run_projections(layers, values[:1])

    def reject_native(*args):
        pytest.fail("macOS arm64 Torch 2.8 should widen signed dot operands")

    monkeypatch.setattr(_cpu, "_INT8_MM", reject_native)
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", True)
    monkeypatch.setattr(_cpu, "_FAST_SINGLE_ROW_INT8", False)
    monkeypatch.setattr(projection, "_SPARSE_TILE_ELEMENTS", 2048)
    dots = []
    integer_mm = projection.integer_mm

    def check_tile(activation, weight):
        assert activation.dtype == torch.int8
        assert weight.dtype == torch.int32
        assert weight.numel() <= projection._SPARSE_TILE_ELEMENTS
        assert activation.shape[0] * weight.shape[0] <= projection._SPARSE_TILE_ELEMENTS
        dots.append((activation.shape[0], weight.shape[0], int(activation.min())))
        actual = integer_mm(activation, weight)
        expected = activation.to(torch.int64) @ weight.to(torch.int64).T
        torch.testing.assert_close(actual.to(torch.int64), expected, rtol=0, atol=0)
        return actual

    monkeypatch.setattr(projection, "integer_mm", check_tile)
    for name, actual in run_projections(layers, values[:1]).items():
        assert torch.equal(
            actual.view(torch.int32), expected_row[name].view(torch.int32)
        )
    assert dots == []
    for name, actual in run_projections(layers, values).items():
        assert torch.equal(
            actual.view(torch.int32), expected_batch[name].view(torch.int32)
        )
    assert [(rows, columns) for rows, columns, _ in dots] == [
        (32, 32),
        (7, 32),
        (32, 32),
        (7, 32),
        (32, 3),
        (7, 3),
    ] * 2
    assert any(minimum == -128 for _, _, minimum in dots)
