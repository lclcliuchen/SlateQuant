import pytest
import torch

from slatequant import PackedProjection, _cpu, projection, run_projections


@pytest.mark.parametrize(
    ("bits", "activation_bits", "mode", "precision"),
    [
        (4, 4, "symmetric", None),
        (8, 8, "symmetric", None),
        (4, 8, "affine", None),
        (8, 4, "affine", None),
        (4, 4, "min-offset", "float16"),
        (8, 8, "min-offset", "bfloat16"),
    ],
)
@pytest.mark.parametrize("joined", [True, False])
def test_single_row_batch_matches_streaming_for_raw_and_prepared(
    monkeypatch, bits, activation_bits, mode, precision, joined
):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    rng = torch.Generator().manual_seed(39092)
    options = {
        "bits": bits,
        "activation_bits": activation_bits,
        "activation_mode": mode,
        "activation_dtype": precision,
        "group_size": 33,
        "residual_columns": (7, 68, 69, 70),
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 71, generator=rng),
            bias=torch.randn(outputs, generator=rng),
            **options,
        )
        for name, outputs in (("query", 35), ("key", 31), ("value", 8))
    }
    first = layers["query"]
    raw = torch.randn(142, generator=rng, dtype=torch.float64)[1::2]
    raw[[7, 68, 69, 70]] = torch.tensor([70000.0, 3.0, -70000.0, 0.0], dtype=raw.dtype)
    prepared = first.prepare_activations(raw)
    with monkeypatch.context() as streaming:
        streaming.setattr(projection, "_CPU_SINGLE_ROW_WEIGHT_ELEMENTS", 0)
        streaming.setattr(projection, "_CPU_ACTIVATION_TILE_ELEMENTS", 0)
        expected = {name: layer(raw) for name, layer in layers.items()}

    bmm = torch.bmm
    calls = []

    def track(left, right):
        assert left.dtype == right.dtype == torch.int32
        assert left.shape[0] == right.shape[0] == 3
        assert right.shape[1:] == (33, 1)
        assert not left[-1, :, 5:].any()
        calls.append(left.shape[1])
        return bmm(left, right)

    monkeypatch.setattr(torch, "bmm", track)
    elements = [layer.codes.numel() * (8 // bits) for layer in layers.values()]
    monkeypatch.setattr(
        projection,
        "_CPU_SINGLE_ROW_WEIGHT_ELEMENTS",
        sum(elements) if joined else max(elements),
    )
    for inputs in (raw, raw.reshape(1, 1, -1), prepared):
        result = run_projections(layers, inputs)
        for name, actual in result.items():
            assert torch.equal(
                actual.flatten().view(torch.int32), expected[name].view(torch.int32)
            )
    assert calls == ([74] if joined else [35, 31, 8]) * 3


def test_single_row_budget_keeps_large_weights_streaming(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    rng = torch.Generator().manual_seed(13761)
    values = torch.randn(97, generator=rng)
    layer = PackedProjection.from_weight(
        torch.randn(43, 97, generator=rng), group_size=32
    )
    weight_elements = 43 * 4 * 32
    monkeypatch.setattr(
        projection, "_CPU_SINGLE_ROW_WEIGHT_ELEMENTS", weight_elements - 1
    )
    expected = layer(values)

    def unexpected(*args):
        pytest.fail("A kernel must not expand weights beyond the scratch budget")

    monkeypatch.setattr(torch, "bmm", unexpected)
    quantize = projection._activation_parameters
    calls = []

    def track(groups, geometry, included):
        calls.append(groups.shape)
        return quantize(groups, geometry, included)

    monkeypatch.setattr(projection, "_activation_parameters", track)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert calls == [(1, 4, 32)]
    calls.clear()
    monkeypatch.setattr(projection, "_CPU_ACTIVATION_TILE_ELEMENTS", 127)
    assert torch.equal(layer(values).view(torch.int32), expected.view(torch.int32))
    assert calls == [(1, 32), (1, 32), (1, 32), (1, 1)]


def test_single_row_bmm_fallback_replays_all_projections(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    values = torch.linspace(-2, 2, 69)
    layers = {
        "query": PackedProjection.from_weight(torch.ones(32, 69), group_size=32),
        "key": PackedProjection.from_weight(-torch.ones(8, 69), group_size=32),
    }
    prepared = layers["query"].prepare_activations(values)
    expected = run_projections(layers, prepared)
    # Fit each bank independently so the second product can fail after the
    # first bank has already produced an output. Retry both from scratch.
    monkeypatch.setattr(projection, "_CPU_SINGLE_ROW_WEIGHT_ELEMENTS", 3 * 32 * 32)
    calls = []
    bmm = torch.bmm

    def second_fails(left, right):
        calls.append(left.shape)
        if len(calls) == 2:
            raise NotImplementedError("No CPU INT32 batched matrix multiplication")
        return bmm(left, right)

    monkeypatch.setattr(torch, "bmm", second_fails)
    actual = run_projections(layers, prepared)
    assert calls == [(3, 32, 32), (3, 8, 32)]
    for name in layers:
        assert torch.equal(
            actual[name].view(torch.int32), expected[name].view(torch.int32)
        )


def test_single_row_budget_counts_unused_weight_nibbles(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    layer = PackedProjection.from_weight(torch.ones(2, 7), bits=4, group_size=3)
    values = torch.arange(7.0)
    expected = layer(values)
    calls = []
    bmm = torch.bmm

    def track(left, right):
        calls.append(left.shape)
        return bmm(left, right)

    monkeypatch.setattr(torch, "bmm", track)
    expanded = layer.codes.numel() * 2
    monkeypatch.setattr(projection, "_CPU_SINGLE_ROW_WEIGHT_ELEMENTS", expanded - 1)
    torch.testing.assert_close(layer(values), expected, rtol=0, atol=0)
    assert calls == []
    monkeypatch.setattr(projection, "_CPU_SINGLE_ROW_WEIGHT_ELEMENTS", expanded)
    torch.testing.assert_close(layer(values), expected, rtol=0, atol=0)
    assert calls == [(3, 2, 3)]


def test_single_row_int8_opt_in_is_independent_of_the_existing_batch_gate(monkeypatch):
    monkeypatch.setattr(_cpu, "_INT8_MM", object())
    monkeypatch.setattr(_cpu, "_WIDEN_INT8_CPU_DOTS", False)
    cases = {
        (rows, width): torch.empty(rows, width, dtype=torch.int8)
        for rows, width in ((1, 32), (1, 31), (2, 32), (4, 32))
    }
    monkeypatch.setattr(_cpu, "_FAST_SINGLE_ROW_INT8", False)
    assert not _cpu.use_int8_mm(cases[1, 32], 32)
    monkeypatch.setattr(_cpu, "_FAST_SINGLE_ROW_INT8", True)
    assert _cpu.use_int8_mm(cases[1, 32], 32)
    assert _cpu.use_int8_mm(cases[4, 32], 32)
    assert not _cpu.use_int8_mm(cases[1, 32], 31)
    assert not _cpu.use_int8_mm(cases[1, 31], 32)
    assert not _cpu.use_int8_mm(cases[2, 32], 32)


def test_single_row_reuses_widened_joined_weights(monkeypatch):
    monkeypatch.setattr(_cpu, "_NATIVE_ROWS", {})
    rng = torch.Generator().manual_seed(6137)
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(count, 35, generator=rng),
            bits=4,
            group_size=16,
            activation_mode="affine",
            activation_bits=4,
        )
        for name, count in (("query", 17), ("key", 9))
    }
    values = torch.randn(1, 35, generator=rng)
    first = run_projections(layers, values)
    cached = layers["query"].__dict__.get(projection._SINGLE_ROW_CACHE)
    assert cached is not None
    assert cached[1].dtype is torch.int32
    assert torch.equal(cached[2], cached[1].sum(dim=-1, dtype=torch.int64))
    assert torch.equal(run_projections(layers, values)["query"], first["query"])
    assert layers["query"].__dict__[projection._SINGLE_ROW_CACHE] is cached
    layers["key"]._apply(lambda tensor: tensor.clone())
    second = run_projections(layers, values)
    assert layers["query"].__dict__[projection._SINGLE_ROW_CACHE] is not cached
    torch.testing.assert_close(second["query"], first["query"], atol=0, rtol=0)
