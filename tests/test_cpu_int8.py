import pytest
import torch

from quik import PackedProjection, _cpu, run_projections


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
    monkeypatch.setattr(_cpu, "_INT8_MM", object())
    activations = torch.empty((rows, width), dtype=dtype, device=device)
    assert _cpu.use_int8_mm(activations, outputs) is expected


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
