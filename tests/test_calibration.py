import pytest
import torch
from torch.nn import functional as F

from slatequant import (
    PackedProjection,
    ProjectionShape,
    calibrate_projection,
    calibration,
    projection,
)
from slatequant._packing import activation_gram


def test_clipping_recovers_useful_small_weights_on_calibration_and_held_out_rows():
    weights = torch.tensor([[14.0, 1.0, 1.0, 1.0, 1.0]])
    samples = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]])
    held_out = torch.tensor([[0.0, 2.0, -2.0, 2.0, 2.0]])

    fitted = calibrate_projection(weights, samples, bits=4, group_size=5)

    assert fitted.weight_clip == 0.5
    assert fitted.baseline_mean_squared_error == 16.0
    assert fitted.mean_squared_error == 0.0
    assert fitted.projection.codes.numel() == 3
    torch.testing.assert_close(
        fitted.projection(held_out), F.linear(held_out, weights), atol=0, rtol=0
    )


def test_clipping_keeps_max_abs_when_the_calibration_signal_depends_on_the_peak():
    weights = torch.tensor([[14.0, 1.0, 1.0]])
    samples = torch.tensor([[[2.0, 0.0, 0.0], [-3.0, 0.0, 0.0]]])

    fitted = calibrate_projection(weights, samples, group_size=3, batch_rows=1)

    assert fitted.weight_clip == 1.0
    assert fitted.baseline_mean_squared_error == fitted.mean_squared_error == 0.0
    torch.testing.assert_close(
        fitted.projection(samples), F.linear(samples, weights), atol=0, rtol=0
    )


def test_reported_error_includes_quantized_activation_bias_and_residual_output():
    weights = torch.tensor([[3.0, 1.2, 700.0, 0.8], [-2.6, 2.1, -300.0, 0.6]])
    samples = torch.tensor([[2.0, -0.3, 4.0, 0.1], [1.0, 0.7, -2.3, 1.5]])
    bias = torch.tensor([1.5, -2.0])

    fitted = calibrate_projection(
        weights,
        samples,
        bias=bias,
        group_size=3,
        residual_columns=iter((2,)),
        batch_rows=1,
    )
    prediction = fitted.projection(samples).double()
    dense = F.linear(samples.double(), weights.double(), bias.double())

    assert fitted.projection.residual_columns.tolist() == [2]
    assert fitted.mean_squared_error == pytest.approx(
        (prediction - dense).square().mean().item()
    )
    assert fitted.mean_squared_error <= fitted.baseline_mean_squared_error


@pytest.mark.parametrize("clip", (0, -0.5, 1.1, float("nan"), True, "0.5"))
def test_pack_rejects_invalid_clipping(clip):
    with pytest.raises(ValueError, match="Weight clip"):
        PackedProjection.from_weight(torch.ones(1, 3), weight_clip=clip)


def test_calibration_validates_batch_size_shape_and_finite_outputs():
    weights = torch.tensor([[1e38, 1e38]])
    with pytest.raises(ValueError, match="batch size must be positive"):
        calibrate_projection(weights, torch.ones(1, 2), batch_rows=0)
    with pytest.raises(ValueError, match="nonempty row matching"):
        calibrate_projection(weights, torch.empty(0, 2))
    with pytest.raises(ValueError, match="No clipping candidate"):
        calibrate_projection(weights, torch.tensor([[1e38, 1e38]]))


@pytest.mark.parametrize(
    ("method", "sparsity", "bits", "activation_bits", "mode", "precision"),
    [
        ("clip", "dense", 4, 4, "symmetric", None),
        ("gptq", "dense", 4, 8, "affine", None),
        ("sparsegpt", "2:4", 8, 8, "min-offset", "bfloat16"),
    ],
)
def test_calibration_reuses_inputs_and_reference_with_exact_streaming_result(
    monkeypatch, method, sparsity, bits, activation_bits, mode, precision
):
    generator = torch.Generator().manual_seed(72584)
    weights = torch.randn(7, 39, generator=generator)
    samples = torch.randn(17, 78, generator=generator)[:, ::2]
    samples[:, 4:8] = 0.875 * samples[:, :4] + 0.125 * samples[:, 4:8]
    samples[:, 2] = 70000
    options = {
        "weight_method": method,
        "sparsity": sparsity,
        "bits": bits,
        "activation_bits": activation_bits,
        "activation_mode": mode,
        "activation_dtype": precision,
        "bias": torch.randn(7, generator=generator),
        "group_size": 8,
        "batch_rows": 7,
        "residual_columns": (2, 38),
    }
    if method != "clip":
        options["gptq_block_size"] = 8
    with monkeypatch.context() as uncached:
        uncached.setattr(calibration, "_SCORE_CACHE_BYTES", 0)
        streaming = calibrate_projection(weights, samples, **options)

    prepare = PackedProjection.prepare_activations
    linear = F.linear
    prepared = []
    references = []

    def track_prepare(self, batch):
        prepared.append(len(batch))
        return prepare(self, batch)

    def track_linear(inputs, coefficient, bias=None):
        if coefficient.shape == weights.shape:
            assert inputs.dtype == coefficient.dtype == torch.float64
            references.append(len(inputs))
        return linear(inputs, coefficient, bias)

    monkeypatch.setattr(PackedProjection, "prepare_activations", track_prepare)
    monkeypatch.setattr(F, "linear", track_linear)
    cached = calibrate_projection(weights, samples, **options)
    assert prepared == references == [7, 7, 3]
    for field in (
        "weight_clip",
        "mean_squared_error",
        "baseline_mean_squared_error",
        "weight_method",
        "clip_mean_squared_error",
        "gptq_mean_squared_error",
        "sparsegpt_mean_squared_error",
    ):
        assert getattr(cached, field) == getattr(streaming, field)
    torch.testing.assert_close(
        cached.projection.state_dict(),
        streaming.projection.state_dict(),
        rtol=0,
        atol=0,
    )


def test_calibration_score_cache_respects_bytes_and_batch_count(monkeypatch):
    weight = torch.ones(2, 5, dtype=torch.float64)
    layer = PackedProjection.from_weight(
        weight, group_size=4, activation_mode="min-offset", residual_columns=(2,)
    )
    rows = torch.arange(15.0).reshape(3, 5)
    max_bytes = 3 * (2 * (2 + 4 * 3) + 4 + 8 * 2)
    monkeypatch.setattr(calibration, "_SCORE_CACHE_BYTES", max_bytes)
    batches = calibration._prepared_scoring_batches(layer, rows, weight, None, 2)
    assert batches is not None
    assert (
        sum(inputs.payload_bytes + target.nbytes for inputs, target in batches)
        == max_bytes
    )

    def unexpected(*args):
        pytest.fail("Activation capture should not allocate past either cache bound")

    monkeypatch.setattr(PackedProjection, "prepare_activations", unexpected)
    monkeypatch.setattr(calibration, "_SCORE_CACHE_BYTES", max_bytes - 1)
    assert calibration._prepared_scoring_batches(layer, rows, weight, None, 2) is None
    monkeypatch.setattr(calibration, "_SCORE_CACHE_BYTES", max_bytes)
    monkeypatch.setattr(calibration, "_SCORE_CACHE_BATCHES", 1)
    assert calibration._prepared_scoring_batches(layer, rows, weight, None, 2) is None


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("activation_aware", [False, True])
def test_clipping_with_reused_masks_matches_fresh_sparse_selection(
    bits, activation_aware
):
    generator = torch.Generator().manual_seed(32989)
    weights = torch.randint(-7, 8, (11, 13), generator=generator).float()
    samples = torch.randn(25, 13, generator=generator)
    samples[:, 1:13:4] = 0.875 * samples[:, :12:4] + 0.125 * samples[:, 1:13:4]
    shape = ProjectionShape(13, 11, bits, 4, "2:4")
    options = {"residual_columns": (2, 12), "bias": torch.zeros(11)}
    gram = activation_gram(samples) if activation_aware else None
    initial = PackedProjection._pack_weight(weights, shape, gram=gram, **options)
    for clip in (0.875, 0.75, 0.625, 0.5):
        fresh = PackedProjection._pack_weight(
            weights, shape, gram=gram, weight_clip=clip, **options
        )
        reused = PackedProjection._pack_weight(
            weights, shape, sparse_masks=initial.masks, weight_clip=clip, **options
        )
        assert reused.masks.data_ptr() != initial.masks.data_ptr()
        torch.testing.assert_close(
            reused.state_dict(), fresh.state_dict(), rtol=0, atol=0
        )


@pytest.mark.parametrize("selection", ["magnitude", "activation"])
def test_sparsegpt_calibration_selects_clipping_masks_once_per_group(
    monkeypatch, selection
):
    generator = torch.Generator().manual_seed(2644)
    weights = torch.randn(7, 17, generator=generator)
    inputs = torch.randn(17, 17, generator=generator)
    prune = projection.prune_two_of_four
    calls = []

    def track(weights, blocks, *, gram):
        calls.append((weights.shape[1], gram is not None))
        return prune(weights, blocks, gram=gram)

    monkeypatch.setattr(projection, "prune_two_of_four", track)
    result = calibrate_projection(
        weights,
        inputs,
        group_size=8,
        sparsity="2:4",
        sparsity_selection=selection,
        weight_method="sparsegpt",
        gptq_block_size=8,
        residual_columns=(3, 16),
    )
    assert result.projection.masks.shape == (7, 3, 1)
    assert calls == [(width, selection == "activation") for width in (8, 8, 1)]
