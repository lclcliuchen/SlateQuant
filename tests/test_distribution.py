"""Check blockwise distribution changes against complete FP64 calculations."""

from dataclasses import fields

import pytest
import torch

from quik._distribution import _DistanceReduction


def _reference(dense, packed):
    p, q = dense.exp(), packed.exp()
    return {
        "dense_to_packed_kl": (p * (dense - packed)).sum(1),
        "packed_to_dense_kl": (q * (packed - dense)).sum(1),
        "total_variation": 0.5 * (p - q).abs().sum(1),
        "squared_hellinger": 0.5 * (p.sqrt() - q.sqrt()).square().sum(1),
        "max_probability_delta": (p - q).abs().amax(1),
    }


@pytest.mark.parametrize("width", [1, 2, 7, 28, 29])
def test_distances_include_all_columns_and_resolve_extremes(width):
    rng = torch.Generator().manual_seed(489)
    a = torch.randn((7, 29), generator=rng)
    b = torch.randn((7, 29), generator=rng)
    a[0] = b[0]
    a[1] = 1e32
    b[1] = -1e32
    a[2, 0] = b[2, -1] = torch.finfo(torch.float32).max
    a[3] = torch.arange(29)
    b[3] = a[3] + 512
    dense = a.double().log_softmax(1)
    packed = b.double().log_softmax(1)
    reference = _reference(dense, packed)
    reduction = _DistanceReduction(7, 29)
    for pos in range(0, 29, width):
        reduction.consume(
            pos,
            dense[:, pos : pos + width].clone(),
            packed[:, pos : pos + width].clone(),
        )
    result = reduction.finish()
    for field in fields(result):
        values = getattr(result, field.name)
        assert values.dtype == torch.float64 and bool((values >= 0).all())
        assert torch.isfinite(values).all()
        assert values[[0, 1, 3]].tolist() == [0.0] * 3
        torch.testing.assert_close(
            values, reference[field.name], rtol=1e-13, atol=1e-13
        )
    assert result.total_variation[2] == 1.0
    assert result.dense_to_packed_kl[2] > 1e38


def test_unequal_confidence_changes_top_one_distribution_without_changing_winner():
    a = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float64)
    b = torch.tensor([[0.6, 0.1, 0.3]], dtype=torch.float64)
    assert a.argmax() == b.argmax()
    state = _DistanceReduction(1, 3)
    state.consume(0, a.log(), b.log())
    result = state.finish()
    assert result.total_variation.item() == pytest.approx(0.2)
    assert result.dense_to_packed_kl.item() > 0


def test_gap_overlap_and_invalid_blocks_cannot_produce_partial_scores():
    state = _DistanceReduction(2, 3)
    data = torch.ones(2, 2, dtype=torch.float64)
    for start, x, y in [
        (1, data, data.clone()),
        (0, data, data),
        (0, data, data.float()),
        (0, data, data[:1]),
        (0, data[:, :0], data[:, :0].clone()),
    ]:
        with pytest.raises(ValueError, match="consecutive"):
            state.consume(start, x, y)
    state.consume(0, data.clone(), data.clone())
    with pytest.raises(ValueError, match="Incomplete"):
        state.finish()
    with pytest.raises(ValueError, match="consecutive"):
        state.consume(2, data.clone(), data.clone())
    bad = torch.full((2, 1), torch.nan, dtype=torch.float64)
    state.consume(2, bad, bad.clone())
    with pytest.raises(ValueError, match="Non-finite"):
        state.finish()
