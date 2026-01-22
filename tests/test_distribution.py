"""Check blockwise distribution changes against complete FP64 calculations."""

from dataclasses import fields

import pytest
import torch

from slatequant._distribution import (
    _DistanceReduction,
    _Distances,
    _DistanceSummary,
    _PairedHeads,
)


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


@pytest.mark.parametrize("limit", [24, 59, 9 * 24, 17 * 24, 9 * 17 * 24, 1024 * 1024])
def test_paired_decoder_matrices_are_bounded_with_mixed_input_widths(
    monkeypatch, limit
):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(994)
        heads = [
            (torch.nn.Linear(9, 17), torch.randn(9, 32).T),
            (torch.nn.Linear(7, 17, bias=False), torch.randn(7, 32).T),
        ]
    positions = torch.arange(1, 32, 3)
    labels = positions.remainder(17)
    expected = [
        head(states).index_select(0, positions).double().log_softmax(1)
        for head, states in heads
    ]
    counters = []
    original = torch.nn.functional.linear

    def measure(rows, weights, bias):
        result = original(rows, weights, bias)
        counters.append(result.numel() * 24)
        assert counters[-1] <= limit
        return result

    monkeypatch.setattr(torch.nn.functional, "linear", measure)
    for _, states in heads:
        states[0].fill_(torch.nan)
    scorer = _PairedHeads(limit)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        left, right, metrics = scorer.score(*heads, positions, labels)
    for (loss, ids, size), reference in zip((left, right), expected):
        assert size == 17
        assert not loss.requires_grad
        assert torch.equal(ids, reference.argmax(dim=1))
        torch.testing.assert_close(
            loss, -reference[torch.arange(len(labels)), labels], atol=2e-6, rtol=2e-6
        )
    for name, reference in _reference(*expected).items():
        vector = getattr(metrics, name)
        torch.testing.assert_close(vector, reference, atol=2e-6, rtol=2e-6)
        assert not vector.requires_grad
    assert scorer.report() == {
        "max_logit_bytes": limit,
        "peak_logit_bytes": max(counters),
        "head_blocks": len(counters),
        "projected_rows": (2 if limit >= 17 * 24 else 4) * len(labels),
    }
    assert sum(counters) == scorer.report()["projected_rows"] * 17 * 24


def test_invalid_second_head_does_not_multiply_the_first():
    with pytest.raises(ValueError, match="at least 24"):
        _PairedHeads(23)
    scorer = _PairedHeads(24)
    dense = (torch.nn.Linear(2, 5), torch.zeros(1, 2))
    packed = (torch.nn.Linear(3, 6), torch.zeros(1, 3))
    with pytest.raises(ValueError, match="same vocabulary"):
        scorer.score(dense, packed, torch.tensor([0]), torch.tensor([1]))
    assert scorer.calls == 0


def test_full_row_threshold_avoids_second_product_but_keeps_distances():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(89)
        left = (torch.nn.Linear(16, 37), torch.randn(7, 16))
        right = (torch.nn.Linear(16, 37), torch.randn(7, 16))
    labels = torch.arange(7)
    split = _PairedHeads(37 * 24 - 1)
    whole = _PairedHeads(37 * 24)
    args = (left, right, labels, labels)
    old = split.score(*args)
    new = whole.score(*args)
    assert split.projected_rows == 28 and whole.projected_rows == 14
    assert split.calls == 56 and whole.calls == 14
    for (old_loss, old_ids, _), (new_loss, new_ids, _) in zip(old[:2], new[:2]):
        torch.testing.assert_close(old_loss, new_loss, atol=1e-6, rtol=1e-6)
        assert torch.equal(old_ids, new_ids)
    for field in fields(new[2]):
        torch.testing.assert_close(
            getattr(old[2], field.name),
            getattr(new[2], field.name),
            atol=1e-6,
            rtol=1e-6,
        )


def test_complete_rows_check_every_logit_and_keep_large_ties():
    head = torch.nn.Linear(4, 7)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(-1e32)
        head.bias[[1, 3, 6]] = 1e32
    states = (head, torch.ones(4, 4))
    scorer = _PairedHeads(1 << 20)
    positions = torch.arange(4)
    labels = torch.tensor([6, 3, 1, 0])
    left, right, change = scorer.score(states, states, positions, labels)
    for scores, ids, _ in (left, right):
        assert ids.tolist() == [1] * 4
        assert scores[:3].tolist() == pytest.approx([1.0986122886681098] * 3)
        assert scores[3] > 1e32
    for item in fields(change):
        assert torch.count_nonzero(getattr(change, item.name)) == 0
    with torch.no_grad():
        head.bias[5] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        scorer.score(states, states, positions, labels)


def test_summary_weights_targets_and_reports_earliest_maximum_in_document_coordinates():
    summary = _DistanceSummary()
    with pytest.raises(ValueError, match="No paired"):
        summary.report()
    for positions, doc, start, values in [
        ([0], 1, 0, [0.5]),
        ([3, 5, 6], 2, 16, [0.75, 1.0, 1.0]),
        ([2, 4], 3, 32, [0.5, 1.0]),
    ]:
        changes = _Distances(
            *(torch.tensor(values, dtype=torch.float64) / (i + 1) for i in range(5))
        )
        summary.update(changes, torch.tensor(positions), document=doc, start=start)
    report = summary.report()
    assert report["scored_tokens"] == 6
    for i, item in enumerate(fields(_Distances)):
        result = report[item.name]
        assert result["mean"] == pytest.approx(4.75 / (6 * (i + 1)))
        assert result["maximum"] == pytest.approx(1 / (i + 1))
        assert result["first_maximum"] == {
            "document": 2,
            "window_start": 16,
            "target": 22,
        }


def test_zero_drift_still_has_a_first_scored_location():
    summary = _DistanceSummary()
    equal = _Distances(*(torch.zeros(2, dtype=torch.float64) for _ in range(5)))
    summary.update(equal, torch.tensor([1, 2]), document=3, start=10)
    result = summary.report()["total_variation"]
    assert result["mean"] == result["maximum"] == 0
    assert result["first_maximum"] == {"document": 3, "window_start": 10, "target": 12}


def test_repeated_comparisons_cannot_consume_shared_dense_states():
    from slatequant._distribution import _DistributionScorer

    torch.manual_seed(905)
    head = torch.nn.Linear(8, 37)
    states = torch.randn(5, 8)
    original = states.clone()
    positions, labels = torch.tensor([1, 3]), torch.tensor([15, 30])
    for change in (1.0, 0.0, -1.0):
        for budget in (24 * 8, 24 * 37 * 2):
            trial = _DistributionScorer(budget)
            dense, _ = trial.compare(
                (head, states),
                (head, states + change),
                positions,
                labels,
                document=2,
                start=3,
            )
            assert torch.equal(states, original)
            assert torch.equal(dense[1], head(original[positions]).argmax(-1))
            variation = trial.summary.report()["total_variation"]["mean"]
            assert (variation == 0.0) == (change == 0.0)
