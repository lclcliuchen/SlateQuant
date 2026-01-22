"""Independent checks for exact scoring without a full token × vocabulary tensor."""

import math

import pytest
import torch
from torch.nn import functional as F

from slatequant._logit_blocks import _block_layout, _HeadScorer, _VocabularyReduction


@pytest.mark.parametrize("block", [1, 2, 5, 35, 36, 37])
def test_online_logsumexp_matches_full_loss_and_first_argmax(block):
    rng = torch.Generator().manual_seed(1737)
    logits = torch.randn(37, 11, generator=rng).T * 71
    logits[0] = 1e32
    logits[1, 1] = logits[1, 35] = logits[1, 36] = 3000.0
    logits[2, 0] = -torch.finfo(torch.float32).max
    logits[2, -1] = torch.finfo(torch.float32).max
    baseline = logits.clone()
    labels = torch.tensor([9, 36, 0, 2, 5, 7, 10, 18, 35, 0, 3])
    reduction = _VocabularyReduction(labels, 37)
    for start in range(0, 37, block):
        reduction.add(start, logits[:, start : start + block])
    losses, predictions = reduction.finish()
    expected = F.cross_entropy(baseline.double(), labels, reduction="none")
    assert torch.equal(logits, baseline)
    assert losses.dtype == torch.float64
    assert torch.isfinite(losses).all()
    torch.testing.assert_close(losses, expected, atol=1e-12, rtol=1e-13)
    assert torch.equal(predictions, baseline.argmax(dim=1))
    assert predictions[:2].tolist() == [0, 1]
    assert losses[0].item() == pytest.approx(math.log(37))
    assert losses[1].item() == pytest.approx(math.log(3))


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_blocks_are_rejected_even_outside_labels(value):
    reduction = _VocabularyReduction(torch.tensor([0, 1]), 4)
    reduction.add(0, torch.zeros(2, 2))
    with pytest.raises(ValueError, match="finite"):
        reduction.add(2, torch.tensor([[0.0, value], [0, 0]]))
    reduction.add(2, torch.zeros(2, 2))
    assert reduction.finish()[1].tolist() == [0, 0]


def test_check_coverage_shape_and_precision_before_reduction():
    reduction = _VocabularyReduction(torch.tensor([2]), 3)
    reduction.add(0, torch.ones(1, 1))
    for start, block in [
        (0, torch.zeros(1, 1)),
        (2, torch.zeros(1, 1)),
        (1, torch.zeros(1, 3)),
        (1, torch.zeros(2, 1)),
        (1, torch.zeros(1, 0)),
        (1, torch.ones(1)),
        (1, torch.ones(1, 1, dtype=torch.float16)),
    ]:
        with pytest.raises(ValueError, match="consecutive"):
            reduction.add(start, block)
    with pytest.raises(ValueError, match="incomplete"):
        reduction.finish()
    reduction.add(1, torch.tensor([[3.0, 5.0]]))
    assert reduction.finish()[1].item() == 2


@pytest.mark.parametrize("labels", [[], [-1], [4], [[0]], [False], [1.0]])
def test_reject_invalid_target_batches(labels):
    with pytest.raises(ValueError, match="target IDs"):
        _VocabularyReduction(torch.tensor(labels), 4)


@pytest.mark.parametrize("size", [1, 31, 1023, 1024, 1025, 50257, 131072])
@pytest.mark.parametrize("targets", [1, 9, 32, 4096])
def test_layout_prices_both_matrix_precisions_and_ignores_fractional_elements(
    size, targets
):
    for limit in [12, 13, 1025, 12287, 12288, 24575, 24576, 1 << 20, 1 << 36]:
        block = _block_layout(targets, size, limit)
        assert 1 <= block.rows <= min(32, targets)
        assert 1 <= block.columns <= size
        assert block.matrix_bytes == block.rows * block.columns * 12 <= limit
        assert block.columns == size or (block.columns + 1) * block.rows * 12 > limit
        if block.rows > 1:
            assert block.columns >= min(size, 1024)
        assert block == _block_layout(targets, size, limit - limit % 12)


@pytest.mark.parametrize(
    "rows,size,limit",
    [(0, 32, 100), (1, 0, 16), (1, 3, 11), (4, 7, True), (1, 4, 12.0)],
)
def test_layout_rejects_unsatisfiable_or_non_integral_budgets(rows, size, limit):
    with pytest.raises(ValueError):
        _block_layout(rows, size, limit)


@pytest.mark.parametrize("limit", [12, 119, 13 * 12, 5 * 13 * 12, 1 << 20])
@pytest.mark.parametrize("bias", [False, True])
def test_score_obeys_both_axes_and_visits_only_selected_rows(monkeypatch, limit, bias):
    torch.manual_seed(721)
    head = torch.nn.Linear(7, 13, bias=bias)
    hidden = torch.randn(7, 128).T
    positions = torch.arange(3, 119, 3)
    labels = positions.remainder(head.out_features)
    expected = head(hidden).index_select(0, positions).double()
    used = []
    product = F.linear

    def checked(rows, weights, bias):
        result = product(rows, weights, bias)
        used.append(result.numel() * 12)
        assert used[-1] <= limit and result.dtype == torch.float32
        return result

    monkeypatch.setattr(F, "linear", checked)
    # Completely masked rows must not reach the projection or finite check.
    hidden[0].fill_(torch.nan)
    scorer = _HeadScorer(limit)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        losses, predictions, width = scorer.score(head, hidden, positions, labels)
    assert width == head.out_features
    assert sum(used) == 12 * len(labels) * width
    assert torch.equal(predictions, expected.argmax(-1))
    assert not losses.requires_grad
    torch.testing.assert_close(
        losses,
        F.cross_entropy(expected, labels, reduction="none"),
        rtol=2e-6,
        atol=2e-6,
    )
    assert scorer.report() == {
        "max_logit_bytes": limit,
        "peak_logit_bytes": max(used),
        "head_blocks": len(used),
        "projected_rows": len(labels),
    }


def test_validate_head_and_position_geometry():
    head = torch.nn.Linear(3, 5)
    hidden = torch.ones(6, 3)
    positions = torch.tensor([0, 2])
    labels = torch.tensor([3, 1])
    scorer = _HeadScorer(120)
    for layer, states, selected in [
        (torch.nn.Identity(), hidden, positions),
        (head, hidden.double(), positions),
        (head, hidden[:, :2], positions),
        (head, hidden, positions[:1]),
        (head, hidden, positions.float()),
        (head, hidden, torch.tensor([-1, 0])),
        (head, hidden, torch.tensor([0, 6])),
    ]:
        with pytest.raises(ValueError):
            scorer.score(layer, states, selected, labels)
    assert scorer.calls == 0


def test_late_out_of_vocabulary_label_stops_before_any_matrix_product():
    scorer = _HeadScorer(12)
    head = torch.nn.Linear(5, 9)
    positions = torch.arange(8)
    labels = positions.clone()
    labels[-1] = 9
    with pytest.raises(ValueError, match="target IDs"):
        scorer.score(head, torch.ones(8, 5), positions, labels)
    assert scorer.calls == scorer.projected_rows == 0


@pytest.mark.parametrize("parameter", ["weight", "bias"])
def test_replaced_parameters_cannot_silently_truncate_the_vocabulary(parameter):
    scorer = _HeadScorer(12)
    head = torch.nn.Linear(5, 9)
    target = getattr(head, parameter)
    setattr(head, parameter, torch.nn.Parameter(target[:-1]))
    with pytest.raises(ValueError, match="dimensions"):
        scorer.score(head, torch.ones(1, 5), torch.tensor([0]), torch.tensor([1]))
    assert scorer.calls == 0


@pytest.mark.parametrize("width", [1, 5, 13, 19])
def test_normalized_log_probs_are_independent_of_replay_partition(width):
    rng = torch.Generator().manual_seed(18)
    data = torch.randn(5, 19, generator=rng) * 18
    data[0].fill_(1e32)
    data[1, 0] = data[1, -1] = torch.finfo(torch.float32).max
    labels = torch.tensor([5, 18, 9, 3, 0])
    reference = data.clone()
    state = _VocabularyReduction(labels, 19)
    for start in range(0, 19, 7):
        state.add(start, data[:, start : start + 7])
    normalizer = state.normalizer()
    result = torch.cat(
        [
            normalizer.log_probabilities(data[:, first : first + width])
            for first in range(0, 19, width)
        ],
        dim=1,
    )
    torch.testing.assert_close(
        result, F.log_softmax(reference.double(), dim=1), rtol=1e-13, atol=1e-12
    )
    torch.testing.assert_close(result.exp().sum(1), torch.ones(5, dtype=torch.float64))
    torch.testing.assert_close(-result[torch.arange(5), labels], state.finish()[0])
    assert torch.equal(data, reference)


def test_replay_requires_a_complete_first_pass_and_matching_logit_rows():
    state = _VocabularyReduction(torch.tensor([0, 1]), 3)
    state.add(0, torch.ones(2, 2))
    with pytest.raises(ValueError, match="incomplete"):
        state.normalizer()
    state.add(2, torch.ones(2, 1))
    for invalid in (
        torch.ones(1, 3),
        torch.empty(2, 0),
        torch.ones(2, 1).double(),
        torch.ones(2),
        torch.full((2, 3), torch.inf),
    ):
        with pytest.raises(ValueError):
            state.normalizer().log_probabilities(invalid)


@pytest.mark.parametrize("capacity", [24, 47, 253, 49152, 500000])
def test_layout_accounts_for_three_simultaneous_double_matrices(capacity):
    paired = _block_layout(9, 8193, capacity, bytes_per_logit=24)
    assert paired.matrix_bytes == 24 * paired.rows * paired.columns <= capacity
    ordinary = _block_layout(9, 8193, capacity // 2)
    assert (paired.rows, paired.columns) == (ordinary.rows, ordinary.columns)
    assert paired.matrix_bytes == 2 * ordinary.matrix_bytes


def test_concurrent_storage_must_fit_at_least_one_cell():
    with pytest.raises(ValueError, match="at least 24"):
        _block_layout(1, 1, 23, bytes_per_logit=24)
    for value in (True, -1, 24.0):
        with pytest.raises(ValueError):
            _block_layout(1, 3, 48, bytes_per_logit=value)
