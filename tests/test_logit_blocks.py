"""Independent checks for exact scoring without a full token × vocabulary tensor."""

import math

import pytest
import torch
from torch.nn import functional as F

from quik._logit_blocks import _block_layout, _VocabularyReduction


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
