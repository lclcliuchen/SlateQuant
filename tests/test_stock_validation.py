"""Bounded validation compares the same token windows before and after a fold."""

from dataclasses import replace

import pytest
import torch

from quik import load_stock_model
from quik.stock_validation import StockLogitCheck, _capture_reference


@pytest.fixture
def check(tmp_path):
    docs = tmp_path / "validation.jsonl"
    docs.write_bytes(
        b'{"tokens":[5,4],"score_mask":[false,false]}\n'
        b'{"tokens":[1,2,3,4,5,6],"score_mask":[true,true,false,true,true,true]}\n'
        b"[3,8]\n"
    )
    return StockLogitCheck(docs, context_size=4, stride=2)


def test_capture_keeps_only_scored_predictors_and_their_original_inputs(decoder, check):
    model = load_stock_model(decoder)
    result = _capture_reference(model, check)
    assert result.windows == 4 and len(result.entries) == 3
    assert result.retained_bytes == 10 * 9 + 5 * 4 * 61
    assert [entry.window.start for entry in result.entries] == [0, 2, 0]
    for entry, tokens, positions in zip(
        result.entries, [[1, 2, 3, 4], [3, 4, 5, 6], [3, 8]], [[0, 2], [1, 2], [0]]
    ):
        assert entry.window.input_ids.tolist() == tokens
        assert not entry.logits.requires_grad
        assert entry.logits.untyped_storage().nbytes() == len(positions) * 61 * 4
        ids = torch.tensor([tokens])
        with torch.no_grad():
            logits = model(
                ids, attention_mask=torch.ones_like(ids), use_cache=False
            ).logits
        assert torch.equal(entry.logits, logits[0, positions])


def test_reference_byte_caps_charge_retained_values_and_forward_scores_separately(
    decoder, check
):
    model = load_stock_model(decoder)
    cap = 10 * 9 + 5 * 4 * 61
    result = _capture_reference(model, replace(check, max_reference_bytes=cap))
    assert result.retained_bytes == cap
    with pytest.raises(ValueError, match="reference tensors"):
        _capture_reference(model, replace(check, max_reference_bytes=cap - 1))
    with pytest.raises(ValueError, match="forward logits"):
        _capture_reference(model, replace(check, max_reference_bytes=4 * 4 * 61 - 1))


def test_window_limit_counts_masked_context_and_does_not_read_a_later_line(
    decoder, check
):
    model = load_stock_model(decoder)
    check.documents.write_bytes(check.documents.read_bytes() + b"bad\n")
    with pytest.raises(ValueError, match="scored next-token"):
        _capture_reference(model, replace(check, max_windows=1))
    assert _capture_reference(model, replace(check, max_windows=4)).windows == 4
    with pytest.raises(ValueError, match="line 4"):
        _capture_reference(model, check)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_reference_bytes": 0},
        {"context_size": 1},
        {"stride": 4},
        {"max_windows": False},
        {"max_line_bytes": -1},
        {"max_document_tokens": False},
        {"atol": float("nan")},
        {"rtol": -1},
        {"require_top1": 1},
    ],
)
def test_logit_validation_options_fail_before_opening_corpus(check, kwargs):
    with pytest.raises((ValueError, TypeError)):
        replace(check, **kwargs)
