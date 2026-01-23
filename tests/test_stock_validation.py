"""Bounded validation compares the same token windows before and after a fold."""

from dataclasses import replace

import pytest
import torch

from slatequant import TokenSplit, load_stock_model, split_token_documents
from slatequant.stock_validation import StockLogitCheck, _capture_reference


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


def test_validation_replays_captured_tokens_even_after_input_removal(decoder, check):
    from slatequant.stock_validation import _compare_reference

    model = load_stock_model(decoder)
    reference = _capture_reference(model, check)
    check.documents.unlink()
    report = _compare_reference(model, reference)
    assert report.accepted and report.reference_bytes == reference.retained_bytes
    assert report.windows == 4 and report.scored_windows == 3
    assert report.scored_tokens == 5 and report.vocabulary == 61
    assert (
        report.differing_values == report.top1_changes == report.outside_tolerance == 0
    )
    assert report.max_absolute_error == 0.0


def test_logit_and_argmax_gates_reject_independently(decoder, check):
    from slatequant.stock_validation import _compare_reference

    model = load_stock_model(decoder)
    reference = _capture_reference(model, check)
    with torch.no_grad():
        model.lm_head.weight.zero_()
    strict = _compare_reference(model, reference)
    baseline = torch.cat([entry.logits for entry in reference.entries])
    assert not strict.accepted
    assert strict.max_absolute_error == baseline.abs().max().item()
    assert (
        strict.differing_values
        == strict.outside_tolerance
        == torch.count_nonzero(baseline)
    )
    assert strict.top1_changes == int((baseline.argmax(-1) != 0).sum()) > 0
    for tolerances in ({"atol": strict.max_absolute_error}, {"rtol": 1.0}):
        options = replace(check, **tolerances)
        relaxed = _compare_reference(model, replace(reference, options=options))
        assert not relaxed.accepted and relaxed.outside_tolerance == 0
        options = replace(options, require_top1=False)
        assert _compare_reference(model, replace(reference, options=options)).accepted


def test_invalid_or_changed_validation_outputs_are_rejected(decoder, check):
    from slatequant.stock_validation import _compare_reference

    model = load_stock_model(decoder)
    reference = _capture_reference(model, check)
    model.config.vocab_size += 1
    with pytest.raises(ValueError, match="vocabulary changed"):
        _compare_reference(model, reference)
    with pytest.raises(ValueError, match="vector per token"):
        _capture_reference(model, check)
    model.config.vocab_size -= 1
    model.lm_head.weight.detach()[0] = torch.nan
    with pytest.raises(ValueError, match="Non-finite"):
        _compare_reference(model, reference)


def test_held_out_logit_reference_keeps_the_original_verified_manifest(
    decoder, tmp_path
):
    from slatequant.stock_validation import _compare_reference

    rows = tmp_path / "raw.jsonl"
    rows.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    root = tmp_path / "tokens"
    report = split_token_documents(
        rows, root, split=TokenSplit(fit=9, ranking=0, seed=23313), vocabulary_size=61
    )
    opts = StockLogitCheck.from_split(
        root, context_size=4, expected_split_sha256=report.sha256
    )
    model = load_stock_model(decoder)
    reference = _capture_reference(model, opts)
    assert [entry.window.input_ids.tolist() for entry in reference.entries] == [
        [12, 2],
        [1, 23],
    ]
    with pytest.raises(ValueError, match="Manifest SHA"):
        _capture_reference(model, replace(opts, expected_split_sha256="a" * 64))
    with pytest.raises(ValueError, match="combined output"):
        _capture_reference(model, replace(opts, max_split_bytes=12))
    (root / "fit.jsonl").write_bytes(b"[0,2]\n[1,2]\n")
    with pytest.raises(ValueError, match="differ for fit"):
        _capture_reference(model, replace(opts, max_windows=1))
    replay = _compare_reference(model, reference)
    assert replay.accepted and replay.scored_tokens == 2
    assert replay.token_split_sha256 == report.sha256


def test_logit_reference_requires_one_input(check):
    with pytest.raises(ValueError, match="either token documents"):
        replace(check, token_split="parts")
    with pytest.raises(ValueError, match="either token documents"):
        replace(check, documents=None)
    with pytest.raises(ValueError, match="split digest"):
        replace(check, expected_split_sha256="a" * 64)
