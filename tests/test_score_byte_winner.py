"""Freeze a ranking before final scores and reject a forged winner or stale input."""

import json
import runpy
from hashlib import sha256

import pytest


@pytest.fixture
def evaluate(byte_examples):
    return runpy.run_path(str(byte_examples / "score_byte_winner.py"))["evaluate"]


def test_evaluation_is_bound_to_the_exact_winning_checkpoint(evaluate, byte_ranking):
    pin = sha256(byte_ranking[-1].read_bytes()).hexdigest()
    report = evaluate(*byte_ranking, expected_sha256=pin)
    ranked = json.loads(byte_ranking[-1].read_bytes())
    assert report["winner"] == ranked["winner"]
    assert report["selection_sha256"] == pin
    result = report["evaluation"]
    assert result["workload"] == "byte-heldout"
    assert result["scored_tokens"] == 511
    assert result["reference_sha256"] == ranked["reference_sha256"]
    assert result["checkpoint_sha256"] == ranked["checkpoint_sha256"]
    assert result["logit_blocks"]["peak_logit_bytes"] <= 24576


def test_resealed_runner_up_cannot_open_final_document(evaluate, byte_ranking):
    (byte_ranking[0] / "heldout.jsonl").unlink()
    selection = byte_ranking[-1]
    record = json.loads(selection.read_bytes())
    (runner_up,) = set(record["scores"]) - {record["winner"]}
    record["winner"] = runner_up
    record["checkpoint_sha256"] = record["scores"][runner_up]["checkpoint_sha256"]
    selection.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="exact ranking replay"):
        evaluate(
            *byte_ranking, expected_sha256=sha256(selection.read_bytes()).hexdigest()
        )


def test_receipt_pin_checked_before_data_access(tmp_path, evaluate):
    selection = tmp_path / "summary"
    selection.write_text("{}")
    for bad in ("0" * 64, None):
        with pytest.raises(ValueError, match="SHA-256"):
            evaluate(tmp_path, tmp_path, tmp_path, selection, expected_sha256=bad)


def test_final_targets_checked_after_replay(evaluate, byte_ranking):
    pin = sha256(byte_ranking[-1].read_bytes()).hexdigest()
    (byte_ranking[0] / "heldout.jsonl").write_text(json.dumps([121] * 512))
    with pytest.raises(ValueError, match="payload changed for heldout"):
        evaluate(*byte_ranking, expected_sha256=pin)
