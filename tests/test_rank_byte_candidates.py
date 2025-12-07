"""Verify ranking boundaries, deterministic ties and strict role separation."""

import json
import runpy
from hashlib import sha256

import pytest


@pytest.fixture
def prepared(byte_examples, byte_decoder, tmp_path):
    source = byte_decoder / "gpt2"
    folder = tmp_path / "policies"
    pack = runpy.run_path(str(byte_examples / "fit_byte_candidates.py"))["pack"]
    report = pack(
        byte_decoder,
        "gpt2",
        source,
        folder,
        names=("w8a8", "w4a4", "w4a8"),
        seed=19,
        progressive=True,
    )
    api = runpy.run_path(str(byte_examples / "rank_byte_candidates.py"))
    return api, (byte_decoder, source, folder), report["candidates"]


def test_exact_caps_rank_every_eligible_model_without_reading_holdout(prepared):
    api, args, entries = prepared
    training, _, folder = args
    (training / "heldout.jsonl").unlink()
    (training / "fit.jsonl").unlink()
    pin = sha256((folder / "candidates.json").read_bytes()).hexdigest()
    low = entries["w4a4"]
    selection = api["rank"](
        *args,
        max_registered_bytes=low["registered_bytes"],
        max_directory_bytes=low["directory_bytes"],
        candidates_sha256=pin,
    )
    assert selection["excluded"] == ["w8a8"]
    assert selection["candidates_sha256"] == pin
    scores = selection["scores"]
    assert set(scores) == {"w4a4", "w4a8"}
    for row in scores.values():
        assert row["scored_tokens"] == 255
        assert row["workload"] == "byte-ranking"
        assert row["logit_blocks"]["peak_logit_bytes"] <= 24576
    expected = min(
        scores, key=lambda k: (scores[k]["packed"]["negative_log_likelihood"], k)
    )
    assert selection["winner"] == expected
    assert selection["checkpoint_sha256"] == entries[expected]["checkpoint_sha256"]


def test_no_eligible_weights_fails_before_opening_ranking_document(prepared):
    api, args, entries = prepared
    (args[0] / "ranking.jsonl").unlink()
    for parameter, field in (
        ("max_directory_bytes", "directory_bytes"),
        ("max_registered_bytes", "registered_bytes"),
    ):
        minimum = min(item[field] for item in entries.values())
        with pytest.raises(ValueError, match="No candidate"):
            api["rank"](*args, **{parameter: minimum - 1})
        with pytest.raises(ValueError, match="positive"):
            api["rank"](*args, **{parameter: False})


def test_edited_corpus_metadata_or_document_is_rejected_before_scoring(prepared):
    api, args, _ = prepared
    document = args[0] / "ranking.jsonl"
    document.write_text(json.dumps([72] * 256))
    with pytest.raises(ValueError, match="payload changed"):
        api["rank"](*args)
    receipt = args[0] / "training.json"
    receipt.write_bytes(receipt.read_bytes() + b" ")
    with pytest.raises(ValueError, match="training receipt"):
        api["rank"](*args)


def test_tie_breaks_by_directory_then_memory_then_name(byte_examples):
    choose = runpy.run_path(str(byte_examples / "rank_byte_candidates.py"))["choose"]
    scores = {
        name: {"packed": {"mean_negative_log_likelihood": 1.0}} for name in "dcba"
    }
    entries = {
        name: {"directory_bytes": directory, "registered_bytes": memory}
        for name, directory, memory in (
            ("a", 20, 30),
            ("b", 19, 36),
            ("c", 19, 33),
            ("d", 19, 33),
        )
    }
    assert choose(scores, entries) == "c"
    scores["a"]["packed"]["mean_negative_log_likelihood"] = 0.99
    assert choose(scores, entries) == "a"
