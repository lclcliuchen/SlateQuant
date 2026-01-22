"""Validate the local byte training example against the public stock loader."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest
import torch

from slatequant import load_stock_model

prepare = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "train_byte_model.py")
)["prepare"]


def test_disjoint_byte_ranges_and_deterministic_export(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    corpus = tmp_path / "reference.txt"
    text = bytes(range(256)) + b"suffix"
    corpus.write_bytes(text)
    first, second = tmp_path / "a", tmp_path / "b"
    with torch.random.fork_rng(devices=[]):
        summary = prepare(corpus, first, steps=2, seed=89)
        assert prepare(corpus, second, steps=2, seed=89) == summary
    fit = bytes(json.loads((first / "fit.jsonl").read_text()))
    holdout = bytes(json.loads((first / "heldout.jsonl").read_text()))
    prompt = bytes(json.loads((first / "prompt.json").read_text()))
    assert (text[: summary["train_bytes"]] + fit + holdout) == text
    assert prompt == text[:16]
    assert summary["training_targets"] == 512
    assert summary["corpus_sha256"] == hashlib.sha256(text).hexdigest()
    assert json.loads((first / "training.json").read_text()) == summary
    a = load_stock_model(first / "dense")
    b = load_stock_model(second / "dense")
    with torch.no_grad():
        x = torch.tensor([list(holdout[:5])])
        assert torch.equal(a(x).logits, b(x).logits)
    with pytest.raises(FileExistsError):
        prepare(corpus, first, steps=1, seed=10)
    assert json.loads((first / "training.json").read_text()) == summary


@pytest.mark.parametrize("length", [0, 255, (1 << 20) + 1])
def test_bad_corpus_does_not_create_output(tmp_path, length):
    corpus = tmp_path / "text"
    corpus.write_bytes(b"x" * length)
    with pytest.raises(ValueError, match="corpus"):
        prepare(corpus, tmp_path / "unused", steps=1, seed=8)
    assert not (tmp_path / "unused").exists()


def test_ranking_split_preserves_training_and_held_out_bytes(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    raw = bytes(range(256)) + b"x" * 5
    source = tmp_path / "corpus"
    source.write_bytes(raw)
    regular, split = tmp_path / "regular", tmp_path / "split"
    with torch.random.fork_rng(devices=[]):
        original = prepare(source, regular, steps=1, seed=884)
        selection = prepare(source, split, steps=1, seed=884, split_ranking=True)
    for key in (
        "train_bytes",
        "training_targets",
        "first_batch_loss",
        "last_batch_loss",
        "heldout_bytes",
    ):
        assert original[key] == selection[key]
    assert (selection["fit_bytes"], selection["ranking_bytes"]) == (32, 33)
    assert not (regular / "ranking.jsonl").exists()
    for name in ("prompt.json", "heldout.jsonl", "dense/model.safetensors"):
        assert (regular / name).read_bytes() == (split / name).read_bytes()
    suffix = b"".join(
        bytes(json.loads((split / f"{role}.jsonl").read_text()))
        for role in ("fit", "ranking", "heldout")
    )
    assert raw[selection["train_bytes"] :] == suffix
    assert json.loads((split / "training.json").read_text()) == selection


def test_walkthrough_corpus_has_the_frozen_bytes_and_disjoint_suffixes(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    source = Path(__file__).resolve().parents[1] / "examples" / "byte-corpus.txt"
    raw = source.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "abee22778652d77ec05ffd12a6dfae9c7b5d1933e2b70fc9061326651cd13218"
    )
    assert raw.endswith(b"\n") and b"\r" not in raw
    path = tmp_path / "ranking"
    with torch.random.fork_rng(devices=[]):
        summary = prepare(source, path, steps=1, seed=1294, split_ranking=True)
    assert summary["train_bytes"] == len(raw) - 1024
    assert summary["fit_bytes"] == summary["ranking_bytes"] == 256
    assert summary["heldout_bytes"] == 512
    for name, start, stop in [
        ("fit", -1024, -768),
        ("ranking", -768, -512),
        ("heldout", -512, None),
    ]:
        tokens = json.loads((path / f"{name}.jsonl").read_text(encoding="utf-8"))
        assert bytes(tokens) == raw[start:stop]
