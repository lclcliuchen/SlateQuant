"""Validate the local byte training example against the public stock loader."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest
import torch

from quik import load_stock_model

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
