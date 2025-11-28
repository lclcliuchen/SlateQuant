"""Exercise the byte decoder recipe without optional training dependencies."""

import runpy
from pathlib import Path

import pytest

recipe = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "train_stock_pair.py")
)


def test_byte_splits_are_lossless_and_exclusive(tmp_path):
    path = tmp_path / "text"
    spans = {
        "train": "a\n" * 384,
        "validation": "维" * 256,
        "fit": "ß" * 256,
        "ranking": "🌲" * 256,
        "heldout": "\r\n" * 256,
    }
    raw = "".join(spans.values()).encode()
    path.write_bytes(raw)
    parts = recipe["_regions"](path)
    assert parts == {k: v.encode() for k, v in spans.items()}
    assert b"".join(parts.values()) == raw


@pytest.mark.parametrize(
    "data",
    [b"a" * 2047, ("界" * 2047).encode(), b"\xff" * 2048, b"a" * (2**20 + 1)],
    ids=["short", "short-utf8", "encoding", "oversize"],
)
def test_invalid_bytes_leave_no_token_corpus(tmp_path, data):
    path = tmp_path / "text"
    path.write_bytes(data)
    out = tmp_path / "trained"
    with pytest.raises(ValueError):
        recipe["run"](path, out, steps=1, seed=7, families=["llama"])
    assert not out.exists()


@pytest.mark.parametrize(
    "settings",
    [
        {"steps": 0},
        {"steps": 10001},
        {"steps": True},
        {"seed": -1},
        {"seed": 2**31},
        {"seed": 3.5},
        {"families": []},
        {"families": ["gpt2", "gpt2"]},
        {"families": ["../gpt2"]},
    ],
)
def test_invalid_run_is_rejected_before_opening_corpus(tmp_path, settings):
    defaults = dict(steps=1, seed=3, families=("gpt2",))
    with pytest.raises(ValueError):
        recipe["run"](tmp_path / "missing", tmp_path / "out", **(defaults | settings))


def test_existing_output_is_preserved(tmp_path):
    path = tmp_path / "text"
    path.write_bytes(b"a" * 2048)
    with pytest.raises(FileExistsError):
        recipe["run"](path, tmp_path, steps=24, seed=9, families=["llama"])
    assert list(tmp_path.iterdir()) == [path]
