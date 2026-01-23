"""Check corpus role integrity and UTF-8 boundaries of the byte benchmark."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

import pytest

validator = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "verify_byte_corpus.py")
)


@pytest.fixture
def receipt(tmp_path):
    regions = {
        "train": "line\n" * 160,
        "validation": "🌷" * 256,
        "fit": "一" * 256,
        "ranking": "ü" * 256,
        "heldout": "z" * 512,
    }
    for role, text in regions.items():
        data = (
            {"text": text} if role in ("train", "validation") else list(text.encode())
        )
        (tmp_path / f"{role}.jsonl").write_text(json.dumps(data) + "\n")
    record = {
        "schema": "slatequant-byte-decoders/1",
        "regions": {
            key: {
                "tokens": len(value.encode()),
                "sha256": sha256(value.encode()).hexdigest(),
            }
            for key, value in regions.items()
        },
        "decoders": {"gpt2": {"model_sha256": "a" * 64}},
        "context": 64,
        "tokenizer_sha256": "f" * 64,
        "corpus_sha256": sha256("".join(regions.values()).encode()).hexdigest(),
    }
    (tmp_path / "training.json").write_text(json.dumps(record))
    return record


def test_complete_audit_recovers_multibyte_offsets(tmp_path, receipt):
    result = validator["audit"](tmp_path)
    assert result["bytes"] == 3616
    assert result["regions"]["validation"] == {
        "start": 800,
        "stop": 1824,
        "characters": 256,
    }
    assert result["regions"]["heldout"] == {
        "start": 3104,
        "stop": 3616,
        "characters": 512,
    }
    assert result["corpus_sha256"] == receipt["corpus_sha256"]
    correct = result["training_sha256"]
    assert validator["audit"](tmp_path, expected_sha256=correct) == result
    with pytest.raises(ValueError, match="training.json"):
        validator["audit"](tmp_path, expected_sha256="0" * 64)


def test_selection_inputs_remain_independent_of_final_evaluation(tmp_path, receipt):
    (tmp_path / "heldout.jsonl").unlink()
    assert validator["region_bytes"](tmp_path, receipt, "fit") == ("一" * 256).encode()
    assert (
        validator["region_bytes"](tmp_path, receipt, "ranking") == ("ü" * 256).encode()
    )
    with pytest.raises(FileNotFoundError):
        validator["audit"](tmp_path)


@pytest.mark.parametrize("data", ["[true]", "[-1]", "[256]", "[2.5]", "null", "[0]"])
def test_rejects_nonbyte_or_changed_ranking(tmp_path, receipt, data):
    (tmp_path / "ranking.jsonl").write_text(data)
    with pytest.raises(ValueError, match="ranking"):
        validator["audit"](tmp_path)


def test_complete_hash_checks_spans_in_order(tmp_path, receipt):
    receipt["corpus_sha256"] = "a" * 64
    (tmp_path / "training.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Reconstructed"):
        validator["audit"](tmp_path)


@pytest.mark.parametrize("data", ['{"a":{},"a":[]}', "NaN", "1e900", " " * 65])
def test_reader_rejects_ambiguous_numbers_keys_and_oversize_records(tmp_path, data):
    path = tmp_path / "report.json"
    path.write_text(data)
    with pytest.raises(ValueError):
        validator["read_json"](path, 64)
