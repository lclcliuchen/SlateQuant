import json

import pytest

from quik.split_validation import _MANIFEST_LIMIT, _parse_manifest
from quik.token_split import TokenSplit, split_token_documents


@pytest.fixture
def saved(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"[1,2]\n[59,2]\n[12,2]\n[]\n")
    root = tmp_path / "result"
    report = split_token_documents(
        source, root, split=TokenSplit(seed=7), vocabulary_size=64
    )
    return root, report


def test_manifest_reopens_from_published_bytes(saved):
    root, expected = saved
    raw = (root / "manifest.json").read_bytes()
    assert _parse_manifest(raw) == expected
    assert _parse_manifest(raw, expected.sha256) == expected
    with pytest.raises(ValueError, match="Manifest SHA"):
        _parse_manifest(raw, "0" * 64)


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b"",
        b"{}",
        b"null",
        b'{"schema":"v1","schema":"v2"}',
        b'{"schema":"quik-token-split/1"}',
        b"[" * 2000 + b"]" * 2000,
        b" " * (_MANIFEST_LIMIT + 1),
    ],
)
def test_invalid_token_manifest_input(raw):
    with pytest.raises(ValueError, match="manifest"):
        _parse_manifest(raw)


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        ("files.fit", "../samples"),
        ("files.ranking", "fit.jsonl"),
        ("schema", "quik-token-split/2"),
        ("input_sha256", "A" * 64),
        ("input_lines", 2),
        ("input_bytes", 1),
        ("vocabulary_size", False),
        ("input_lines", 4.0),
        ("split.fit", True),
        ("split.extra", None),
        ("outputs.fit.unknown", "0"),
        ("outputs.ranking", None),
        ("outputs.fit.documents", True),
        ("outputs.fit.sha256", "bad"),
        ("outputs.fit.empty_documents", 1),
        ("outputs.fit.longest_document", 10),
        ("outputs.ranking.scored_tokens", 0),
        ("outputs.held_out.scored_tokens", 2),
        ("outputs.held_out.size_bytes", 1),
        ("outputs.fit.tokens", -1),
    ],
)
def test_malformed_or_inconsistent_manifest_fields(saved, keys, value):
    _, report = saved
    data = report.manifest()
    target = data
    *parents, key = keys.split(".")
    for name in parents:
        target = target[name]
    target[key] = value
    raw = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("ascii")
    with pytest.raises(ValueError, match="manifest"):
        _parse_manifest(raw)


def test_two_way_manifest_keeps_null_ranking(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"[1,2]\n[12,2]\n")
    report = split_token_documents(
        source, tmp_path / "two", split=TokenSplit(fit=9, ranking=0, seed=7)
    )
    assert _parse_manifest(report._encoded()) == report
    with pytest.raises(ValueError, match="canonical"):
        _parse_manifest(report._encoded().rstrip())
