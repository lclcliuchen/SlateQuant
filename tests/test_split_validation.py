import json
import os
from hashlib import sha256

import pytest

from slatequant.split_validation import (
    _MANIFEST_LIMIT,
    _parse_manifest,
    open_token_split,
    verify_token_split,
)
from slatequant.token_split import TokenSplit, split_token_documents


@pytest.fixture
def saved(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"[1,2]\n[59,2]\n[12,2]\n[]\n")
    root = tmp_path / "result"
    report = split_token_documents(
        source, root, split=TokenSplit(seed=23313), vocabulary_size=64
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
        b'{"schema":"slatequant-token-split/1"}',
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
        ("schema", "slatequant-token-split/2"),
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
        source, tmp_path / "two", split=TokenSplit(fit=9, ranking=0, seed=23313)
    )
    assert _parse_manifest(report._encoded()) == report
    with pytest.raises(ValueError, match="canonical"):
        _parse_manifest(report._encoded().rstrip())


def _replace_index(root, manifest):
    (root / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii")
    )


def test_verify_recomputes_split_without_the_source(saved):
    root, expected = saved
    (root.parent / "source").unlink()
    assert (
        verify_token_split(
            root,
            expected_manifest_sha256=expected.sha256,
            expected_input_sha256=expected.input_sha256,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("opts", "pattern"),
    [
        ({"expected_input_sha256": "c" * 64}, "Input SHA"),
        ({"expected_manifest_sha256": "d" * 64}, "Manifest SHA"),
        ({"max_output_bytes": 10}, "combined"),
        ({"max_document_tokens": 1}, "1-token"),
        ({"max_record_bytes": 3}, "byte limit"),
    ],
)
def test_independent_validation_limits(saved, opts, pattern):
    root, _ = saved
    with pytest.raises(ValueError, match=pattern):
        verify_token_split(root, **opts)


def test_rehashed_wrong_role_is_rejected_even_without_a_pin(saved):
    root, report = saved
    data = report.manifest()
    ranking = root / "ranking.jsonl"
    wrong = ranking.read_bytes().replace(b"59", b"12")
    assert wrong != ranking.read_bytes()
    ranking.write_bytes(wrong)
    data["outputs"]["ranking"]["sha256"] = sha256(wrong).hexdigest()
    _replace_index(root, data)
    with pytest.raises(ValueError, match="Misplaced.*ranking"):
        verify_token_split(root)


def test_same_role_tamper_is_detected_by_the_output_digest(saved):
    root, _ = saved
    (root / "fit.jsonl").write_bytes(b"[0,2]\n")
    with pytest.raises(ValueError, match="bytes or counts"):
        verify_token_split(root)


@pytest.mark.parametrize(
    "case", ["missing", "extra", "short", "extra_line", "bad_index", "unverified_file"]
)
def test_exact_inventory_and_canonical_byte_contract(saved, case):
    root, report = saved
    file = root / "fit.jsonl"
    if case == "missing":
        file.unlink()
    elif case == "extra":
        (root / "other").touch()
    elif case == "short":
        file.write_bytes(file.read_bytes()[:-1])
    elif case == "extra_line":
        data = report.manifest()
        payload = b"\n" + file.read_bytes()
        file.write_bytes(payload)
        data["outputs"]["fit"].update(
            size_bytes=len(payload), sha256=sha256(payload).hexdigest()
        )
        _replace_index(root, data)
    elif case == "bad_index":
        (root / "manifest.json").write_bytes(b" " * (_MANIFEST_LIMIT + 1))
    else:
        file.unlink()
        file.mkdir()
    with pytest.raises(ValueError):
        verify_token_split(root)


@pytest.mark.skipif(os.name != "posix", reason="requires symlink support")
@pytest.mark.parametrize("member", ["manifest.json", "heldout.jsonl"])
def test_split_refuses_indirect_files_with_the_same_contents(saved, member):
    root, _ = saved
    path = root / member
    real = root.parent / "outside"
    path.rename(real)
    path.symlink_to(real)
    with pytest.raises((OSError, ValueError)):
        verify_token_split(root)


def test_read_once_streams_do_not_share_positions(saved):
    root, report = saved
    with open_token_split(root, vocabulary_size=64) as verified:
        assert verified.report == report
        rank = verified.documents("ranking")
        assert next(verified.documents("fit")).tokens == [1, 2]
        assert next(rank).tokens == [59, 2]
        assert next(rank).tokens == []
        with pytest.raises(ValueError, match="already"):
            verified.documents("ranking")
        with pytest.raises(ValueError, match="disabled"):
            verified.documents("train")
    with pytest.raises(ValueError, match="closed"):
        verified.documents("held_out")


@pytest.mark.skipif(os.name != "posix", reason="open directory rename requires POSIX")
def test_replacing_the_directory_cannot_redirect_open_streams(saved):
    root, _ = saved
    with open_token_split(root) as verified:
        root.rename(root.parent / "original")
        root.mkdir()
        (root / "fit.jsonl").write_bytes(b"[0,2]\n")
        assert next(verified.documents("fit")).tokens == [1, 2]


def test_changed_unconsumed_file_invalidates_a_successful_read(saved):
    root, _ = saved
    with pytest.raises(ValueError, match="changed.*held_out"):
        with open_token_split(root) as verified:
            assert next(verified.documents("fit")).tokens == [1, 2]
            (root / "heldout.jsonl").write_bytes(b"[1]\n")


def test_active_model_vocabulary_is_checked_before_returning_any_records(
    saved, tmp_path
):
    root, report = saved
    with pytest.raises(ValueError, match="vocabulary sizes differ"):
        verify_token_split(root, vocabulary_size=65)
    untyped = tmp_path / "no-vocab"
    split_token_documents(tmp_path / "source", untyped, split=report.split)
    with pytest.raises(ValueError, match="vocabulary of 59"):
        with open_token_split(untyped, vocabulary_size=59):
            pytest.fail("No model should see an unchecked record")
    assert verify_token_split(untyped, vocabulary_size=60).vocabulary_size is None


def test_missing_roles_are_named_in_deterministic_order(saved):
    root, _ = saved
    (root / "ranking.jsonl").unlink()
    (root / "fit.jsonl").unlink()
    with pytest.raises(ValueError, match=r"missing fit\.jsonl, ranking\.jsonl$"):
        verify_token_split(root)


@pytest.mark.skipif(os.name != "posix", reason="filename with control characters")
def test_unexpected_entry_is_escaped_in_inventory_errors(saved):
    root, _ = saved
    (root / "unexpected\nfile").touch()
    with pytest.raises(
        ValueError, match=r"unexpected entry 'unexpected\\nfile'"
    ) as error:
        verify_token_split(root)
    assert "\n" not in str(error.value)
