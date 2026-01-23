import gzip
import json
from hashlib import sha256

import pytest

from slatequant import token_split
from slatequant.token_split import TokenSplit, split_token_documents

_RAW = (
    b'\r\n[1,2]\n{"tokens":[12,2],"score_mask":[false,true]}\r\n'
    b'[59,2]\n[0, 2]\n{"score_mask":[true,false],"tokens":[1,2]}'
)
_PLAN = TokenSplit(seed=23313)


def _publish(tmp_path, *, raw=_RAW, **kwargs):
    path = tmp_path / "tokens"
    path.write_bytes(raw)
    target = tmp_path / "split"
    return target, split_token_documents(path, target, split=_PLAN, **kwargs)


def test_split_reports_real_files_and_decompressed_source_bytes(tmp_path):
    folder, report = _publish(tmp_path, vocabulary_size=60, max_input_bytes=len(_RAW))
    index = (folder / "manifest.json").read_bytes()
    assert sha256(index).hexdigest() == report.sha256
    assert report.manifest() == json.loads(index)
    assert report.input_bytes == len(_RAW)
    assert report.input_lines == 6
    assert report.input_sha256 == sha256(_RAW).hexdigest()
    assert report.vocabulary_size == 60
    assert set(p.name for p in folder.iterdir()) == {
        "manifest.json",
        "fit.jsonl",
        "heldout.jsonl",
        "ranking.jsonl",
    }
    for role, name in report.manifest()["files"].items():
        output = getattr(report.outputs, role)
        payload = (folder / name).read_bytes()
        assert sha256(payload).hexdigest() == output.sha256
        assert len(payload) == output.size_bytes
        assert len(payload.splitlines()) == output.documents
    assert report.outputs.fit.documents == 3
    assert report.outputs.fit.tokens == 6
    assert report.outputs.fit.scored_tokens == 2
    assert report.outputs.held_out.scored_tokens == 1


def test_gzip_and_plain_files_share_a_reproducible_manifest(tmp_path):
    first, report = _publish(tmp_path)
    archive = tmp_path / "compressed"
    archive.write_bytes(gzip.compress(_RAW[:30]) + gzip.compress(_RAW[30:]))
    second = tmp_path / "unpacked"
    again = split_token_documents(
        archive,
        second,
        split=_PLAN,
        expected_input_sha256=report.input_sha256,
        expected_manifest_sha256=report.sha256,
    )
    assert again == report
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {
        p.name: p.read_bytes() for p in second.iterdir()
    }


def test_two_way_export_omits_the_ranking_file(tmp_path):
    path = tmp_path / "tokens"
    path.write_bytes(_RAW)
    target = tmp_path / "result"
    report = split_token_documents(
        path, target, split=TokenSplit(fit=9, ranking=0, seed=23313)
    )
    assert report.outputs.ranking is None
    assert not (target / "ranking.jsonl").exists()
    assert report.manifest()["files"] == {
        "fit": "fit.jsonl",
        "held_out": "heldout.jsonl",
    }
    assert report.outputs.fit.documents == 4


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"expected_input_sha256": "b" * 64}, "Input SHA"),
        ({"expected_manifest_sha256": "b" * 64}, "Manifest SHA"),
        ({"expected_input_sha256": "A" * 64}, "lowercase"),
        ({"expected_manifest_sha256": False}, "lowercase"),
        ({"max_input_bytes": len(_RAW) - 1}, "uncompressed"),
        ({"max_line_bytes": 36}, "line 3"),
        ({"max_document_tokens": 1}, "1-token"),
        ({"vocabulary_size": 59}, "vocabulary"),
        ({"max_record_bytes": 15}, "record"),
        ({"max_output_bytes": 50}, "total byte"),
    ],
)
def test_limits_and_pins_leave_no_partial_split(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _publish(tmp_path, **kwargs)
    assert {p.name for p in tmp_path.iterdir()} == {"tokens"}


def test_malformed_trailer_never_leaves_usable_partial_output(tmp_path):
    for raw in (
        _RAW + b'\n{"tokens":[false]}',
        gzip.compress(_RAW)[:-4],
        _RAW + b"\n[3.5]\n",
    ):
        with pytest.raises(ValueError):
            _publish(tmp_path, raw=raw)
        assert {p.name for p in tmp_path.iterdir()} == {"tokens"}


def test_existing_directory_is_never_overwritten(tmp_path):
    target, _ = _publish(tmp_path)
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    with pytest.raises(FileExistsError):
        _publish(tmp_path, raw=b"invalid")
    assert before == {p.name: p.read_bytes() for p in target.iterdir()}


def test_concurrent_publisher_retains_newly_created_empty_directory(
    tmp_path, monkeypatch
):
    publish = token_split._publish_new_directory

    def race(stage, target):
        assert (stage / "manifest.json").exists()
        target.mkdir()
        publish(stage, target)

    monkeypatch.setattr(token_split, "_publish_new_directory", race)
    with pytest.raises(FileExistsError):
        _publish(tmp_path)
    assert not list((tmp_path / "split").iterdir())
    assert {p.name for p in tmp_path.iterdir()} == {"tokens", "split"}


def test_invalid_plan_before_input_access(tmp_path):
    with pytest.raises(TypeError, match="TokenSplit"):
        split_token_documents(tmp_path / "absent", tmp_path / "split", split=None)
