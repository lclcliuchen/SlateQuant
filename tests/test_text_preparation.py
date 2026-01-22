import gzip
import json
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO

import pytest

from slatequant import (
    CausalDocument,
    LocalTokenizer,
    TextFormat,
    TextPreparation,
    TokenFile,
    iter_causal_windows,
    iter_stock_token_documents,
    prepare_text_documents,
)
from slatequant.text_preparation import _TokenWriter


def test_canonical_records_round_trip_through_the_stock_scorer(tmp_path):
    docs = (
        CausalDocument(()),
        CausalDocument((2,)),
        CausalDocument((4, 2, 1, 12, 27, 8)),
        CausalDocument((3, 1, 2, 5), (False, False, True, True)),
    )
    path = tmp_path / "tokens"
    with path.open("wb") as output:
        writer = _TokenWriter(output)
        for doc in docs:
            writer.write(doc)
        summary = writer.summary()
    expected = (
        b"[]\n[2]\n[4,2,1,12,27,8]\n"
        b'{"tokens":[3,1,2,5],"score_mask":[false,false,true,true]}\n'
    )
    assert path.read_bytes() == expected
    assert summary == TokenFile(
        4, 1, 11, 7, 6, len(expected), sha256(expected).hexdigest()
    )
    readback = list(iter_stock_token_documents(path, vocabulary_size=28))
    assert [tuple(d.tokens) for d in readback] == [d.tokens for d in docs]
    for size, stride in [(2, 1), (3, 2), (4, 1), (32, 8)]:
        targets = [
            token
            for doc in readback
            for window in iter_causal_windows(doc, context_size=size, stride=stride)
            for token in window.input_ids[window.score_mask].tolist()
        ]
        assert targets == [2, 1, 12, 27, 8, 2, 5]
        assert len(targets) == summary.scored_tokens


@pytest.mark.parametrize(
    "record,total,message", [(4, 20, "record 2"), (5, 8, "total byte")]
)
def test_excess_bytes_are_never_written_or_counted(record, total, message):
    buffer = BytesIO()
    writer = _TokenWriter(buffer, record, total)
    writer.write(CausalDocument((1,)))
    before = writer.summary()
    with pytest.raises(ValueError, match=message):
        writer.write(CausalDocument((12,)))
    assert buffer.getvalue() == b"[1]\n"
    assert before == writer.summary()


def test_exact_limit_includes_record_separator():
    stream = BytesIO()
    writer = _TokenWriter(stream, 4, 8)
    for digit in (0, 9):
        writer.write(CausalDocument((digit,)))
    assert stream.getvalue() == b"[0]\n[9]\n"
    assert writer.summary().size_bytes == 8


def test_partial_writes_do_not_enter_the_manifest():
    class Partial:
        def write(self, line):
            return len(line) - 1

    writer = _TokenWriter(Partial())
    initial = writer.summary()
    with pytest.raises(OSError, match="Incomplete"):
        writer.write(CausalDocument((123,)))
    assert writer.summary() == initial


@pytest.fixture
def codec():
    return LocalTokenizer(None, vocabulary_size=258)


def test_preparation_keeps_blank_lines_and_prompt_targets_distinct(tmp_path, codec):
    data = '{"text":"A中!","score_from":1}\n \n{"text":""}\r\n{"text":"ok"}'.encode()
    options = TextFormat(bos_token_id=256, eos_token_id=257)
    summaries = []
    for name, raw in (("none", data), ("gzip", gzip.compress(data))):
        path, target = tmp_path / name, tmp_path / f"{name}.jsonl"
        path.write_bytes(raw)
        report = prepare_text_documents(
            path, target, codec, options=options, max_input_bytes=len(data)
        )
        assert isinstance(report, TextPreparation)
        assert report.input_lines == 4 and report.input_bytes == len(data)
        assert report.compression == name
        assert report.input_sha256 == sha256(data).hexdigest()
        assert report.tokenizer_kind == "utf8-bytes" and report.tokenizer_sha256 is None
        assert report.vocabulary_size == 258 and report.options == options
        raw_summary = json.dumps(asdict(report), ensure_ascii=False)
        assert "A中!" not in raw_summary and str(tmp_path) not in raw_summary
        assert report.output.sha256 == sha256(target.read_bytes()).hexdigest()
        assert report.output.documents == 3
        assert report.output.tokens == 13
        assert report.output.scored_tokens == 9
        assert report.output.longest_document == 7
        docs = list(iter_stock_token_documents(target, vocabulary_size=258))
        assert docs[0].tokens == [256, *"A中!".encode(), 257]
        assert docs[0].score_mask == [False, False, True, True, True, True, True]
        assert docs[1] == CausalDocument([256, 257])
        assert docs[2] == CausalDocument([256, 111, 107, 257])
        summaries.append(report.output)
    assert summaries[0] == summaries[1]


@pytest.mark.parametrize("data", [b"", b"\n", b'{"text":""}\n'])
def test_empty_corpus_has_no_artifact(tmp_path, codec, data):
    path = tmp_path / "source"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="no tokens"):
        prepare_text_documents(path, tmp_path / "tokens", codec)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "limits, message",
    [
        ({"max_input_bytes": 4}, "uncompressed"),
        ({"max_record_bytes": 6}, "record 2"),
        ({"max_output_bytes": 12}, "total byte"),
        ({"max_record_bytes": 0}, "positive"),
        ({"max_output_bytes": False}, "integer"),
    ],
)
def test_stream_limits_leave_no_partial_output(tmp_path, codec, limits, message):
    path = tmp_path / "source"
    path.write_bytes(b"A\nAB\n")
    with pytest.raises(ValueError, match=message):
        prepare_text_documents(
            path, tmp_path / "tokens", codec, options=TextFormat("lines"), **limits
        )
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("existing", ["source", "regular", "broken-link"])
def test_preparation_refuses_aliases_and_existing_names(tmp_path, codec, existing):
    source = tmp_path / "source"
    source.write_bytes(b'{"text":"keep"}\n')
    target = tmp_path / existing
    if existing == "regular":
        target.write_bytes(b"previous")
    elif existing == "broken-link":
        target.symlink_to("absent")
    with pytest.raises(FileExistsError):
        prepare_text_documents(source, target, codec)
    assert source.read_bytes() == b'{"text":"keep"}\n'
    if existing == "regular":
        assert target.read_bytes() == b"previous"
    if existing == "broken-link":
        assert target.is_symlink() and not target.exists()


def test_publication_loses_cleanly_to_a_concurrent_writer(tmp_path, codec, monkeypatch):
    source, target = tmp_path / "input", tmp_path / "tokens"
    source.write_bytes(b'{"text":"ready"}\n')
    convert = codec.document

    def racing_document(*args, **kwargs):
        target.write_bytes(b"winning file\n")
        return convert(*args, **kwargs)

    monkeypatch.setattr(codec, "document", racing_document)
    with pytest.raises(FileExistsError):
        prepare_text_documents(source, target, codec)
    assert target.read_bytes() == b"winning file\n"
    assert set(tmp_path.iterdir()) == {source, target}


def test_a_late_source_edit_discards_otherwise_valid_tokens(
    tmp_path, codec, monkeypatch
):
    source, target = tmp_path / "input", tmp_path / "tokens"
    source.write_bytes(b'{"text":"first"}\n')
    convert = codec.document

    def appending_document(text, **kwargs):
        if text == "first":
            with source.open("ab") as stream:
                stream.write(b'{"text":"second"}\n')
        return convert(text, **kwargs)

    monkeypatch.setattr(codec, "document", appending_document)
    with pytest.raises(ValueError, match="changed"):
        prepare_text_documents(source, target, codec)
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("which", ["input", "tokenizer", "output"])
@pytest.mark.parametrize("invalid", [True, "A" * 64, "0" * 63, "é" * 64])
def test_digest_syntax_checked_before_opening_corpus(tmp_path, codec, which, invalid):
    digest = {f"expected_{which}_sha256": invalid}
    with pytest.raises(ValueError, match=f"{which.title()} SHA-256 must"):
        prepare_text_documents(
            tmp_path / "missing", tmp_path / "tokens", codec, **digest
        )
    assert not list(tmp_path.iterdir())


def test_tokenizer_pin_requires_a_loaded_codec(tmp_path):
    with pytest.raises(TypeError, match="LocalTokenizer"):
        prepare_text_documents(
            tmp_path / "missing",
            tmp_path / "output",
            None,
            expected_tokenizer_sha256="0" * 64,
        )


def test_tokenizer_pin_is_incompatible_with_raw_bytes(tmp_path, codec):
    with pytest.raises(ValueError, match="Tokenizer SHA-256 does not match"):
        prepare_text_documents(
            tmp_path / "missing",
            tmp_path / "output",
            codec,
            expected_tokenizer_sha256="0" * 64,
        )


def test_repeatable_tokenization_checks_three_distinct_pins(tmp_path):
    t = pytest.importorskip("tokenizers")
    local_json = tmp_path / "tokenizer.json"
    t.Tokenizer(t.models.BPE({"h": 0, "i": 1, "hi": 2}, [("h", "i")])).save(
        str(local_json)
    )
    codec = LocalTokenizer(local_json, vocabulary_size=4)
    path = tmp_path / "input"
    content = b'{"text":"hihi","score_from":2}\r\n'
    path.write_bytes(gzip.compress(content))
    target = tmp_path / "tokens"
    expected = b'{"tokens":[2,2],"score_mask":[false,true]}\n'
    pins = {
        "expected_input_sha256": sha256(content).hexdigest(),
        "expected_tokenizer_sha256": sha256(local_json.read_bytes()).hexdigest(),
        "expected_output_sha256": sha256(expected).hexdigest(),
    }
    for field in pins:
        label = field.split("_")[1].title()
        with pytest.raises(ValueError, match=f"{label} SHA-256 does not match"):
            prepare_text_documents(path, target, codec, **{**pins, field: "0" * 64})
        assert set(tmp_path.iterdir()) == {local_json, path}
    report = prepare_text_documents(path, target, codec, **pins)
    assert target.read_bytes() == expected
    assert report.tokenizer_sha256 == pins["expected_tokenizer_sha256"]
    assert report.output.scored_tokens == 1


def test_shared_output_allowance_is_checked_before_writing_any_record():
    streams = [BytesIO(), BytesIO()]
    left, right = [_TokenWriter(stream, max_output_bytes=10) for stream in streams]
    remaining = 10
    remaining -= left.write(CausalDocument([10, 1]), remaining_bytes=remaining)
    assert remaining == 3
    with pytest.raises(ValueError, match="total byte"):
        right.write(CausalDocument([2]), remaining_bytes=remaining)
    assert streams[1].getvalue() == b""
    assert right.summary().documents == 0
    remaining -= right.write(CausalDocument([]), remaining_bytes=remaining)
    assert remaining == 0
    assert sum(writer.summary().size_bytes for writer in (left, right)) == 10
