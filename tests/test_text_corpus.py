"""Read mixed-language calibration examples with exact document boundaries."""

from contextlib import closing

import pytest

from quik import LocalTokenizer, TextFormat, iter_text_documents


@pytest.fixture
def codec():
    return LocalTokenizer(None, vocabulary_size=258)


def test_json_fields_use_offsets_in_characters_and_ignore_extra_metadata(
    tmp_path, codec
):
    path = tmp_path / "records"
    path.write_text(
        '\n{"body":"世界OK","prefix":2,"lang":"mixed"}\n{"body":"Hi\\n"}\n{"body":""}',
        encoding="utf-8",
    )
    options = TextFormat(
        text_field="body", score_from_field="prefix", bos_token_id=256, eos_token_id=257
    )
    first, second, third = iter_text_documents(path, codec, options=options)
    assert first.tokens == (256, *"世界OK".encode(), 257)
    assert first.score_mask == (False,) * 7 + (True,) * 3
    assert second.tokens == (256, 72, 105, 10, 257) and second.score_mask is None
    assert third.tokens == (256, 257)


def test_line_input_keeps_spacing_and_last_unterminated_byte(tmp_path, codec):
    path = tmp_path / "lines"
    path.write_bytes(b"a \t\r\n\n b\nlast\r")
    docs = iter_text_documents(path, codec, options=TextFormat("lines"))
    assert [bytes(doc.tokens) for doc in docs] == [b"a \t", b"", b" b", b"last\r"]


@pytest.mark.parametrize(
    "raw,reason",
    [
        (b"\xff", "utf-8"),
        (b"{}", "field"),
        (b"[]", "object"),
        (b'{"text":null}', "Unicode"),
        (b'{"text":"hi","score_from":true}', "boundary"),
        (b'{"text":"a","text":"b"}', "JSON contains duplicate"),
        (b'{"text":"z","k":NaN}', "constant"),
        (b'{"text":"\\ud800"}', "Unicode"),
    ],
)
def test_errors_report_physical_line_after_a_valid_record(tmp_path, codec, raw, reason):
    path = tmp_path / "bad"
    path.write_bytes(b'  \n{"text":"ok"}\n' + raw + b"\n")
    with closing(iter_text_documents(path, codec)) as docs:
        assert next(docs).tokens == (111, 107)
        with pytest.raises(ValueError, match="line 3: .*" + reason):
            next(docs)


def test_line_and_token_limits_are_independent(tmp_path, codec):
    path = tmp_path / "bounded"
    path.write_bytes(b"123\n1234\n")
    for fields, reason in [
        ({"max_line_bytes": 4}, "line 2 exceeds"),
        ({"max_document_tokens": 3}, "line 2: .*token limit"),
    ]:
        with closing(
            iter_text_documents(path, codec, options=TextFormat("lines", **fields))
        ) as docs:
            assert bytes(next(docs).tokens) == b"123"
            with pytest.raises(ValueError, match=reason):
                next(docs)


@pytest.mark.parametrize(
    "bad",
    [
        {"format": "unknown"},
        {"format": "lines", "text_field": "body"},
        {"text_field": "score_from"},
        {"score_from_field": ""},
        {"max_line_bytes": False},
        {"max_document_tokens": -1},
    ],
)
def test_invalid_schema_is_rejected(bad):
    with pytest.raises(ValueError):
        TextFormat(**bad)
