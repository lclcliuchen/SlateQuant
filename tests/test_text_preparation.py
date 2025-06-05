from hashlib import sha256
from io import BytesIO

import pytest

from quik import CausalDocument, iter_causal_windows, iter_stock_token_documents
from quik.text_preparation import TokenFile, _TokenWriter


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
