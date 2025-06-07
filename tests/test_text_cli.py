import gzip
import json
from hashlib import sha256

import pytest

from quik import CausalDocument, iter_stock_token_documents
from quik.cli import main


@pytest.fixture
def command(tmp_path):
    return [
        "prepare-text",
        str(tmp_path / "raw"),
        str(tmp_path / "tokens"),
        "--vocabulary-size",
        "258",
    ]


def test_select_schema_and_explicit_markers(tmp_path, capsys, command):
    corpus = '{"sentence":"abc","from":2}\n{"sentence":"中"}\n'.encode()
    (tmp_path / "raw").write_bytes(gzip.compress(corpus))
    assert (
        main(
            [
                *command,
                "--utf8-bytes",
                "--text-field",
                "sentence",
                "--score-from-field",
                "from",
                "--bos-token-id",
                "256",
                "--eos-token-id",
                "257",
            ]
        )
        == 0
    )
    stdout, stderr = capsys.readouterr()
    assert not stderr
    report = json.loads(stdout)
    assert report["input_sha256"] == sha256(corpus).hexdigest()
    assert report["options"]["text_field"] == "sentence"
    output = tmp_path / "tokens"
    assert report["output"]["sha256"] == sha256(output.read_bytes()).hexdigest()
    assert report["output"]["scored_tokens"] == 6
    assert list(iter_stock_token_documents(output)) == [
        CausalDocument([256, 97, 98, 99, 257], [False, False, False, True, True]),
        CausalDocument([256, *"中".encode(), 257]),
    ]


def test_lines_use_an_explicit_local_vocabulary_without_auto_padding(
    tmp_path, capsys, command
):
    t = pytest.importorskip("tokenizers")
    file = tmp_path / "tokenizer.json"
    tokenizer = t.Tokenizer(t.models.BPE({"a": 0, "b": 1, "ab": 2}, [("a", "b")]))
    tokenizer.enable_padding(length=8)
    tokenizer.save(str(file))
    (tmp_path / "raw").write_bytes(b"abba\nab\n")
    assert main([*command, "--tokenizer", str(file), "--format", "lines"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tokenizer_kind"] == "tokenizer-json"
    assert report["tokenizer_sha256"] == sha256(file.read_bytes()).hexdigest()
    assert report["output"]["scored_tokens"] == 2
    assert (tmp_path / "tokens").read_bytes() == b"[2,1,0]\n[2]\n"


@pytest.mark.parametrize(
    "arguments,message",
    [
        ([], "required"),
        (["--tokenizer", "vocab", "--utf8-bytes"], "not allowed"),
        (["--utf8-bytes", "--max-input-bytes", "2"], "uncompressed"),
        (["--utf8-bytes", "--max-document-tokens", "2"], "token limit"),
        (["--utf8-bytes", "--max-line-bytes", "2"], "line 1"),
        (["--utf8-bytes", "--max-record-bytes", "2"], "record 1"),
        (["--utf8-bytes", "--max-output-bytes", "2"], "total byte"),
        (["--utf8-bytes", "--max-tokenizer-bytes", "0"], "positive"),
        (["--utf8-bytes", "--eos-token-id", "258"], "Special token"),
    ],
)
def test_invalid_invocations_leave_no_target(
    tmp_path, capsys, command, arguments, message
):
    source = tmp_path / "raw"
    source.write_text('{"text":"abc"}', encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        main([*command, *arguments])
    stdout, stderr = capsys.readouterr()
    assert stopped.value.code == 2 and not stdout and message in stderr
    assert list(tmp_path.iterdir()) == [source]
