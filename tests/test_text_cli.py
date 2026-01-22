import gzip
import json
from hashlib import sha256

import pytest

from slatequant import CausalDocument, iter_stock_token_documents
from slatequant.cli import main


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


def test_local_config_loads_the_declared_vocabulary_only(tmp_path, command, capsys):
    path = tmp_path / "config.json"
    path.write_text(
        '{"vocab_size":257,"model_type":"custom","auto_map":{"AutoModel":"unused"}}',
        encoding="utf-8",
    )
    (tmp_path / "raw").write_bytes(b"xy")
    assert (
        main(
            [
                *command[:3],
                "--config",
                str(path),
                "--utf8-bytes",
                "--format",
                "lines",
                "--bos-token-id",
                "256",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["vocabulary_size"] == 257
    assert (tmp_path / "tokens").read_bytes() == b"[256,120,121]\n"


@pytest.mark.parametrize(
    "data,reason",
    [
        (b"{}", "vocab_size"),
        (b"[]", "vocab_size"),
        (b'{"vocab_size":1024,"vocab_size":256}', "Invalid decoder config"),
        (b'{"vocab_size":true}', "integer"),
        (b'{"vocab_size":256.0}', "integer"),
        (b'{"vocab_size":255}', "256"),
        (b"{" + b" " * (1 << 20), "JSON byte limit"),
    ],
)
def test_config_does_not_fill_in_implicit_defaults(
    tmp_path, capsys, command, data, reason
):
    path = tmp_path / "config.json"
    path.write_bytes(data)
    with pytest.raises(SystemExit):
        main([*command[:3], "--config", str(path), "--utf8-bytes"])
    stdout, stderr = capsys.readouterr()
    assert not stdout and reason in stderr
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("digest", ["input", "tokenizer", "output"])
def test_require_known_bytes_before_destination_appears(
    tmp_path, capsys, command, digest
):
    (tmp_path / "raw").write_bytes(b'{"text":"ab"}\n')
    with pytest.raises(SystemExit) as stopped:
        main([*command, "--utf8-bytes", f"--expect-{digest}-sha256", "f" * 64])
    stdout, stderr = capsys.readouterr()
    assert stopped.value.code == 2 and not stdout
    assert f"{digest.title()} SHA-256 does not match" in stderr
    assert not (tmp_path / "tokens").exists()


def test_pins_allow_plain_replay_of_a_gzip_run(tmp_path, capsys, command):
    corpus = b'{"text":"abc","score_from":1}\n'
    source = tmp_path / "raw"
    source.write_bytes(gzip.compress(corpus))
    assert main([*command, "--utf8-bytes"]) == 0
    first = json.loads(capsys.readouterr().out)
    source.write_bytes(corpus)
    command[2] = str(tmp_path / "repeat")
    assert (
        main(
            [
                *command,
                "--utf8-bytes",
                "--expect-input-sha256",
                first["input_sha256"],
                "--expect-output-sha256",
                first["output"]["sha256"],
            ]
        )
        == 0
    )
    second = json.loads(capsys.readouterr().out)
    assert first["output"] == second["output"]
    assert (tmp_path / "repeat").read_bytes() == (tmp_path / "tokens").read_bytes()
