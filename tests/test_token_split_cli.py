import gzip
import json
from hashlib import sha256

import pytest

from slatequant import verify_token_split
from slatequant.cli import main


@pytest.fixture
def command(tmp_path):
    (tmp_path / "data").write_bytes(gzip.compress(b"[1,2]\n[12,2]\n[59,2]"))
    return [
        "split-tokens",
        str(tmp_path / "data"),
        str(tmp_path / "result"),
        "--seed",
        "23313",
    ]


def test_null_vocabulary_cannot_disable_token_checks(tmp_path, capsys, command):
    config = tmp_path / "config.json"
    config.write_bytes(b'{"vocab_size":null}')
    with pytest.raises(SystemExit):
        main([*command, "--config", str(config)])
    assert "vocabulary size" in capsys.readouterr().err
    assert not (tmp_path / "result").exists()


def test_split_cli_produces_verifiable_manifest_and_files(tmp_path, capsys, command):
    config = tmp_path / "config.json"
    config.write_text('{"vocab_size":60}', encoding="utf-8")
    assert main([*command, "--config", str(config)]) == 0
    data = json.loads(capsys.readouterr().out)
    folder = tmp_path / "result"
    result = verify_token_split(
        folder, expected_manifest_sha256=data.pop("manifest_sha256")
    )
    assert result.manifest() == data
    assert result.vocabulary_size == 60
    assert result.input_sha256 == sha256(b"[1,2]\n[12,2]\n[59,2]").hexdigest()
    assert data["split"] == dict(fit=8, ranking=1, held_out=1, seed=23313)
    assert data["outputs"]["ranking"]["scored_tokens"] == 1
    assert str(tmp_path) not in json.dumps(data)


def test_cli_omit_ranking_and_reproduce_by_digest(tmp_path, command, capsys):
    args = [*command, "--vocabulary-size", "60", "--shares", "9", "0", "1"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["outputs"]["ranking"] is None
    args[2] = str(tmp_path / "second")
    assert (
        main(
            [
                *args,
                "--expect-input-sha256",
                report["input_sha256"],
                "--expect-manifest-sha256",
                report["manifest_sha256"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["--shares", "1", "-2", "1"], "shares"),
        (["--expect-input-sha256", "a" * 64], "Input SHA"),
        (["--expect-manifest-sha256", "b" * 64], "Manifest SHA"),
        (["--max-output-bytes", "10"], "total byte"),
        (["--max-line-bytes", "4"], "byte limit"),
        (["--max-document-tokens", "1"], "token limit"),
        (["--max-record-bytes", "5"], "record"),
        (["--max-input-bytes", "15"], "uncompressed"),
        (["--seed", "-1"], "seed"),
    ],
)
def test_cli_invalid_inputs_leave_no_directory(tmp_path, command, capsys, args, reason):
    with pytest.raises(SystemExit) as error:
        main([*command, "--vocabulary-size", "60", *args])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert not output.out and reason in output.err
    assert not (tmp_path / "result").exists()


def test_verify_command_reproduces_report_and_checks_pinned_input(
    tmp_path, command, capsys
):
    assert main([*command, "--vocabulary-size", "60"]) == 0
    summary = capsys.readouterr().out
    data = json.loads(summary)
    (tmp_path / "data").unlink()
    assert (
        main(
            [
                "verify-token-split",
                command[2],
                "--expect-input-sha256",
                data["input_sha256"],
                "--expect-manifest-sha256",
                data["manifest_sha256"],
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == summary


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--expect-input-sha256", "b" * 64], "Input SHA"),
        (["--expect-manifest-sha256", "a" * 64], "Manifest SHA"),
        (["--max-record-bytes", "4"], "line 1"),
        (["--max-output-bytes", "10"], "combined"),
        (["--max-document-tokens", "1"], "token limit"),
    ],
)
def test_verify_command_honors_cli_bounds_and_digest_checks(
    command, capsys, flags, message
):
    assert main([*command, "--vocabulary-size", "60"]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit) as stopped:
        main(["verify-token-split", command[2], *flags])
    assert stopped.value.code == 2
    messages = capsys.readouterr()
    assert not messages.out and message in messages.err


def test_verify_command_rejects_misplaced_record_without_exposing_data(
    tmp_path, command, capsys
):
    assert main([*command, "--vocabulary-size", "60"]) == 0
    capsys.readouterr()
    (tmp_path / "result" / "ranking.jsonl").write_bytes(b"[12,2]\n")
    with pytest.raises(SystemExit):
        main(["verify-token-split", command[2]])
    messages = capsys.readouterr()
    assert not messages.out and "[12" not in messages.err
    assert "ranking at line 1" in messages.err
