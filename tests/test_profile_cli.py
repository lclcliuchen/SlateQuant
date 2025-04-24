"""Profile commands operate on files produced by the installed decoder APIs."""

import json

import pytest

from quik import load_input_profiles
from quik.cli import main

_QUERY = "model.layers.0.self_attn.q_proj"


@pytest.fixture
def capture(tmp_path, decoder):
    docs = tmp_path / "tokens.jsonl"
    docs.write_bytes(b"[1,2,3]\n[4,5]\n")
    return [
        "profile-stock",
        str(decoder),
        str(docs),
        str(tmp_path / "stats.ap"),
        "--context-size",
        "2",
    ]


@pytest.mark.parametrize(
    ("flags", "size"),
    [(["--all-blocks"], 7), (["--block", "0"], 7), (["--layer", _QUERY], 1)],
)
def test_capture_summary_matches_saved_statistics(capture, flags, size, capsys):
    assert main([*capture, *flags]) == 0
    report = json.loads(capsys.readouterr().out)
    profiles = load_input_profiles(capture[3])
    assert len(profiles) == size
    assert report["payload_bytes"] == sum(p.payload_bytes for p in profiles.values())
    assert sorted(report["layers"]) == sorted(profiles)
    item = profiles[_QUERY]
    assert report["layers"][_QUERY] == {
        "inputs": 16,
        "calls": 3,
        "rows": 5,
        "max_peak": item.peaks.max().item(),
        "max_rms": item.rms.max().item(),
        "parameter_sha256": item.parameter_sha256,
    }


def test_capture_rejects_conflicting_destination_before_source(tmp_path, capsys):
    output = tmp_path / "preserved"
    output.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        main(
            [
                "profile-stock",
                "absent",
                "absent",
                str(output),
                "--context-size",
                "4",
                "--all-blocks",
            ]
        )
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--block", "0", "--layer", _QUERY],
        ["--all-blocks", "--max-windows", "0"],
        ["--all-blocks", "--max-line-bytes", "3"],
        ["--block", "0", "--max-document-tokens", "2"],
        ["--layer", _QUERY, "--max-profile-bytes", "191"],
    ],
)
def test_invalid_capture_does_not_leave_output(capture, flags, tmp_path):
    with pytest.raises(SystemExit):
        main([*capture, *flags])
    assert not (tmp_path / "stats.ap").exists()
    assert not list(tmp_path.glob(".quik-*"))
