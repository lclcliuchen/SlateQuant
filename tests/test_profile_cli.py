"""Profile commands operate on files produced by the installed decoder APIs."""

import json
import os
from pathlib import Path

import pytest
import torch

from slatequant import TokenSplit, load_input_profiles, split_token_documents
from slatequant.cli import main
from slatequant.profile_cli import _top_features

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
    [
        (["--all-blocks"], 7),
        (["--block", "0"], 7),
        (["--layer", _QUERY], 1),
        (["--all-blocks", "--smoothing-only"], 5),
        (["--block", "0", "--smoothing-only"], 5),
    ],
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


def test_smoothing_capture_rejects_partial_group_selection(capture, capsys):
    with pytest.raises(SystemExit):
        main([*capture, "--layer", _QUERY, "--smoothing-only"])
    assert "block selection" in capsys.readouterr().err
    assert not Path(capture[3]).exists()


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
    assert not list(tmp_path.glob(".slatequant-*"))


def test_inspect_reads_verified_file_without_source(capture, capsys):
    main([*capture, "--all-blocks"])
    original = capsys.readouterr().out
    main(["inspect-profiles", capture[3]])
    assert capsys.readouterr().out == original
    main(["inspect-profiles", capture[3], "--top", "3", "--layer", _QUERY])
    report = json.loads(capsys.readouterr().out)
    assert report["payload_bytes"] == 16 * 12
    assert list(report["layers"]) == [_QUERY]
    profile = load_input_profiles(capture[3])[_QUERY]
    for name, values in [("peak", profile.peaks), ("rms", profile.rms)]:
        order = sorted(range(16), key=lambda i: -float(values[i]))
        assert report["layers"][_QUERY]["top_" + name] == [
            {"column": i, "value": float(values[i])} for i in order[:3]
        ]


@pytest.mark.parametrize(
    "flags",
    [
        ["--top", "-1"],
        ["--top", "129"],
        ["--layer", "missing"],
        ["--layer", _QUERY, "--layer", _QUERY],
        ["--max-profile-bytes", "1"],
    ],
)
def test_failed_inspection_prints_no_statistics(capture, flags, capsys):
    main([*capture, "--layer", _QUERY])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["inspect-profiles", capture[3], *flags])
    assert not capsys.readouterr().out


def test_merge_recovers_moments_of_uneven_documents(capture, tmp_path, capsys):
    parts = [tmp_path / f"{i}.ap" for i in range(2)]
    joined = tmp_path / "joined.ap"
    main([*capture, "--all-blocks"])
    complete = load_input_profiles(capture[3])
    for path, line in zip(parts, (b"[1,2,3]\n", b"[4,5]\n"), strict=True):
        Path(capture[2]).write_bytes(line)
        main([*capture[:3], str(path), *capture[4:], "--all-blocks"])
    capsys.readouterr()
    inputs = [p.read_bytes() for p in parts]
    main(["merge-profiles", str(joined), *map(str, parts)])
    report = json.loads(capsys.readouterr().out)
    assert report["layers"][_QUERY]["rows"] == 5
    assert [p.read_bytes() for p in parts] == inputs
    combined = load_input_profiles(joined)
    assert combined.keys() == complete.keys()
    for name, profile in combined.items():
        expected = complete[name]
        assert (profile.calls, profile.rows) == (expected.calls, expected.rows)
        torch.testing.assert_close(profile.peaks, expected.peaks, rtol=0, atol=0)
        torch.testing.assert_close(profile.rms, expected.rms, rtol=1e-14, atol=0)


@pytest.mark.parametrize("case", ["single", "alias", "damaged", "layers", "overflow"])
def test_merge_rejects_repeated_and_incompatible_inputs(
    capture, tmp_path, capsys, case
):
    first, second, joined = Path(capture[3]), tmp_path / "two", tmp_path / "out"
    main([*capture, "--layer", _QUERY])
    flags = []
    if case == "alias":
        os.link(first, second)
    elif case == "damaged":
        second.write_bytes(first.read_bytes()[:-1])
    elif case == "layers":
        main([*capture[:3], str(second), *capture[4:], "--all-blocks"])
    elif case == "overflow":
        second.write_bytes(first.read_bytes())
        flags = ["--max-profile-bytes", "191"]
    paths = [str(first)] if case == "single" else [str(first), str(second)]
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["merge-profiles", str(joined), *paths, *flags])
    assert not capsys.readouterr().out
    assert not joined.exists()


def test_pack_uses_checked_profile_and_reports_source_rows(capture, tmp_path, capsys):
    main([*capture, "--all-blocks", "--max-windows", "1"])
    capsys.readouterr()
    output = tmp_path / "checkpoint"
    args = [
        "pack-stock",
        capture[1],
        capture[2],
        str(output),
        "--context-size",
        "4",
        "--layer",
        _QUERY,
        "--group-size",
        "8",
        "--keep",
        "3",
        "--input-profile",
        capture[3],
        "--profile-metric",
        "rms",
    ]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input_profiles"]["metric"] == "rms"
    assert report["input_profiles"]["layers"][_QUERY]["rows"] == 2
    assert report["calibration"]["tokens"] == 5
    item = load_input_profiles(capture[3])[_QUERY]
    expected = sorted(range(16), key=lambda i: -float(item.rms[i]))[:3]
    assert report["layers"][_QUERY]["residual_columns"] == sorted(expected)
    assert output.is_file()


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (["--max-profile-bytes", "30"], "require --input-profile"),
        (["--profile-metric", "peak"], "require --input-profile"),
        (["--input-profile", "absent"], "requires --keep"),
        (
            [
                "--input-profile",
                "absent",
                "--keep",
                "1",
                "--residual-selection",
                "activation-peak",
            ],
            "Use --profile-metric",
        ),
    ],
)
def test_invalid_inline_profile_flags_fail_before_decoder_io(
    tmp_path, flags, reason, capsys
):
    destination = tmp_path / "new"
    with pytest.raises(SystemExit):
        main(
            [
                "pack-stock",
                "absent",
                "absent",
                str(destination),
                "--context-size",
                "3",
                "--all-blocks",
                *flags,
            ]
        )
    assert reason in capsys.readouterr().err
    assert not destination.exists()


def test_pack_enforces_archive_size_before_model_io(capture, tmp_path, capsys):
    main([*capture, "--layer", _QUERY])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(
            [
                "pack-stock",
                "absent",
                "absent",
                str(tmp_path / "output"),
                "--context-size",
                "3",
                "--layer",
                _QUERY,
                "--input-profile",
                capture[3],
                "--max-profile-bytes",
                "191",
                "--keep",
                "2",
            ]
        )
    assert "require 192" in capsys.readouterr().err


def test_capture_cli_pins_fit_rows_and_reports_the_partition(capture, capsys, tmp_path):
    doc = Path(capture[2])
    doc.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    folder = tmp_path / "parts"
    split = split_token_documents(
        doc, folder, split=TokenSplit(fit=9, ranking=0, seed=23313), vocabulary_size=61
    )
    command = [
        *capture[:2],
        *capture[3:],
        "--token-split",
        str(folder),
        "--layer",
        _QUERY,
    ]
    for flags, reason in (
        (["--expect-split-sha256", "a" * 64], "Manifest SHA"),
        (["--max-split-bytes", "3"], "combined output"),
    ):
        with pytest.raises(SystemExit):
            main(command + flags)
        assert reason in capsys.readouterr().err
        assert not Path(capture[3]).exists()

    main(command + ["--expect-split-sha256", split.sha256])
    report = json.loads(capsys.readouterr().out)
    assert report["token_split_sha256"] == split.sha256
    assert report["token_split_role"] == "fit"
    assert report["layers"][_QUERY]["rows"] == 4
    assert load_input_profiles(capture[3])[_QUERY].rows == 4


def test_merge_and_inspect_report_actual_fit_windows(tmp_path, decoder, capsys):
    doc = tmp_path / "records"
    doc.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    folder = tmp_path / "split"
    split = split_token_documents(
        doc, folder, split=TokenSplit(fit=9, ranking=0, seed=23313), vocabulary_size=61
    )

    def run(*cmd):
        assert main(list(map(str, cmd))) == 0
        return json.loads(capsys.readouterr().out)

    def collect(filename, start, size):
        report = run(
            "profile-stock",
            decoder,
            tmp_path / filename,
            "--token-split",
            folder,
            "--all-blocks",
            "--context-size",
            1,
            "--start-window",
            start,
            "--max-windows",
            size,
        )
        assert report["token_split_sha256"] == split.sha256
        assert run("inspect-profiles", tmp_path / filename) == report
        return report

    assert collect("first", 0, 2)["window_ranges"] == [[0, 2]]
    assert collect("tail", 2, 12)["window_ranges"] == [[2, 4]]
    full = collect("full", 0, 4)
    joined = tmp_path / "joined"
    report = run("merge-profiles", joined, tmp_path / "tail", tmp_path / "first")
    assert report["window_ranges"] == full["window_ranges"] == [[0, 4]]
    assert report["token_split_role"] == "fit" and report["context_size"] == 1
    assert report == run("inspect-profiles", joined)
    assert report["layers"][_QUERY]["rows"] == 4

    output = tmp_path / "bad"
    with pytest.raises(SystemExit):
        main(["merge-profiles", str(output), str(joined), str(tmp_path / "first")])
    assert "overlap at index 0" in capsys.readouterr().err
    assert not output.exists()


def test_top_features_returns_nothing_for_zero_count():
    values = torch.tensor([0.1, 0.9, 0.5])
    assert _top_features(values, 0) == []
