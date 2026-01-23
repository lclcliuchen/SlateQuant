"""Check model identity across the complete local decoder command family."""

import json

import pytest

from slatequant import (
    TokenSplit,
    inspect_stock_model,
    load_input_profiles,
    split_token_documents,
)
from slatequant.cli import main


@pytest.mark.parametrize(
    "command",
    [
        "inspect-stock",
        "profile-stock",
        "pack-stock",
        "estimate-stock",
        "budget-stock",
        "inspect-smoothing",
        "smooth-stock",
    ],
)
def test_wrong_model_digest_prevents_cli_publication(
    tmp_path, decoder, capsys, command
):
    source = str(decoder)
    output = tmp_path / "result"
    data = tmp_path / "fit.jsonl"
    data.write_bytes(b"[1,2,3,4]\n")
    rank = tmp_path / "rank.jsonl"
    rank.write_bytes(b"[2,3,4,5]\n")
    profile = tmp_path / "stats.ap"
    selection = ["--all-blocks"]
    runtime = [*selection, "--context-size", "4"]
    if command == "smooth-stock":
        main(
            [
                "profile-stock",
                source,
                str(data),
                str(profile),
                *runtime,
                "--smoothing-only",
            ]
        )
        capsys.readouterr()
    args = {
        "inspect-stock": [],
        "profile-stock": [str(data), str(output), *runtime],
        "pack-stock": [str(data), str(output), *runtime],
        "estimate-stock": selection,
        "budget-stock": [
            str(data),
            str(rank),
            *runtime,
            "--max-model-bytes",
            "1000000",
            "--workload",
            "review",
            "--output",
            str(output),
        ],
        "inspect-smoothing": selection,
        "smooth-stock": [str(profile), str(output), *selection],
    }
    with pytest.raises(SystemExit) as error:
        main([command, source, *args[command], "--expect-model-sha256", "0" * 64])
    captured = capsys.readouterr()
    assert error.value.code == 2 and not captured.out
    assert "Stock model SHA-256 does not match" in captured.err
    assert not output.exists()


def test_verified_cli_capture_reuses_the_same_digest_for_pack_and_merge(
    tmp_path, decoder, capsys
):
    pin = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    data = tmp_path / "source.jsonl"
    data.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    split = tmp_path / "parts"

    partition = split_token_documents(
        data, split, split=TokenSplit(fit=9, ranking=0, seed=23313), vocabulary_size=61
    )
    options = [
        "--token-split",
        str(split),
        "--expect-model-sha256",
        pin,
        "--expect-split-sha256",
        partition.sha256,
        "--layer",
        "model.layers.0.mlp.down_proj",
        "--context-size",
        "2",
    ]
    profile_files = []
    for offset in (1, 0):
        path = tmp_path / f"part{offset}.ap"
        main(
            [
                "profile-stock",
                str(decoder),
                str(path),
                *options,
                "--start-window",
                str(offset),
                "--max-windows",
                "1",
            ]
        )
        assert json.loads(capsys.readouterr().out)["model_sha256"] == pin
        assert path.read_bytes()[:8] == b"SQNTAP03"
        profile_files.append(str(path))
    merged = tmp_path / "complete.ap"
    main(["merge-profiles", str(merged), *profile_files])
    assert json.loads(capsys.readouterr().out)["model_sha256"] == pin
    assert all(
        item.origin.model_sha256 == pin for item in load_input_profiles(merged).values()
    )
    output = tmp_path / "output.qmc"
    main(
        [
            "pack-stock",
            str(decoder),
            str(output),
            *options,
            "--input-profile",
            str(merged),
            "--keep",
            "2",
            "--group-size",
            "8",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["input_profiles"]["model_sha256"] == pin
    assert output.is_file()
