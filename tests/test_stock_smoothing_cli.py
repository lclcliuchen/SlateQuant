"""Plan and transform offline decoders with the public command handlers."""

import json

import pytest

from slatequant import TokenSplit, load_input_profiles, split_token_documents
from slatequant.cli import main


@pytest.mark.parametrize("selection", [["--all-blocks"], ["--block", "0"]])
def test_inspected_profile_size_matches_the_collector(
    decoder, tmp_path, capsys, selection
):
    assert main(["inspect-smoothing", str(decoder), *selection]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["model_type"] == "llama"
    assert plan["probe_tokens"] == 2 and plan["profile_bytes"] == 960
    assert plan["layers"] == [
        name for group in plan["groups"] for name in group["projections"]
    ]
    assert [g["normalization"] for g in plan["groups"]] == [
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
    ]

    tokens = tmp_path / "docs"
    tokens.write_bytes(b"[1,2,3,4,5]\n")
    archive = tmp_path / "profile"
    assert (
        main(
            [
                "profile-stock",
                str(decoder),
                str(tokens),
                str(archive),
                *selection,
                "--smoothing-only",
                "--max-profile-bytes",
                str(plan["profile_bytes"]),
                "--context-size",
                "3",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["payload_bytes"] == plan["profile_bytes"]
    assert load_input_profiles(archive).keys() == set(plan["layers"])


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--block", "2"],
        ["--all-blocks", "--block", "0"],
        ["--all-blocks", "--max-template-bytes", "1"],
        ["--all-blocks", "--max-tensor-bytes", "1"],
    ],
)
def test_smoothing_plan_requires_valid_selection_and_budgets(decoder, capsys, flags):
    with pytest.raises(SystemExit) as error:
        main(["inspect-smoothing", str(decoder), *flags])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "error:" in output.err


@pytest.fixture
def smooth_args(decoder, tmp_path):
    from slatequant import profile_stock_inputs, save_input_profiles

    docs = tmp_path / "fit"
    docs.write_bytes(b"[1,2,3,4]\n[8,9]\n")
    profile = tmp_path / "fit.ap"
    inputs = profile_stock_inputs(decoder, docs, context_size=3, smoothing_only=True)
    save_input_profiles(profile, inputs)
    return [
        "smooth-stock",
        str(decoder),
        str(profile),
        str(tmp_path / "folded"),
        "--all-blocks",
    ]


@pytest.mark.parametrize("mode", ["power-of-two", "continuous"])
def test_smoothing_cli_reports_actual_export_and_channel_statistics(
    smooth_args, tmp_path, capsys, mode
):
    from hashlib import sha256

    import torch

    from slatequant import load_stock_model, smooth_stock_model

    assert (
        main(
            [
                *smooth_args,
                "--scale-mode",
                mode,
                "--alpha",
                "0.75",
                "--max-factor",
                "4",
                "--max-shard-bytes",
                "4200",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["alpha"] == 0.75 and report["scale_mode"] == mode
    assert report["max_factor"] == 4
    exported = report["export"]
    path = tmp_path / "folded"
    assert exported["shards"] > 1
    assert sum(p.stat().st_size for p in path.iterdir()) == exported["file_bytes"]
    for item in exported["files"]:
        assert sha256((path / item["name"]).read_bytes()).hexdigest() == item["sha256"]
    actual = load_stock_model(path)
    profiles = load_input_profiles(smooth_args[2])
    expected = smooth_stock_model(
        smooth_args[1], profiles, alpha=0.75, max_factor=4, scale_mode=mode
    )
    for name, value in actual.state_dict().items():
        assert torch.equal(expected.model.state_dict()[name], value)
    assert len(report["groups"]) == 2
    for group, scale in zip(report["groups"], expected.scales):
        assert group["rows"] == 6
        assert group["channels"] == 16
        assert group["adjusted"] == 16 - scale.factors.count(1.0)
        assert group["minimum"] == min(scale.factors)
        assert group["maximum"] == max(scale.factors)
        assert group["statistics_sha256"] == scale.statistics_sha256


@pytest.mark.parametrize(
    "options, message",
    [
        (["--alpha", "nan"], "alpha"),
        (["--max-factor", "0"], "factor"),
        (["--max-profile-bytes", "959"], "limit"),
        (["--max-template-bytes", "1"], "limit"),
        (["--max-tensor-bytes", "1"], "limit"),
        (["--max-shard-bytes", "20"], "header"),
        (["--scale-mode", "unknown"], "invalid choice"),
    ],
)
def test_command_errors_leave_no_export_or_success_report(
    smooth_args, tmp_path, capsys, options, message
):
    with pytest.raises(SystemExit) as error:
        main([*smooth_args, *options])
    assert error.value.code == 2
    result = capsys.readouterr()
    assert result.out == "" and message in result.err
    assert not (tmp_path / "folded").exists()
    assert not list(tmp_path.glob(".slatequant-stock-*"))


def test_command_checks_destination_before_model_and_profile(capsys, tmp_path):
    existing = tmp_path / "existing"
    existing.write_bytes(b"other")
    for path, reason in [
        (existing, "already exists"),
        (tmp_path / "absent" / "out", "parent"),
    ]:
        with pytest.raises(SystemExit):
            main(["smooth-stock", "absent", "absent", str(path), "--all-blocks"])
        assert reason in capsys.readouterr().err
    assert existing.read_bytes() == b"other"


def test_checked_export_honors_masks_and_overlap(smooth_args, tmp_path, capsys):
    checks = tmp_path / "check.jsonl"
    checks.write_bytes(
        b'{"tokens":[1,2,3,4,5,6],"score_mask":[false,false,true,true,true,true]}\n'
    )
    assert (
        main(
            [
                *smooth_args,
                "--validate",
                str(checks),
                "--context-size",
                "4",
                "--stride",
                "2",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "exported"
    validation = report["validation"]
    assert "token_split_sha256" not in validation
    assert validation["scored_tokens"] == 4 and validation["windows"] == 2
    assert validation["top1_changes"] == validation["outside_tolerance"] == 0
    assert validation["require_top1"]
    assert validation["rtol"] == validation["atol"] == 0
    assert (tmp_path / "folded" / "model.safetensors").is_file()


@pytest.mark.parametrize(
    "options",
    [
        ["--validate", "absent"],
        ["--allow-top1-change"],
        ["--atol", "0"],
        ["--max-windows", "0"],
        ["--context-size", "4"],
    ],
)
def test_validation_flags_require_a_complete_request(
    smooth_args, tmp_path, capsys, options
):
    with pytest.raises(SystemExit) as error:
        main([*smooth_args, *options])
    assert error.value.code == 2 and "--validate" in capsys.readouterr().err
    assert not (tmp_path / "folded").exists()


def test_failed_check_produces_metrics_without_a_checkpoint(
    smooth_args, tmp_path, capsys, monkeypatch
):
    import slatequant.stock_smoothing as runtime

    path = tmp_path / "verify"
    path.write_bytes(b"[17,22,23,11]\n")
    fold = runtime._fold_group

    def changed(model, group, targets, factors):
        fold(model, group, targets, factors)
        model.get_submodule(group.projections[-1]).weight.zero_()

    monkeypatch.setattr(runtime, "_fold_group", changed)
    arguments = [*smooth_args, "--validate", str(path), "--context-size", "4"]
    assert main(arguments) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "validation_failed" and "export" not in report
    assert report["validation"]["outside_tolerance"] > 0
    assert not (tmp_path / "folded").exists()


def test_checked_export_reports_the_same_split_as_profile_capture(
    decoder, tmp_path, capsys
):
    docs = tmp_path / "tokens"
    docs.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    folder = tmp_path / "split"
    split = split_token_documents(
        docs, folder, split=TokenSplit(fit=9, ranking=0, seed=23313), vocabulary_size=61
    )
    archive = str(tmp_path / "profile")
    output = tmp_path / "exported"
    arguments = ["--all-blocks", "--context-size", "4", "--token-split", str(folder)]
    pin = ["--expect-split-sha256", split.sha256]
    main(["profile-stock", str(decoder), archive, "--smoothing-only", *arguments, *pin])
    captured = json.loads(capsys.readouterr().out)
    command = ["smooth-stock", str(decoder), archive, str(output), *arguments]
    for flags, message in [
        (["--expect-split-sha256", "f" * 64], "profile and requested"),
        (["--max-split-bytes", "2"], "combined output"),
        (["--validate", str(docs)], "Choose either"),
    ]:
        with pytest.raises(SystemExit):
            main([*command, *flags])
        assert message in capsys.readouterr().err
        assert not output.exists()
    assert main([*command, *pin]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["profile_origin"] == {
        "model_sha256": captured["model_sha256"],
        "token_split_sha256": split.sha256,
        "token_split_role": "fit",
        "context_size": 4,
        "window_ranges": [[0, 2]],
    }
    report = summary["validation"]
    assert report["scored_tokens"] == 2
    assert (
        report["token_split_sha256"] == split.sha256 == captured["token_split_sha256"]
    )
    assert (
        captured["token_split_role"] == "fit"
        and report["token_split_role"] == "held_out"
    )
    assert report["outside_tolerance"] == 0 and output.is_dir()


@pytest.mark.parametrize(
    "flags", [["--max-split-bytes", "1024"], ["--expect-split-sha256", "c" * 64]]
)
def test_check_options_must_be_enforced_before_export(
    smooth_args, flags, tmp_path, capsys
):
    with pytest.raises(SystemExit):
        main([*smooth_args, *flags])
    assert "require --token-split" in capsys.readouterr().err
    assert not (tmp_path / "folded").exists()


def test_smoothing_cannot_switch_partitions_between_profile_and_validation(
    decoder, tmp_path, capsys
):
    docs = tmp_path / "records"
    args = ["--all-blocks", "--context-size", "4"]
    profile = tmp_path / "peaks"
    output = tmp_path / "out"
    for name, prefix in (("first", b""), ("second", b"\n")):
        docs.write_bytes(prefix + b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
        split = split_token_documents(
            docs,
            tmp_path / name,
            split=TokenSplit(fit=9, ranking=0, seed=23313),
            vocabulary_size=61,
        )
    main(
        [
            "profile-stock",
            str(decoder),
            str(profile),
            "--smoothing-only",
            "--token-split",
            str(tmp_path / "first"),
            *args,
        ]
    )
    assert json.loads(capsys.readouterr().out)["token_split_sha256"] != split.sha256
    command = [
        "smooth-stock",
        str(decoder),
        str(profile),
        str(output),
        "--token-split",
        str(tmp_path / "second"),
        *args,
    ]
    for flags, reason in (
        ([], "Manifest SHA"),
        (["--expect-split-sha256", split.sha256], "profile and requested"),
    ):
        with pytest.raises(SystemExit):
            main([*command, *flags])
        result = capsys.readouterr()
        assert reason in result.err and not result.out
        assert not output.exists()
