"""Inspect decoder sensitivity on local weight files and separate ranking data."""

import json
from copy import deepcopy

import pytest
import torch

from slatequant import (
    PackedProjection,
    analyze_stock_sensitivity,
    plan_projection_bindings,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
    save_stock_model,
    score_stock_checkpoint,
)

_LAYERS = (
    "transformer.h.0.attn.c_attn",
    "transformer.h.0.mlp.c_proj",
    "transformer.h.1.mlp.c_fc",
)


def _inputs(tmp_path, *, shards=False):
    stock = pytest.importorskip("transformers")
    torch.manual_seed(31044)
    config = stock.GPT2Config(
        n_embd=16, n_layer=2, n_head=2, n_positions=24, vocab_size=37
    )
    dense = stock.GPT2LMHeadModel(config).eval()
    packed = deepcopy(dense)
    plan_projection_bindings(
        packed,
        {
            name: PackedProjection.from_linear(
                dense.get_submodule(name),
                bits=4,
                group_size=8,
                activation_bits=4,
                residual_columns=(2, 4),
            )
            for name in _LAYERS
        },
    ).apply()
    reference = tmp_path / "dense"
    save_stock_model(reference, dense)
    archive = tmp_path / "packed"
    if shards:
        save_sharded_model_checkpoint(archive, packed, max_shard_bytes=1024)
    else:
        save_model_checkpoint(archive, packed)
    documents = tmp_path / "ranking.jsonl"
    documents.write_bytes(b"[1,3,4,5,2,9,8,7]\n[2,1,5,6]\n")
    options = dict(
        reference=reference, workload="sensitivity", context_size=5, stride=2
    )
    return (archive, reference / "config.json", documents), options


@pytest.mark.parametrize("shards", [False, True])
def test_sensitivity_starts_at_deployed_model_and_can_restore_all(tmp_path, shards):
    files, options = _inputs(tmp_path, shards=shards)
    reference = score_stock_checkpoint(*files, **options, compare_distributions=True)
    pinned = {
        f"expected_{key}": reference[key]
        for key in ("reference_sha256", "checkpoint_sha256")
    }
    result = analyze_stock_sensitivity(*files, **options, **pinned)
    for name in (
        "model_type",
        "attention_implementation",
        "reference_sha256",
        "checkpoint_sha256",
    ):
        assert result[name] == reference.pop(name)
    assert result["baseline"] == reference
    assert [t["layers"] for t in result["trials"]] == [[name] for name in _LAYERS]
    assert result["baseline"]["scored_tokens"] == 10
    assert (
        len(analyze_stock_sensitivity(*files, **options, group_by="block")["trials"])
        == 2
    )
    (restored,) = analyze_stock_sensitivity(*files, **options, group_by="joint")[
        "trials"
    ]
    assert restored["distribution"]["total_variation"]["maximum"] == 0.0
    assert restored["restored"] == reference["dense"]
    assert (
        restored["storage"]["logical_tensor_bytes"]
        == reference["storage"]["dense_model"]["logical_tensor_bytes"]
    )
    json.dumps(result, allow_nan=False)


def test_verified_sensitivity_only_scores_the_ranking_role(tmp_path):
    from slatequant import TokenSplit, split_token_documents

    (archive, config, combined), options = _inputs(tmp_path)
    combined.write_bytes(b"".join(f"[{n},2,1]\n".encode() for n in range(37)))
    folder = tmp_path / "split"
    split = split_token_documents(
        combined,
        folder,
        split=TokenSplit(fit=2, ranking=1, seed=23313),
        vocabulary_size=37,
    )
    pinned = dict(token_split=folder, expected_split_sha256=split.sha256)
    result = analyze_stock_sensitivity(archive, config, **pinned, **options)
    assert result.pop("token_split_sha256") == split.sha256
    assert result.pop("token_split_role") == "ranking"
    assert result == analyze_stock_sensitivity(
        archive, config, folder / "ranking.jsonl", **options
    )
    assert (
        result["baseline"]["scored_tokens"] == split.outputs.ranking.scored_tokens > 0
    )
    held = folder / "heldout.jsonl"
    held.write_bytes(held.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="held_out"):
        analyze_stock_sensitivity(archive, config, **pinned, **options, max_windows=1)


def test_two_way_split_cannot_substitute_a_heldout_role_for_ranking(tmp_path):
    from slatequant import TokenSplit, split_token_documents

    (archive, config, combined), options = _inputs(tmp_path)
    combined.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    folder = tmp_path / "split"
    split = split_token_documents(
        combined,
        folder,
        split=TokenSplit(fit=9, ranking=0, seed=23313),
        vocabulary_size=37,
    )
    with pytest.raises(ValueError, match="disabled token split role.*ranking"):
        analyze_stock_sensitivity(
            archive,
            config,
            token_split=folder,
            expected_split_sha256=split.sha256,
            **options,
        )
    with pytest.raises(ValueError, match="Manifest SHA"):
        analyze_stock_sensitivity(
            archive,
            config,
            token_split=folder,
            expected_split_sha256="a" * 64,
            **options,
        )


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"max_windows": 0}, "Window limit"),
        ({"context_size": 1}, "at least two"),
        ({"workload": "  "}, "nonempty"),
        ({"reference": None}, "dense reference"),
        ({"max_logit_bytes": 23}, "24"),
        ({"layers": ("a", "a")}, "distinct"),
        ({"max_trials": False}, "trial limit"),
    ],
)
def test_invalid_work_requests_do_not_touch_models(changes, message):
    options = dict(reference="missing", workload="test", context_size=5)
    with pytest.raises(ValueError, match=message):
        analyze_stock_sensitivity("archive", "config", "ranking", **(options | changes))


def test_trial_limits_and_pins_are_enforced_before_corpus_io(tmp_path):
    (archive, config, documents), options = _inputs(tmp_path)
    documents.unlink()
    for controls, error in [
        (dict(max_trials=2), "3 restoration trials"),
        (dict(layers=(_LAYERS[1], "lm_head")), "unexpected names"),
        (dict(expected_reference_sha256="a" * 64), "Stock model SHA"),
        (dict(expected_checkpoint_sha256="b" * 64), "Checkpoint SHA"),
    ]:
        with pytest.raises(ValueError, match=error):
            analyze_stock_sensitivity(archive, config, documents, **options, **controls)


def test_selected_trial_cli_checks_pins_and_actual_limit(tmp_path, capsys):
    from slatequant.cli import main

    files, options = _inputs(tmp_path, shards=True)
    focus = (_LAYERS[2], _LAYERS[0])
    request = [
        "sensitivity-stock",
        *map(str, files),
        "--workload",
        options["workload"],
        "--context-size",
        "5",
        "--stride",
        "2",
        "--layer",
        focus[0],
        "--layer",
        focus[1],
        "--max-trials",
        "1",
        "--group-by",
        "joint",
        "--max-logit-bytes",
        "192",
    ]
    with pytest.raises(SystemExit) as error:
        main(request)
    assert error.value.code == 2 and "--reference" in capsys.readouterr().err
    expected = analyze_stock_sensitivity(
        *files,
        **options,
        layers=focus,
        max_trials=1,
        group_by="joint",
        max_logit_bytes=192,
    )
    args = [
        *request,
        "--reference",
        str(options["reference"]),
        "--expect-reference-sha256",
        expected["reference_sha256"],
        "--expect-checkpoint-sha256",
        expected["checkpoint_sha256"],
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == expected
    for suffix in [
        ["--group-by", "layer"],
        ["--layer", focus[0]],
        ["--max-logit-bytes", "23"],
    ]:
        with pytest.raises(SystemExit) as error:
            main([*args, *suffix])
        assert error.value.code == 2 and not capsys.readouterr().out


@pytest.mark.parametrize("shards", [False, True])
def test_sensitivity_report_prices_every_checkpoint_against_fresh_writes(
    tmp_path, shards
):
    from slatequant import (
        inspect_model_checkpoint,
        load_model_checkpoint,
        load_stock_model,
    )

    paths, options = _inputs(tmp_path, shards=shards)
    report = analyze_stock_sensitivity(*paths, **options)
    source = load_stock_model(options["reference"])
    original = inspect_model_checkpoint(paths[0])
    for key in ("tensor_bytes", "checkpoint_bytes"):
        assert report["baseline_checkpoint"][key] == original[key]
    for index, trial in enumerate(report["trials"]):
        deployed = load_model_checkpoint(paths[0], source)
        (layer,) = trial["layers"]
        path, _, key = layer.rpartition(".")
        setattr(
            deployed.get_submodule(path), key, deepcopy(source.get_submodule(layer))
        )
        saved = tmp_path / f"trial-{index}"
        save_model_checkpoint(saved, deployed)
        observed = inspect_model_checkpoint(saved)
        price = trial["checkpoint"]
        assert price["packed_projections"] == observed["projections"] == 2
        assert price["checkpoint_bytes"] == saved.stat().st_size
        assert price["tensor_bytes"] == observed["tensor_bytes"]
        assert price["manifest_within_limit"]
    restored = analyze_stock_sensitivity(*paths, **options, group_by="joint")
    assert restored["trials"][0]["checkpoint"]["checkpoint_bytes"] is None


@pytest.mark.parametrize("choice", ["mean_kl", "peak_kl", "mean_tv", "mean_nll"])
def test_selected_trial_matches_independent_ranking(tmp_path, choice):
    paths, options = _inputs(tmp_path)
    report = analyze_stock_sensitivity(*paths, **options, objective=choice)
    baseline = report["baseline"]
    price = report["baseline_checkpoint"]

    def score(row):
        if choice == "mean_nll":
            return (row.get("packed") or row["restored"])[
                "mean_negative_log_likelihood"
            ]
        if choice == "mean_tv":
            return row["distribution"]["total_variation"]["mean"]
        key = "maximum" if choice == "peak_kl" else "mean"
        return row["distribution"]["dense_to_packed_kl"][key]

    ranked = [
        (score(baseline), price["tensor_bytes"], price["checkpoint_bytes"], [], 0)
    ]
    for i, row in enumerate(report["trials"], 1):
        cost = row["checkpoint"]
        ranked.append(
            (
                score(row),
                cost["tensor_bytes"],
                cost["checkpoint_bytes"],
                row["layers"],
                i,
            )
        )
    value, _, _, layers, number = min(ranked)
    selection = report["selection"]
    assert selection["winner"]["trial"] == number
    assert selection["winner"]["layers"] == layers
    assert selection["winner"]["score"] == value
    assert selection["eligible"] == 4 and not selection["excluded"]


def test_keep_current_model_or_report_no_eligible_checkpoint(tmp_path):
    paths, options = _inputs(tmp_path)
    initial = analyze_stock_sensitivity(*paths, **options, group_by="joint")
    assert initial["selection"]["winner"]["trial"] == 0
    assert initial["selection"]["excluded"] == [{"trial": 1, "reason": "fully_dense"}]
    for cap, key in [
        ("max_model_bytes", "tensor_bytes"),
        ("max_checkpoint_bytes", "checkpoint_bytes"),
    ]:
        threshold = initial["baseline_checkpoint"][key]
        exact = analyze_stock_sensitivity(*paths, **options, **{cap: threshold})
        assert exact["selection"]["winner"]["trial"] == 0
        below = analyze_stock_sensitivity(*paths, **options, **{cap: threshold - 1})
        assert below["selection"]["winner"] is None
        assert len(below["trials"]) == len(_LAYERS)


def test_cli_budget_exit_code_distinguishes_no_fit_from_invalid_input(tmp_path, capsys):
    from slatequant.cli import main

    paths, options = _inputs(tmp_path)
    args = [
        "sensitivity-stock",
        *map(str, paths),
        "--workload",
        "test",
        "--context-size",
        "5",
        "--objective",
        "peak_kl",
        "--reference",
        str(options["reference"]),
    ]
    assert main([*args, "--require-eligible"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selection"]["objective"] == "peak_kl"
    assert result["selection"]["winner"] is not None
    for limit in ("--max-model-bytes", "--max-checkpoint-bytes"):
        assert main([*args, limit, "1"]) == 0
        rejected = json.loads(capsys.readouterr().out)
        assert rejected["selection"]["winner"] is None
        assert main([*args, limit, "1", "--require-eligible"]) == 1
        assert json.loads(capsys.readouterr().out) == rejected
        with pytest.raises(SystemExit) as invalid:
            main([*args, limit, "-1"])
        assert invalid.value.code == 2
        assert not capsys.readouterr().out


@pytest.mark.parametrize("joint", [False, True])
def test_publish_selected_checkpoint_and_rescore_it_under_its_new_digest(
    tmp_path, joint
):
    from hashlib import sha256

    from slatequant import inspect_model_checkpoint

    files, options = _inputs(tmp_path, shards=True)
    target = tmp_path / "winner.sqpack"
    result = analyze_stock_sensitivity(
        *files, **options, group_by="joint" if joint else "layer", output=target
    )
    selected = result["selection"]["winner"]
    digest = sha256(target.read_bytes()).hexdigest()
    assert result["output"] == {
        "format": "single",
        "published": True,
        "checkpoint_sha256": digest,
    }
    assert target.stat().st_size == selected["checkpoint_bytes"]
    assert inspect_model_checkpoint(target)["tensor_bytes"] == selected["tensor_bytes"]
    check = score_stock_checkpoint(
        target,
        *files[1:],
        **options,
        compare_distributions=True,
        expected_checkpoint_sha256=digest,
        expected_reference_sha256=result["reference_sha256"],
    )
    assert check["distribution"]["dense_to_packed_kl"]["mean"] == selected["score"]
    if joint:
        assert selected["trial"] == 0
        assert digest == result["checkpoint_sha256"]
        assert check["packed"] == result["baseline"]["packed"]
    else:
        assert selected["trial"] > 0
        assert digest != result["checkpoint_sha256"]
        trial = result["trials"][selected["trial"] - 1]
        assert check["packed"] == trial["restored"]
        assert check["distribution"] == trial["distribution"]


def test_infeasible_restoration_never_creates_a_file(tmp_path):
    files, options = _inputs(tmp_path)
    target = tmp_path / "not-selected"
    result = analyze_stock_sensitivity(
        *files, **options, output=target, max_model_bytes=1
    )
    assert result["output"] == {"published": False, "format": "single"}
    assert not target.exists()


def test_export_shard_size_independent_of_import_limit(tmp_path):
    from slatequant import inspect_sharded_model_checkpoint

    paths, options = _inputs(tmp_path, shards=True)
    single = tmp_path / "one"
    shards = tmp_path / "many"
    a = analyze_stock_sensitivity(
        *paths, **options, output=single, max_shard_bytes=1024
    )
    b = analyze_stock_sensitivity(
        *paths, **options, output=shards, max_shard_bytes=1024, output_shard_bytes=2099
    )
    assert b["output"]["format"] == "sharded"
    assert a["output"]["checkpoint_sha256"] == b["output"]["checkpoint_sha256"]
    assert a["selection"] == b["selection"]
    cost = inspect_sharded_model_checkpoint(shards, max_shard_bytes=2099)
    assert single.stat().st_size == cost["checkpoint_bytes"]
    assert max(part.stat().st_size for part in shards.glob("part-*.qmc")) == 2099
    with pytest.raises(ValueError, match="shard"):
        inspect_sharded_model_checkpoint(shards, max_shard_bytes=1024)


@pytest.mark.parametrize(
    "destination,limit,reason",
    [
        (False, 10, "destination"),
        (True, -1, "positive integer"),
        (True, False, "positive integer"),
    ],
)
def test_output_shard_settings_checked_before_model_io(
    tmp_path, destination, limit, reason
):
    with pytest.raises(ValueError, match=reason):
        analyze_stock_sensitivity(
            "missing",
            "missing",
            "missing",
            reference="missing",
            workload="rank",
            context_size=5,
            output=(tmp_path / "target") if destination else None,
            output_shard_bytes=limit,
        )


@pytest.mark.parametrize("shard_size", [None, 2048])
def test_cli_writes_only_a_ranked_choice_and_never_overwrites(
    tmp_path, capsys, shard_size
):
    from slatequant import inspect_model_checkpoint
    from slatequant.cli import main

    paths, options = _inputs(tmp_path)
    output = tmp_path / "chosen"
    args = [
        "sensitivity-stock",
        *map(str, paths),
        "--workload",
        "trial",
        "--context-size",
        "5",
        "--reference",
        str(options["reference"]),
        "--output",
        str(output),
    ]
    if shard_size:
        args.extend(["--output-shard-bytes", str(shard_size)])
    assert main([*args, "--max-model-bytes", "1"]) == 1
    assert not json.loads(capsys.readouterr().out)["output"]["published"]
    assert not output.exists()
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["output"]["published"]
    assert output.is_dir() == bool(shard_size)
    saved = inspect_model_checkpoint(output)
    assert saved["checkpoint_sha256"] == result["output"]["checkpoint_sha256"]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    attempt = capsys.readouterr()
    assert "already exists" in attempt.err and not attempt.out
    assert inspect_model_checkpoint(output) == saved


@pytest.mark.parametrize("shard_bytes", [None, 2048])
def test_delayed_bad_record_and_wrong_live_price_leave_no_partial_export(
    tmp_path, shard_bytes, monkeypatch
):
    from slatequant import stock_sensitivity

    files, options = _inputs(tmp_path)
    output = tmp_path / "winner"
    options.update(output=output, output_shard_bytes=shard_bytes)
    initial = set(tmp_path.iterdir())
    valid = files[2].read_bytes()
    files[2].write_bytes(valid + b"[1,44]\n")
    with pytest.raises(ValueError, match="line 3"):
        analyze_stock_sensitivity(*files, **options)
    assert set(tmp_path.iterdir()) == initial
    files[2].write_bytes(valid)
    monkeypatch.setattr(
        stock_sensitivity, "_model_checkpoint_bytes", lambda *a, **kw: 1
    )
    with pytest.raises(RuntimeError, match="measured price"):
        analyze_stock_sensitivity(*files, **options)
    assert set(tmp_path.iterdir()) == initial


@pytest.mark.parametrize("shard_bytes", [None, 2048])
def test_concurrent_writer_keeps_its_file_if_it_wins_during_scoring(
    tmp_path, shard_bytes, monkeypatch
):
    from slatequant import stock_sensitivity

    files, options = _inputs(tmp_path)
    output = tmp_path / "winner"
    original = stock_sensitivity._evaluate_windows

    def competing_writer(*args, **kwargs):
        score = original(*args, **kwargs)
        output.write_bytes(b"existing data")
        return score

    monkeypatch.setattr(stock_sensitivity, "_evaluate_windows", competing_writer)
    initial = set(tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        analyze_stock_sensitivity(
            *files, **options, output=output, output_shard_bytes=shard_bytes
        )
    assert output.read_bytes() == b"existing data"
    assert set(tmp_path.iterdir()) == initial | {output}
