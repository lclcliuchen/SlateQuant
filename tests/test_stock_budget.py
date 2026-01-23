"""Local decoder precision menus, fit data and ranking contracts."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from slatequant import (
    CheckpointBudget,
    LayerCalibrationOptions,
    ProfileOrigin,
    StockPrecisionPlan,
    TokenSplit,
    estimate_stock_budget,
    inspect_sharded_model_checkpoint,
    inspect_stock_model,
    load_model_checkpoint,
    load_stock_model,
    pack_stock_checkpoint,
    plan_stock_budget,
    profile_stock_inputs,
    rank_profile_columns,
    save_input_profiles,
    save_model_checkpoint,
    split_token_documents,
)
from slatequant.cli import main
from slatequant.stock_budget_cli import _MENU_BYTES, _read_menu


def test_cli_estimate_prices_named_choices_and_preserves_sources(
    decoder, tmp_path, capsys
):
    menu = tmp_path / "menu.json"
    raw = b'{"float":null,"small":{"bits":4,"group_size":8}}'
    menu.write_bytes(raw)
    name = "model.layers.0.mlp.down_proj"
    main(
        [
            "estimate-stock",
            str(decoder),
            "--menu",
            str(menu),
            "--layer",
            name,
            "--max-rows",
            "9",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    options = {name: {"float": None, "small": LayerCalibrationOptions(group_size=8)}}
    layout = estimate_stock_budget(decoder, layers=options, max_rows=9)
    expected = {**asdict(layout), "sample_capacity_bytes": 9 * 32 * 4}
    assert report == json.loads(json.dumps(expected))
    assert report["layer_bytes"] == {name: {"float": 2048, "small": 512}}
    assert menu.read_bytes() == raw


def test_cli_estimate_prices_default_block_options(decoder, capsys):
    for flags in (["--all-blocks"], ["--block", "0"]):
        main(["estimate-stock", str(decoder), *flags])
        report = json.loads(capsys.readouterr().out)
        assert len(report["layer_bytes"]) == 7
        assert all(
            set(row) == {"w4a4", "w8a8"} for row in report["layer_bytes"].values()
        )
    with pytest.raises(SystemExit):
        main(["estimate-stock", str(decoder), "--layer", "x", "--layer", "x"])
    assert "distinct" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        '{"w4":[]}',
        '{"a":8}',
        '{"":{}}',
        '{"w4":{"unknown":42}}',
        '{"dup":{},"dup":null}',
        '{"bad":{"bits":NaN}}',
        '{"bad":{"bits":1,"bits":8}}',
        "{}" + " " * (_MENU_BYTES - 1),
    ],
    ids=[
        "empty",
        "array",
        "scalar",
        "label",
        "field",
        "duplicate",
        "nan",
        "nested",
        "size",
    ],
)
def test_invalid_menu_fails_before_model_load(tmp_path, bad):
    menu = tmp_path / "menu.json"
    menu.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError, match="[Pp]recision"):
        _read_menu(menu)


def test_block_choices_are_frozen_on_input_and_independent_on_expansion():
    options = LayerCalibrationOptions(group_size=32)
    menu = {"w4": options, "float": None}
    plan = StockPrecisionPlan(menu, blocks=(2, 0))
    menu.clear()
    config = SimpleNamespace(model_type="gpt2", num_hidden_layers=3)
    choices = plan.expand(config)
    assert list(choices)[0] == "transformer.h.0.attn.c_attn"
    assert list(choices)[-1] == "transformer.h.2.mlp.c_proj"
    assert len(choices) == 8
    assert len({id(item) for item in choices.values()}) == 8
    choices["transformer.h.0.attn.c_attn"].clear()
    assert all(
        row == {"w4": options, "float": None} for row in plan.expand(config).values()
    )
    with pytest.raises(TypeError):
        plan.choices["float"] = options


@pytest.mark.parametrize("choices", [{}, None, {"  ": None}, {False: None}])
def test_block_choices_require_nonempty_named_menus(choices):
    with pytest.raises(ValueError, match="precision choices"):
        StockPrecisionPlan(choices)


def test_block_choices_refuse_invalid_labels_and_bounds():
    with pytest.raises(TypeError, match="LayerCalibrationOptions"):
        StockPrecisionPlan({"misconfigured": 8})
    with pytest.raises(ValueError, match="distinct"):
        StockPrecisionPlan({"full": None}, blocks=(0, 0))
    plan = StockPrecisionPlan({"full": None}, blocks=(2,))
    with pytest.raises(ValueError, match="exceeds"):
        plan.expand(SimpleNamespace(model_type="gpt2", num_hidden_layers=2))


_TARGET = "model.layers.0.mlp.down_proj"


@pytest.fixture
def search_inputs(tmp_path):
    fit, rank, held = [tmp_path / f"{role}.jsonl" for role in ("fit", "rank", "held")]
    fit.write_text("[7, 1, 3, 8, 12, 11]\n[11, 5]\n")
    rank.write_text(
        '{"tokens":[8,1,7,11,33,2,16],"score_mask":[true,true,false,true,true,false,true]}\n'
        "[13]\n[5,18,12]\n"
    )
    held.write_text("[23,12,5,6]\n")
    return dict(
        fit_documents=fit,
        ranking_documents=rank,
        held_out_documents=held,
        context_size=4,
        stride=2,
        layers={
            _TARGET: {
                "four": LayerCalibrationOptions(group_size=8, activation_bits=4),
                "eight": LayerCalibrationOptions(
                    group_size=8, bits=8, activation_bits=8
                ),
            }
        },
        max_model_bytes=10**6,
        workload="budget search",
        max_rows=5,
        max_windows=5,
        search="joint",
    )


def test_pin_search_to_preflight_menu_before_reading_examples(decoder, search_inputs):
    report = inspect_stock_model(
        decoder,
        precision_plan=search_inputs["layers"],
        checkpoint_budget=CheckpointBudget(),
    )
    pin = report["precision"]["checkpoint_counts"]["menu_sha256"]
    outcome = plan_stock_budget(decoder, expected_menu_sha256=pin, **search_inputs)
    assert outcome.report()["menu_sha256"] == outcome.menu_sha256 == pin
    search_inputs["fit_documents"].unlink()
    # Fitting method changes preserve tensor sizes and option names.
    choices = search_inputs["layers"][_TARGET]
    choices["four"] = replace(choices["four"], weight_method="gptq")
    with pytest.raises(ValueError, match="menu SHA-256 differs"):
        plan_stock_budget(decoder, expected_menu_sha256=pin, **search_inputs)
    with pytest.raises(ValueError, match="lowercase precision menu"):
        plan_stock_budget(
            decoder / "missing", expected_menu_sha256="Z" * 64, **search_inputs
        )


@torch.no_grad()
def test_stock_search_matches_independent_masked_logit_comparison(
    decoder, search_inputs
):
    result = plan_stock_budget(decoder, **search_inputs)
    plan = result.plan
    identity = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    assert result.model_sha256 == result.report()["model_sha256"] == identity
    assert "model_sha256" not in replace(result, model_sha256=None).report()
    assert plan.status == "selected" and plan.search_complete
    assert len(plan.trials) == 2
    assert result.streams == {
        "fit": {"documents": 2, "windows": 3, "tokens": 8},
        "ranking": {
            "documents": 3,
            "windows": 5,
            "tokens": 11,
            "scored_windows": 4,
            "targets": 6,
        },
        "held_out": {
            "documents": 1,
            "windows": 1,
            "tokens": 4,
            "scored_windows": 1,
            "targets": 3,
        },
    }
    assert result.sample_capacity_bytes == 5 * 32 * 4
    assert result.replay_capacity_bytes == 4 * 5 * (8 + 9 + 9)

    def compare(dense, packed, rows):
        def predict(model):
            outputs = []
            for tokens, positions in rows:
                ids = torch.tensor([tokens])
                logits = model(
                    ids, use_cache=False, attention_mask=torch.ones_like(ids)
                ).logits
                outputs.append(logits[0, positions].double())
            return torch.cat(outputs)

        reference = predict(dense)
        candidate = predict(packed)
        log_p, log_q = reference.log_softmax(-1), candidate.log_softmax(-1)
        kl = (log_p.exp() * (log_p - log_q)).sum(-1).mean()
        return float(kl), float((reference - candidate).square().mean())

    dense = load_stock_model(decoder)
    rank_rows = [
        ([8, 1, 7, 11], [0, 2]),
        ([7, 11, 33, 2], [1]),
        ([33, 2, 16], [1]),
        ([5, 18, 12], [0, 1]),
    ]
    held_rows = [([23, 12, 5, 6], [0, 1, 2])]
    for report, rows in [
        (plan.ranking_report, rank_rows),
        (plan.held_out_report, held_rows),
    ]:
        kl, mse = compare(dense, plan.model, rows)
        assert report["logits"]["mean_kl_divergence"] == pytest.approx(kl, abs=1e-14)
        assert report["error"]["mean_squared_error"] == pytest.approx(mse, abs=1e-14)
        assert report["output_values"] == sum(len(indices) for _, indices in rows) * 61
    assert plan.ranking_report["logits"]["mean_kl_divergence"] == min(
        t.ranking_score for t in plan.trials
    )


def test_unscored_windows_are_bounded_before_reading_the_next_record(
    decoder, search_inputs
):
    search_inputs["max_windows"] = 1
    search_inputs["ranking_documents"].write_text("[1]\nmalformed\n")
    with pytest.raises(ValueError, match="at least one ranking batch"):
        plan_stock_budget(decoder, **search_inputs)
    search_inputs["ranking_documents"].write_text("[1,2,3]\nmalformed\n")
    result = plan_stock_budget(decoder, **search_inputs)
    assert result.streams["ranking"]["windows"] == 1
    assert result.streams["ranking"]["targets"] == 2
    assert result.streams["fit"]["tokens"] == 4


def test_reject_holdout_without_leaking_selected_tensors(decoder, search_inputs):
    result = plan_stock_budget(decoder, max_held_out_mse=0, **search_inputs)
    assert result.plan.status == "held_out_rejected"
    assert result.plan.model is None and result.plan.projections == {}
    assert result.plan.held_out_report["error"]["max_absolute_error"] > 0


def test_mandatory_checkpoint_bypasses_dense_result_and_measures_file(
    decoder, search_inputs, tmp_path
):
    search_inputs["layers"][_TARGET]["source"] = None
    dense = plan_stock_budget(decoder, **search_inputs).plan
    assert dense.allocation == {_TARGET: "source"} and not dense.projections
    result = plan_stock_budget(decoder, require_checkpoint=True, **search_inputs).plan
    assert result.require_checkpoint and result.max_checkpoint_bytes is None
    assert result.projections and result.status == "selected"
    path = tmp_path / "selected.sqpack"
    save_model_checkpoint(path, result.model)
    assert result.measured_checkpoint_bytes == path.stat().st_size
    assert result.allocations_considered == 2
    repeated = plan_stock_budget(
        decoder, max_checkpoint_bytes=result.measured_checkpoint_bytes, **search_inputs
    ).plan
    assert repeated.require_checkpoint
    assert repeated.allocation == result.allocation
    assert repeated.measured_checkpoint_bytes == result.measured_checkpoint_bytes


def test_checkpoint_requirement_is_strict_boolean(decoder, search_inputs):
    with pytest.raises(TypeError, match="require_checkpoint"):
        plan_stock_budget(decoder, require_checkpoint=1, **search_inputs)


def test_infeasible_tensor_budget_avoids_all_three_files(decoder, search_inputs):
    for key in ("fit_documents", "ranking_documents", "held_out_documents"):
        search_inputs[key].unlink()
    search_inputs["max_model_bytes"] = 0
    result = plan_stock_budget(decoder, **search_inputs)
    assert result.plan.status == "infeasible" and not result.plan.trials
    assert all(not any(stream.values()) for stream in result.streams.values())


@pytest.mark.parametrize("alias", ["direct", "hard", "symbolic"])
def test_shared_fit_and_held_out_files_are_rejected(decoder, search_inputs, alias):
    fit, held = search_inputs["fit_documents"], search_inputs["held_out_documents"]
    held.unlink()
    if alias == "hard":
        held.hardlink_to(fit)
    elif alias == "symbolic":
        held.symlink_to(fit)
    else:
        search_inputs["held_out_documents"] = fit
    with pytest.raises(ValueError, match="fit and held_out require separate"):
        plan_stock_budget(decoder, **search_inputs)


def test_preflight_charges_replay_memories_and_honors_context(decoder, search_inputs):
    budget = 5 * 32 * 4 + 4 * 5 * (8 + 9 + 9)
    with pytest.raises(ValueError, match=f"require {budget} bytes"):
        plan_stock_budget(decoder, max_sample_bytes=budget - 1, **search_inputs)
    assert (
        plan_stock_budget(decoder, max_sample_bytes=budget, **search_inputs).plan.status
        == "selected"
    )
    search_inputs["context_size"] = 33
    with pytest.raises(ValueError, match="model limit"):
        plan_stock_budget(decoder, **search_inputs)


def _search_args(decoder, settings):
    menu = decoder.parent / "menu.json"
    menu.write_text(
        '{"four":{"group_size":8,"activation_bits":4},"eight":{"bits":8,"group_size":8,"activation_bits":8}}'
    )
    return [
        "budget-stock",
        str(decoder),
        str(settings["fit_documents"]),
        str(settings["ranking_documents"]),
        "--menu",
        str(menu),
        "--layer",
        _TARGET,
        "--workload",
        settings["workload"],
        "--held-out",
        str(settings["held_out_documents"]),
        "--context-size",
        "4",
        "--stride",
        "2",
        "--max-rows",
        "5",
        "--max-windows",
        "5",
        "--search",
        "joint",
        "--max-model-bytes",
        str(settings["max_model_bytes"]),
    ]


def test_search_cli_matches_api_and_report_is_detached(decoder, search_inputs, capsys):
    args = _search_args(decoder, search_inputs)
    files = set(decoder.parent.rglob("*"))
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    result = plan_stock_budget(decoder, **search_inputs)
    assert report == json.loads(json.dumps(result.report(), allow_nan=False))
    assert report["workload"] == "budget search"
    assert (
        report["attention_implementation"]
        == load_stock_model(decoder).config._attn_implementation
    )
    assert report["status"] == "selected" and report["search_complete"]
    assert set(decoder.parent.rglob("*")) == files
    result.report()["streams"]["fit"].clear()
    assert result.streams["fit"]["tokens"] == 8


def test_checkpoint_search_cli_spends_one_trial_at_the_exact_publication_limit(
    decoder, search_inputs, tmp_path, capsys
):
    price = inspect_stock_model(
        decoder,
        precision_plan=search_inputs["layers"],
        checkpoint_allocation={_TARGET: "four"},
    )["precision"]["checkpoint"]
    limit = price["checkpoint_bytes"]
    args = _search_args(decoder, search_inputs)
    args[args.index("joint")] = "checkpoint"
    output = tmp_path / "model"
    args += [
        "--max-trials",
        "1",
        "--output",
        str(output),
        "--max-shard-bytes",
        "4096",
        "--max-checkpoint-bytes",
    ]
    assert main([*args, str(limit - 1)]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "checkpoint_infeasible"
    assert all(stream["windows"] == 0 for stream in failed["streams"].values())
    assert (
        failed["allocations_considered"]
        == failed["streams"]["held_out"]["targets"]
        == 0
    )
    assert not output.exists()
    assert main([*args, str(limit)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["search"] == "checkpoint" and result["search_complete"]
    assert result["allocation"] == {_TARGET: "four"}
    assert result["allocations_considered"] == len(result["trials"]) == 1
    saved = inspect_sharded_model_checkpoint(output, max_shard_bytes=4096)
    assert saved["checkpoint_bytes"] == result["measured_checkpoint_bytes"] == limit


def test_cli_refits_only_the_selected_checkpoint(
    decoder, search_inputs, tmp_path, capsys
):
    args = _search_args(decoder, search_inputs)
    first = tmp_path / "original"
    assert main([*args, "--output", str(first)]) == 0
    original = json.loads(capsys.readouterr().out)
    args[args.index("joint")] = "fixed"
    path = tmp_path / "allocation.json"
    path.write_text(json.dumps(original["allocation"]))
    second = tmp_path / "second"
    assert (
        main(
            [
                *args,
                "--allocation",
                str(path),
                "--expect-menu-sha256",
                original["menu_sha256"],
                "--expect-model-sha256",
                original["model_sha256"],
                "--output",
                str(second),
            ]
        )
        == 0
    )
    refit = json.loads(capsys.readouterr().out)
    assert refit["search"] == "fixed"
    assert refit["fixed_allocation"] == original["allocation"]
    assert refit["allocations_considered"] == len(refit["trials"]) == 1
    assert refit["trials"][0] in original["trials"]
    assert refit["ranking_report"] == original["ranking_report"]
    assert refit["held_out_report"] == original["held_out_report"]
    assert second.read_bytes() == first.read_bytes()
    assert refit["checkpoint_sha256"] == original["checkpoint_sha256"]


@pytest.mark.parametrize("flags", [["--allocation", "unknown"], ["--search", "fixed"]])
def test_cli_never_ignores_a_partial_refit_request(
    decoder, search_inputs, capsys, flags
):
    args = _search_args(decoder, search_inputs)
    with pytest.raises(SystemExit):
        main([*args, *flags])
    assert "Use --search fixed and --allocation together" in capsys.readouterr().err


def test_cli_pins_proposed_menu_before_creating_shards(
    decoder, search_inputs, tmp_path, capsys
):
    args = _search_args(decoder, search_inputs)
    menu = args[args.index("--menu") + 1]
    assert (
        main(
            [
                "estimate-stock",
                str(decoder),
                "--menu",
                menu,
                "--layer",
                _TARGET,
                "--with-source",
                "--checkpoint-prices",
            ]
        )
        == 0
    )
    rows = json.loads(capsys.readouterr().out)
    pin = rows["checkpoint_counts"]["menu_sha256"]
    source = rows["source"]["model_sha256"]
    path = tmp_path / "pinned"
    command = [
        *args,
        "--output",
        str(path),
        "--max-shard-bytes",
        "8192",
        "--expect-model-sha256",
        source,
        "--expect-menu-sha256",
        pin,
    ]
    wrong = command.copy()
    wrong[wrong.index(_TARGET)] = "model.layers.0.mlp.gate_proj"
    with pytest.raises(SystemExit) as error:
        main(wrong)
    output = capsys.readouterr()
    assert error.value.code == 2 and not output.out and not path.exists()
    assert "menu SHA-256 differs" in output.err
    assert main(command) == 0
    accepted = json.loads(capsys.readouterr().out)
    assert accepted["menu_sha256"] == pin and accepted["model_sha256"] == source
    assert accepted["checkpoint"]["published"] and path.is_dir()


@pytest.mark.parametrize(
    ("flags", "status"),
    [
        (["--max-model-bytes", "0"], "infeasible"),
        (["--max-checkpoint-bytes", "1"], "checkpoint_infeasible"),
        (["--max-checkpoint-bytes", "1", "--max-trials", "1"], "search_exhausted"),
        (["--max-held-out-mse", "0"], "held_out_rejected"),
    ],
)
def test_search_cli_distinguishes_resource_and_quality_limits(
    decoder, search_inputs, capsys, flags, status
):
    args = _search_args(decoder, search_inputs)
    assert main(args + flags) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == status
    source = inspect_stock_model(decoder, verify_weights=True)
    assert report["model_sha256"] == source["model_sha256"]
    if status != "held_out_rejected":
        assert report["streams"]["held_out"]["windows"] == 0
    else:
        assert report["max_held_out_mse"] == 0.0
        assert report["held_out_report"]["error"]["mean_squared_error"] > 0


@torch.no_grad()
def test_output_publishes_the_ranked_model_with_exact_checkpoint_size(
    decoder, search_inputs, tmp_path, capsys
):
    path = tmp_path / "winner.sqpack"
    args = _search_args(decoder, search_inputs)
    assert main(args + ["--output", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    expected = plan_stock_budget(decoder, require_checkpoint=True, **search_inputs).plan
    assert expected.allocation == report["allocation"]
    assert report["checkpoint"] == {"format": "single", "published": True}
    assert report["checkpoint_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert report["measured_checkpoint_bytes"] == path.stat().st_size
    assert path.stat().st_size == expected.measured_checkpoint_bytes
    restored = load_model_checkpoint(path, load_stock_model(decoder))
    tokens = torch.tensor([[42, 17, 0, 4]])
    assert torch.equal(restored(tokens).logits, expected.model(tokens).logits)

    previous = path.read_bytes()
    with pytest.raises(SystemExit) as failure:
        main(args + ["--output", str(path)])
    assert failure.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert path.read_bytes() == previous


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-held-out-mse", "0"],
        ["--max-model-bytes", "1"],
        ["--max-checkpoint-bytes", "1"],
    ],
)
def test_output_gate_failure_creates_no_file_or_staging_artifact(
    decoder, search_inputs, tmp_path, capsys, flags
):
    args = _search_args(decoder, search_inputs)
    before = set(tmp_path.iterdir())
    assert main(args + ["--output", str(tmp_path / "rejected.sqpack"), *flags]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["checkpoint"] == {"format": "single", "published": False}
    assert "checkpoint_sha256" not in report
    assert set(tmp_path.iterdir()) == before


def test_output_rejects_broken_symlink_before_reading_any_inputs(tmp_path, capsys):
    output = tmp_path / "dangling-link"
    output.symlink_to(tmp_path / "missing")
    with pytest.raises(SystemExit):
        main(
            [
                "budget-stock",
                "unknown",
                "fit",
                "rank",
                "--all-blocks",
                "--workload",
                "x",
                "--context-size",
                "4",
                "--max-model-bytes",
                "8000",
                "--output",
                str(output),
            ]
        )
    assert "already exists" in capsys.readouterr().err
    assert output.is_symlink()


def test_sharded_output_preserves_the_budgeted_checkpoint_stream(
    decoder, search_inputs, tmp_path, capsys
):
    args = _search_args(decoder, search_inputs)
    single = tmp_path / "single"
    assert main(args + ["--output", str(single)]) == 0
    first = json.loads(capsys.readouterr().out)
    size = first["measured_checkpoint_bytes"]
    directory = tmp_path / "shards"
    flags = [
        "--output",
        str(directory),
        "--max-shard-bytes",
        "977",
        "--max-checkpoint-bytes",
        str(size),
    ]
    assert main(args + flags) == 0
    sharded = json.loads(capsys.readouterr().out)
    assert sharded["allocation"] == first["allocation"]
    assert sharded["checkpoint"] == {"format": "sharded", "published": True}
    index = inspect_sharded_model_checkpoint(directory, max_shard_bytes=977)
    assert index["sha256"] == sharded["checkpoint_sha256"] == first["checkpoint_sha256"]
    assert index["checkpoint_bytes"] == size
    assert index["directory_file_bytes"] == size + index["index_bytes"] > size
    parts = [directory / entry["name"] for entry in index["shards"]]
    assert len(parts) > 1
    assert all(path.stat().st_size <= 977 for path in parts)
    assert b"".join(path.read_bytes() for path in parts) == single.read_bytes()
    with pytest.raises(SystemExit):
        main(args + flags)
    assert "already exists" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--max-shard-bytes", "128"], "requires --output"),
        (["--max-shard-bytes", "0", "--output", "unused"], "positive integer"),
    ],
)
def test_invalid_shard_requests_fail_before_model_load(flags, message, capsys):
    with pytest.raises(SystemExit):
        main(
            [
                "budget-stock",
                "unknown",
                "fit",
                "rank",
                "--all-blocks",
                "--workload",
                "x",
                "--context-size",
                "4",
                "--max-model-bytes",
                "8000",
                *flags,
            ]
        )
    assert message in capsys.readouterr().err


def test_profiled_precision_menu_validates_once_for_multiple_residual_widths(
    decoder, search_inputs, monkeypatch
):
    import slatequant.profile_selection as selection

    profiles = profile_stock_inputs(
        decoder, search_inputs["fit_documents"], context_size=3
    )
    counts = {"four": 2, "eight": 5}
    menu = {
        label: replace(option, keep=counts[label])
        for label, option in search_inputs["layers"][_TARGET].items()
    }
    search_inputs["layers"] = {_TARGET: menu}
    calls = []
    original = selection._profile_order

    def once(binding, *args):
        calls.append(binding.name)
        return original(binding, *args)

    monkeypatch.setattr(selection, "_profile_order", once)
    result = plan_stock_budget(
        decoder, **search_inputs, input_profiles=profiles, profile_metric="weighted-rms"
    )
    assert calls == [_TARGET]
    assert result.plan.status == "selected"
    report = result.report()
    assert report["input_profiles"]["metric"] == "weighted-rms"
    assert list(report["input_profiles"]["layers"]) == [_TARGET]
    report["input_profiles"]["layers"].clear()
    assert result.profile_info["layers"][_TARGET]["rows"] == 8
    model = load_stock_model(decoder)
    fixed = {}
    for label, option in menu.items():
        columns = rank_profile_columns(
            model, {_TARGET: profiles[_TARGET]}, option.keep, metric="weighted-rms"
        )
        fixed[label] = replace(option, keep=0, residual_columns=columns[_TARGET])
    manual = plan_stock_budget(decoder, **{**search_inputs, "layers": {_TARGET: fixed}})
    assert manual.plan.report() == result.plan.report()
    assert manual.menu_sha256 != result.menu_sha256
    proposed = inspect_stock_model(
        decoder, precision_plan=search_inputs["layers"], checkpoint_prices=True
    )
    assert (
        result.menu_sha256 == proposed["precision"]["checkpoint_counts"]["menu_sha256"]
    )
    selected = result.plan.allocation[_TARGET]
    assert result.plan.projections[_TARGET].residual_columns.tolist() == list(
        fixed[selected].residual_columns
    )
    assert {name: option.keep for name, option in menu.items()} == counts


def test_profile_price_keeps_dense_and_explicit_choices_unchanged(
    decoder, search_inputs
):
    profile = profile_stock_inputs(
        decoder, search_inputs["fit_documents"], context_size=4, layers=[_TARGET]
    )
    choices = {
        _TARGET: {
            "dense": None,
            "auto": LayerCalibrationOptions(keep_fraction=0.125),
            "fixed": LayerCalibrationOptions(residual_columns=(0, 1, 2, 3)),
        }
    }
    price = estimate_stock_budget(decoder, layers=choices, input_profiles=profile)
    assert price == estimate_stock_budget(decoder, layers=choices)
    row = price.layer_bytes[_TARGET]
    assert row["auto"] == row["fixed"]
    assert row["dense"] == 32 * 16 * 4
    with pytest.raises(ValueError, match="automatically selected"):
        estimate_stock_budget(
            decoder, layers={_TARGET: {"dense": None}}, input_profiles=profile
        )


def test_estimate_and_search_use_same_profile_menu(
    decoder, search_inputs, tmp_path, capsys
):
    stats = profile_stock_inputs(
        decoder, search_inputs["fit_documents"], layers=[_TARGET], context_size=5
    )
    path = tmp_path / "profile"
    save_input_profiles(path, stats)
    args = _search_args(decoder, search_inputs)
    menu = decoder.parent / "menu.json"
    menu.write_text(
        '{"four":{"group_size":8,"keep_fraction":0.125},"eight":{"bits":8,"keep":2,"group_size":8}}'
    )
    selection = ["--input-profile", str(path), "--profile-metric", "weighted-rms"]
    main(
        [
            "estimate-stock",
            str(decoder),
            "--layer",
            _TARGET,
            "--menu",
            str(menu),
            "--with-source",
            *selection,
        ]
    )
    estimate = json.loads(capsys.readouterr().out)
    destination = tmp_path / "selected"
    main([*args, *selection, "--output", str(destination)])
    chosen = json.loads(capsys.readouterr().out)
    assert estimate["source"]["payload_verified"] is True
    assert estimate["source"]["model_sha256"] == chosen["model_sha256"]
    assert estimate["source"]["input_profiles"] == chosen["input_profiles"]
    assert chosen["input_profiles"]["layers"][_TARGET]["calls"] == 3
    assert chosen["minimum_model_bytes"] == estimate["minimum_model_bytes"]
    assert chosen["measured_model_bytes"] == (
        chosen["fixed_model_bytes"]
        + estimate["layer_bytes"][_TARGET][chosen["allocation"][_TARGET]]
    )
    model = load_stock_model(decoder)
    expected = rank_profile_columns(
        model,
        stats,
        {"four": 4, "eight": 2}[chosen["allocation"][_TARGET]],
        metric="weighted-rms",
    )
    packed = load_model_checkpoint(destination, model)
    assert packed.get_submodule(_TARGET).residual_columns.tolist() == list(
        expected[_TARGET]
    )
    assert load_stock_model(decoder).get_submodule(_TARGET).weight.shape == (16, 32)


def test_profiled_budget_rejects_corruption_before_output(
    decoder, search_inputs, tmp_path, capsys
):
    profile = tmp_path / "invalid"
    profile.write_bytes(b"invalid")
    output = tmp_path / "budget"
    with pytest.raises(SystemExit):
        main(
            [
                *_search_args(decoder, search_inputs),
                "--input-profile",
                str(profile),
                "--output",
                str(output),
            ]
        )
    assert "input profile" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("metric", "search"), [("mse", "pareto"), ("logit_kl", "joint")]
)
def test_imported_planner_shares_only_weights_and_matches_fully_isolated_passes(
    decoder, search_inputs, tmp_path, monkeypatch, metric, search
):
    import slatequant.stock_budget as stock
    from slatequant._model_copy import _copy_model

    search_inputs.update(ranking_metric=metric, search=search, require_checkpoint=True)
    with monkeypatch.context() as baseline:
        baseline.setattr(stock, "_stock_prefix", _copy_model)
        isolated = stock.plan_stock_budget(decoder, **search_inputs)
    baseline_file = tmp_path / "isolated"
    save_model_checkpoint(baseline_file, isolated.plan.model)
    counts = []
    clone = stock._stock_prefix

    def checked(model):
        candidate = clone(model)
        assert not (
            {id(m) for m in model.modules()} & {id(m) for m in candidate.modules()}
        )
        for get in ("named_parameters", "named_buffers"):
            original = dict(getattr(model, get)())
            current = dict(getattr(candidate, get)())
            assert current.keys() == original.keys()
            assert all(value is original[name] for name, value in current.items())
        counts.append(1)
        return candidate

    monkeypatch.setattr(stock, "_stock_prefix", checked)
    result = stock.plan_stock_budget(decoder, **search_inputs)
    assert len(counts) >= 10
    assert result.report() == isolated.report()
    target = tmp_path / "owned"
    save_model_checkpoint(target, result.plan.model)
    assert target.read_bytes() == baseline_file.read_bytes()
    model = result.plan.model
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert model.get_submodule(_TARGET) is not result.plan.projections[_TARGET]
    with torch.no_grad():
        model.get_input_embeddings().weight.zero_()
    assert isolated.plan.model.get_input_embeddings().weight.count_nonzero() > 0
    assert load_stock_model(decoder).get_input_embeddings().weight.count_nonzero() > 0


@pytest.fixture
def split_search(search_inputs, tmp_path):
    raw = tmp_path / "all.jsonl"
    raw.write_bytes(b"[1,2]\n[12,2]\n[59,2]\n[0,2]\n[1,2]\n")
    folder = tmp_path / "split"
    report = split_token_documents(
        raw, folder, split=TokenSplit(seed=23313), vocabulary_size=61
    )
    args = {
        key: value
        for key, value in search_inputs.items()
        if not key.endswith("_documents")
    }
    return folder, report, args


def test_verified_search_matches_explicit_partition_files(decoder, split_search):
    folder, split, args = split_search
    reference = plan_stock_budget(
        decoder,
        folder / "fit.jsonl",
        folder / "ranking.jsonl",
        held_out_documents=folder / "heldout.jsonl",
        **args,
    )
    pinned = plan_stock_budget(
        decoder, token_split=folder, expected_split_sha256=split.sha256, **args
    )
    result = pinned.report()
    assert result.pop("token_split_sha256") == split.sha256
    assert result == reference.report()
    assert result["streams"]["held_out"]["targets"] == 1
    assert result["streams"]["fit"]["documents"] == 3


def test_search_verifies_even_the_unobserved_tail(decoder, split_search):
    folder, _, args = split_search
    path = folder / "fit.jsonl"
    path.write_bytes(path.read_bytes()[:-6] + b"[3,2]\n")
    args["max_windows"] = 1
    with pytest.raises(ValueError, match="bytes or counts"):
        plan_stock_budget(decoder, token_split=folder, **args)


def test_search_requires_three_way_inputs_and_matching_identity(decoder, split_search):
    folder, _, args = split_search
    binary = folder.parent / "no-ranking"
    split_token_documents(
        folder.parent / "all.jsonl",
        binary,
        split=TokenSplit(fit=9, ranking=0, seed=23313),
    )
    for options, message in [
        ({"token_split": binary}, "ranking partition"),
        ({"token_split": folder, "expected_split_sha256": "0" * 64}, "Manifest SHA"),
        ({"token_split": folder, "max_split_bytes": 10}, "combined"),
        ({"token_split": folder, "ranking_documents": "other"}, "cannot be combined"),
        ({"expected_split_sha256": "1" * 64}, "requires a token split"),
        ({"ranking_documents": "other"}, "fit and ranking"),
    ]:
        with pytest.raises(ValueError, match=message):
            plan_stock_budget(decoder, **args, **options)


def _split_args(decoder, folder):
    return [
        "budget-stock",
        str(decoder),
        "--token-split",
        str(folder),
        "--layer",
        _TARGET,
        "--workload",
        "verified-search",
        "--context-size",
        "4",
        "--search",
        "joint",
        "--max-model-bytes",
        "1000000",
    ]


def test_split_search_cli_checks_all_roles_before_export(decoder, split_search, capsys):
    folder, split, _ = split_search
    out = folder.parent / "selected.sqpack"
    args = _split_args(decoder, folder)
    assert (
        main([*args, "--expect-split-sha256", split.sha256, "--output", str(out)]) == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["token_split_sha256"] == split.sha256
    assert report["streams"]["fit"]["documents"] == 3
    assert report["streams"]["ranking"]["targets"] == 1
    assert report["streams"]["held_out"]["targets"] == 1
    assert report["checkpoint"]["published"]
    assert report["measured_checkpoint_bytes"] == out.stat().st_size


@pytest.mark.parametrize(
    ("flags", "error"),
    [
        (["--held-out", "other.jsonl"], "cannot be combined"),
        (["--expect-split-sha256", "b" * 64], "Manifest SHA"),
        (["--max-split-bytes", "3"], "combined"),
    ],
)
def test_invalid_split_does_not_publish(decoder, split_search, capsys, flags, error):
    folder, _, _ = split_search
    out = folder.parent / "selected.sqpack"
    with pytest.raises(SystemExit) as failure:
        main([*_split_args(decoder, folder), "--output", str(out), *flags])
    assert failure.value.code == 2
    assert error in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("mode", ["pack", "search"])
def test_verified_profile_requires_same_manifest_during_model_selection(
    decoder, split_search, tmp_path, mode
):
    folder, split, args = split_search
    profiles = profile_stock_inputs(
        decoder,
        token_split=folder,
        layers=[_TARGET],
        context_size=2,
        start_window=1,
        max_windows=3,
    )
    options = LayerCalibrationOptions(group_size=8, keep=2)

    def run(parts, destination, **pins):
        opts = dict(input_profiles=profiles, token_split=parts, **pins)
        if mode == "pack":
            return pack_stock_checkpoint(
                decoder,
                destination=destination,
                context_size=4,
                layers={_TARGET: options},
                **opts,
            )
        search = args | {"layers": {_TARGET: {"low": options, "full": None}}}
        return plan_stock_budget(decoder, **search, **opts).report()

    report = run(folder, tmp_path / "selected")
    assert report["token_split_sha256"] == split.sha256
    origin = profiles[_TARGET].origin
    info = report["input_profiles"]
    for key, value in origin.as_dict().items():
        assert info[key] == value
    assert (
        info["context_size"] == 2
        and report["token_split_sha256"] == info["token_split_sha256"]
    )
    # Whitespace changes the source identity even when all partition records agree.
    raw = folder.parent / "all.jsonl"
    raw.write_bytes(b"\n" + raw.read_bytes())
    other = tmp_path / "other"
    new_split = split_token_documents(raw, other, split=split.split, vocabulary_size=61)
    assert new_split.outputs == split.outputs and new_split.sha256 != split.sha256
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="Manifest SHA"):
        run(other, failed)
    with pytest.raises(ValueError, match="profile and requested"):
        run(other, failed, expected_split_sha256=new_split.sha256)
    assert not failed.exists()


@pytest.mark.parametrize("operation", [estimate_stock_budget, plan_stock_budget])
def test_estimate_and_search_check_source_before_pricing_a_profile(
    decoder, search_inputs, operation
):
    pin = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    profile = profile_stock_inputs(
        decoder, search_inputs["fit_documents"], layers=[_TARGET], context_size=4
    )
    scope = ProfileOrigin("e" * 64, 4, ((0, 3),), pin)
    observed = {_TARGET: replace(profile[_TARGET], origin=scope)}
    menu = {_TARGET: {"four": LayerCalibrationOptions(group_size=8, keep=2)}}
    params = search_inputs.copy() if operation is plan_stock_budget else {}
    params.update(layers=menu)
    operation(decoder, input_profiles=observed, expected_model_sha256=pin, **params)
    with pytest.raises(ValueError, match="profile and requested model"):
        operation(
            decoder, input_profiles=observed, expected_model_sha256="0" * 64, **params
        )
    if operation is plan_stock_budget:
        search_inputs["fit_documents"].unlink()
    config = decoder / "config.json"
    data = json.loads(config.read_bytes())
    data["rms_norm_eps"] = 0.01
    config.write_text(json.dumps(data), encoding="utf-8")
    for safety in ({"input_profiles": observed}, {"expected_model_sha256": pin}):
        with pytest.raises(ValueError, match="Stock model SHA-256"):
            operation(decoder, **safety, **params)


def test_decoder_inventory_prices_menus_without_touching_tensor_values(
    decoder, monkeypatch
):
    from slatequant import stock_import

    plan = StockPrecisionPlan(
        {"full": None, "small": LayerCalibrationOptions(group_size=8, keep=2)}
    )
    expected = estimate_stock_budget(decoder, layers=plan, max_rows=9).report()

    def unexpected(*args, **kwargs):
        pytest.fail("Unverified geometry scan read weight payloads")

    monkeypatch.setattr(stock_import, "_stream_tensor", unexpected)
    with torch.inference_mode():
        overview = inspect_stock_model(decoder, precision_plan=plan, max_rows=9)
    assert overview["payload_verified"] is False
    assert "model_sha256" not in overview
    assert overview["precision"] == expected
    assert overview["template"]["registered_bytes"] == expected["original_model_bytes"]
    assert "precision" not in inspect_stock_model(decoder)
    with pytest.raises(ValueError, match="Sample capacity"):
        inspect_stock_model("missing", precision_plan=plan, max_rows=0)


def test_inventory_verifies_and_prices_the_same_source_in_one_pass(
    decoder, monkeypatch
):
    from slatequant import stock_import

    choices = {_TARGET: {"dense": None, "wide": LayerCalibrationOptions(bits=8)}}
    expected = estimate_stock_budget(decoder, layers=choices).report()
    pin = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    seen = []
    original = stock_import._stream_tensor

    def observe(stream, tensor, target, scratch, checksum):
        seen.append(tensor.name)
        assert target is None and checksum
        return original(stream, tensor, target, scratch, checksum)

    monkeypatch.setattr(stock_import, "_stream_tensor", observe)
    report = inspect_stock_model(
        decoder, precision_plan=choices, details=True, expected_model_sha256=pin
    )
    assert report["model_sha256"] == pin
    assert report["payload_verified"] is True
    assert len(set(seen)) == len(seen) == report["safetensors"]["tensor_count"]
    assert report["precision"] == expected
    with pytest.raises(ValueError, match="SHA-256"):
        inspect_stock_model(
            decoder, precision_plan=choices, expected_model_sha256="0" * 64
        )


def test_estimate_command_distinguishes_inventory_and_verified_source(decoder, capsys):
    args = ["estimate-stock", str(decoder), "--all-blocks", "--max-rows", "11"]
    assert main(args) == 0
    ordinary = json.loads(capsys.readouterr().out)
    assert main([*args, "--headers-only"]) == 0
    header = json.loads(capsys.readouterr().out)
    source = header.pop("source")
    assert source == inspect_stock_model(decoder)
    assert not source["payload_verified"]
    assert "model_sha256" not in source
    verified = inspect_stock_model(decoder, verify_weights=True)
    assert (
        main(
            [*args, "--with-source", "--expect-model-sha256", verified["model_sha256"]]
        )
        == 0
    )
    checked = json.loads(capsys.readouterr().out)
    assert checked.pop("source") == verified
    assert ordinary == header == checked


@pytest.mark.parametrize(
    "flags,message",
    [
        (["--headers-only", "--with-source"], "not allowed"),
        (["--headers-only", "--expect-model-sha256", "0" * 64], "cannot verify"),
        (
            ["--headers-only", "--input-profile", "missing"],
            "cannot use --input-profile",
        ),
        (["--headers-only", "--max-profile-bytes", "64"], "require --input-profile"),
        (["--with-source", "--expect-model-sha256", "0" * 64], "does not match"),
    ],
)
def test_inventory_pricing_requires_consistent_verification_choices(
    decoder, capsys, flags, message
):
    with pytest.raises(SystemExit) as error:
        main(["estimate-stock", str(decoder), "--all-blocks", *flags])
    output = capsys.readouterr()
    assert error.value.code == 2 and output.out == ""
    assert message in output.err


@pytest.mark.parametrize("nested", ["direct", "parent_link", "split_link"])
def test_budget_publication_leaves_all_input_directories_untouched(
    decoder, search_inputs, tmp_path, nested, capsys
):
    args = _search_args(decoder, search_inputs)
    parent = decoder
    if nested == "parent_link":
        parent = tmp_path / "linked-parent"
        parent.symlink_to(decoder, target_is_directory=True)
    elif nested == "split_link":
        parent = tmp_path / "split"
        parent.mkdir()
        alias = tmp_path / "linked-input"
        alias.symlink_to(parent, target_is_directory=True)
        args.extend(["--token-split", str(alias)])
    output = parent / "reserved"
    with pytest.raises(SystemExit):
        main([*args, "--output", str(output)])
    assert "outside input directories" in capsys.readouterr().err
    assert not output.exists()
