"""Inspect decoder sensitivity on local weight files and separate ranking data."""

import json
from copy import deepcopy

import pytest
import torch

from quik import (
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
    from quik import TokenSplit, split_token_documents

    (archive, config, combined), options = _inputs(tmp_path)
    combined.write_bytes(b"".join(f"[{n},2,1]\n".encode() for n in range(37)))
    folder = tmp_path / "split"
    split = split_token_documents(
        combined, folder, split=TokenSplit(fit=2, ranking=1, seed=7), vocabulary_size=37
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
    from quik import TokenSplit, split_token_documents

    (archive, config, combined), options = _inputs(tmp_path)
    combined.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    folder = tmp_path / "split"
    split = split_token_documents(
        combined, folder, split=TokenSplit(fit=9, ranking=0, seed=7), vocabulary_size=37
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
    from quik.cli import main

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
    from quik import inspect_model_checkpoint, load_model_checkpoint, load_stock_model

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
