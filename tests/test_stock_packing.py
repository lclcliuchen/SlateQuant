"""Exercise the complete local model path from Safetensors to CLI inference."""

import json
import math
from copy import deepcopy
from hashlib import sha256

import pytest
import torch

from slatequant import (
    LayerCalibrationOptions,
    PackedProjection,
    StockBlockPlan,
    StockPrecisionPlan,
    TokenSplit,
    calibrate_model_progressively,
    estimate_stock_budget,
    inspect_model_checkpoint,
    inspect_sharded_model_checkpoint,
    inspect_stock_model,
    iter_cached_scores,
    load_model_checkpoint,
    load_stock_model,
    pack_stock_checkpoint,
    profile_stock_inputs,
    rank_profile_columns,
    save_model_checkpoint,
    smooth_stock_model,
    split_token_documents,
    stock_smoothing_groups,
)
from slatequant.cli import main

_FAMILIES = {
    "gpt2": ("transformer.h.0.attn.c_attn", "scale_attn_weights", False),
    "llama": ("model.layers.0.self_attn.q_proj", "rms_norm_eps", 0.2),
    "opt": ("model.decoder.layers.0.self_attn.q_proj", "activation_function", "gelu"),
    "falcon": (
        "transformer.h.0.self_attention.query_key_value",
        "layer_norm_epsilon",
        0.2,
    ),
    "mistral": ("model.layers.0.self_attn.k_proj", "sliding_window", 3),
}


def _dense(family, *, depth=1):
    tr = pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    common = dict(
        vocab_size=37,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
    )
    torch.manual_seed(1294)
    if family == "gpt2":
        return tr.GPT2LMHeadModel(
            tr.GPT2Config(n_embd=16, n_layer=depth, n_head=2, n_positions=24, **common)
        ).eval()
    common.update(
        hidden_size=16,
        num_hidden_layers=depth,
        num_attention_heads=2,
        max_position_embeddings=24,
    )
    if family == "opt":
        return tr.OPTForCausalLM(tr.OPTConfig(ffn_dim=32, **common)).eval()
    if family == "falcon":
        return tr.FalconForCausalLM(
            tr.FalconConfig(multi_query=True, num_kv_heads=1, **common)
        ).eval()
    common.update(num_key_value_heads=1, intermediate_size=32)
    if family == "llama":
        return tr.LlamaForCausalLM(tr.LlamaConfig(**common)).eval()
    return tr.MistralForCausalLM(tr.MistralConfig(sliding_window=8, **common)).eval()


def _source(root, family, *, split=False, depth=1):
    model = _dense(family, depth=depth)
    directory, documents = root / "source", root / "fit.jsonl"
    model.save_pretrained(
        directory, safe_serialization=True, max_shard_size=2048 if split else "1GB"
    )
    documents.write_text(
        '[]\n[3,1,4,1,5,9]\n{"tokens":[2,6,5],"score_mask":[false,true,true]}\n',
        encoding="utf-8",
    )
    return model, directory, documents


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_stock_budget_prices_match_real_single_and_sharded_models(tmp_path, family):
    model, source, documents = _source(
        tmp_path, family, depth=2, split=family in ("llama", "opt")
    )
    documents.unlink()
    options = LayerCalibrationOptions(group_size=8, keep=1)
    plan = StockPrecisionPlan({"packed": options, "dense": None}, blocks=(1,))
    result = estimate_stock_budget(source, layers=plan, max_rows=19)
    assert result.maximum_model_bytes == result.original_model_bytes
    assert result.minimum_model_bytes < result.original_model_bytes
    assert len(result.fit_round_bytes) == 1
    assert result.fit_round_bytes[0] == result.sample_capacity_bytes
    bindings = StockBlockPlan(options, blocks=(1,)).groups(model.config)[0]
    assert set(bindings) == set(result.layer_bytes)
    for name in bindings:
        layer = model.get_submodule(name)
        packed = PackedProjection.from_linear(
            layer, group_size=8, residual_columns=(0,)
        )
        assert result.layer_bytes[name] == {
            "dense": sum(tensor.nbytes for tensor in layer.parameters()),
            "packed": sum(tensor.nbytes for tensor in packed.buffers()),
        }
    explicit = estimate_stock_budget(
        source, layers=plan.expand(model.config), max_rows=19
    )
    assert explicit == result
    with pytest.raises(ValueError, match="backbone layers"):
        estimate_stock_budget(source, layers={"lm_head": {"dense": None}})


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_stock_files_to_calibrated_checkpoint_and_paired_score(
    tmp_path, capsys, family
):
    sharded = family in ("llama", "falcon")
    source, directory, calibration = _source(tmp_path, family, split=sharded)
    name, key, changed = _FAMILIES[family]
    output = tmp_path / "packed"
    score = tmp_path / "heldout.jsonl"
    score.write_text("[5,8,13,21,34]\n")
    main(
        [
            "pack-stock",
            str(directory),
            str(calibration),
            str(output),
            "--layer",
            name,
            "--context-size",
            "4",
            "--max-rows",
            "7",
            "--group-size",
            "8",
            "--keep",
            "1",
            "--residual-selection",
            "activation-peak",
            "--activation-mode",
            "affine",
            "--activation-bits",
            "4",
            "--seed",
            "17",
            *(["--max-shard-bytes", "1024"] if sharded else []),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["model_type"] == family
    assert report["attention_implementation"] == source.config._attn_implementation
    assert report["calibration"] == dict(
        windows=3, tokens=9, documents=2, seed=17, context_size=4
    )
    assert report["layers"][name]["observed_rows"] == 9
    assert report["layers"][name]["sampled_rows"] == 7
    assert report["storage"]["sample_capacity_bytes"] == 4 * 16 * (7 + 1)
    assert output.is_dir() == sharded
    identity = (
        inspect_sharded_model_checkpoint(output)["sha256"]
        if sharded
        else sha256(output.read_bytes()).hexdigest()
    )
    assert report["checkpoint_sha256"] == identity
    original = inspect_stock_model(directory, verify_weights=True)
    assert report["model_sha256"] == original["model_sha256"]
    archive = inspect_model_checkpoint(
        output, details=True, expected_checkpoint_sha256=identity
    )
    signature = archive["layout"]["architecture"]
    assert (
        signature["name"] == family
        and signature["vocab_size"] == source.config.vocab_size
    )
    assert archive["layout"]["projections"][0]["name"] == name
    restored = load_model_checkpoint(
        output, source, expected_checkpoint_sha256=identity
    )
    assert isinstance(restored.get_submodule(name), PackedProjection)
    assert (
        restored.get_input_embeddings().weight
        is restored.get_output_embeddings().weight
    )
    args = [str(output), str(directory / "config.json"), str(score)]
    main(
        [
            "score-stock",
            *args,
            "--reference",
            str(directory),
            "--workload",
            "held-out",
            "--context-size",
            "5",
        ]
    )
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["checkpoint_sha256"] == identity
    assert metrics["reference_sha256"] == report["model_sha256"]
    assert metrics["scored_tokens"] == 4
    assert metrics["attention_implementation"] == report["attention_implementation"]
    tokens = torch.tensor([[5, 8, 13, 21, 34]])
    main(
        [
            "score-stock",
            *args,
            "--reference",
            str(directory),
            "--workload",
            "held-out",
            "--context-size",
            "5",
            "--max-logit-bytes",
            "120",
        ]
    )
    tiled = json.loads(capsys.readouterr().out)
    assert tiled["logit_blocks"] == {
        "max_logit_bytes": 120,
        "peak_logit_bytes": 120,
        "projected_rows": 8,
        "head_blocks": 32,
    }
    assert (
        tiled["comparison"]["top1_agreement_count"]
        == metrics["comparison"]["top1_agreement_count"]
    )
    with torch.no_grad():
        for label, model in [("dense", source), ("packed", restored)]:
            logits = model(tokens, use_cache=False).logits[0, :-1].double()
            expected = torch.nn.functional.cross_entropy(
                logits, tokens[0, 1:], reduction="sum"
            )
            assert metrics[label]["negative_log_likelihood"] == pytest.approx(
                expected.item(), abs=1e-6
            )
            assert metrics[label]["perplexity"] == pytest.approx(
                math.exp(expected.item() / 4)
            )
            assert tiled[label]["negative_log_likelihood"] == pytest.approx(
                expected.item(), abs=1e-6
            )
            assert tiled[label]["top1_correct"] == int(
                (logits.argmax(dim=1) == tokens[0, 1:]).sum()
            )
    bad_template = deepcopy(source)
    setattr(bad_template.config, key, changed)
    with pytest.raises(ValueError, match="architecture metadata"):
        load_model_checkpoint(output, bad_template)


def test_pack_stock_limits_consumption_and_reproduces_file_bytes(tmp_path):
    _, directory, docs = _source(tmp_path, "gpt2")
    docs.write_text("[7,8,9,10,11,12,13]\ninvalid second record\n")
    args = dict(
        context_size=4,
        max_windows=2,
        max_rows=3,
        seed=31,
        layers={
            "transformer.h.0.attn.c_attn": LayerCalibrationOptions(
                group_size=8, weight_method="gptq"
            ),
            "transformer.h.0.mlp.c_fc": LayerCalibrationOptions(group_size=8, bits=8),
        },
    )
    paths = [tmp_path / "first.qmc", tmp_path / "second.qmc"]
    reports = [pack_stock_checkpoint(directory, docs, path, **args) for path in paths]
    assert reports[0] == reports[1]
    assert reports[0]["calibration"]["windows"] == 2
    assert reports[0]["calibration"]["tokens"] == 7
    assert paths[0].read_bytes() == paths[1].read_bytes()
    with pytest.raises(ValueError, match="line 2"):
        pack_stock_checkpoint(
            directory, docs, tmp_path / "bad", **(args | {"max_windows": 3})
        )
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "limit,reason",
    [
        ({"max_sample_bytes": 3}, "samples require"),
        ({"max_tensor_bytes": 1}, "byte"),
        ({"max_template_bytes": 1}, "template"),
        ({"context_size": 99}, "exceeds"),
        ({"max_rows": False}, "integer"),
        ({"max_windows": 0}, "positive"),
        ({"max_shard_bytes": -1}, "positive"),
    ],
)
def test_reject_bad_limits_before_publication(tmp_path, limit, reason):
    _, source, docs = _source(tmp_path, "gpt2")
    output = tmp_path / "new"
    with pytest.raises((ValueError, TypeError), match=reason):
        pack_stock_checkpoint(
            source,
            docs,
            output,
            layers={_FAMILIES["gpt2"][0]: LayerCalibrationOptions(group_size=8)},
            **({"context_size": 8} | limit),
        )
    assert not output.exists()


def test_stock_cli_never_replaces_input_and_rejects_duplicate_layer(tmp_path, capsys):
    _, source, docs = _source(tmp_path, "gpt2")
    old = docs.read_bytes()
    term = ["--context-size", "4", "--layer", _FAMILIES["gpt2"][0]]
    for extras in ([], term[-2:]):
        with pytest.raises(SystemExit) as exit_status:
            main(["pack-stock", str(source), str(docs), str(docs), *term, *extras])
        assert exit_status.value.code == 2
        assert capsys.readouterr().out == ""
        assert docs.read_bytes() == old


def test_file_publication_loses_a_creation_race_without_overwriting(
    tmp_path, monkeypatch
):
    from slatequant import archive

    original, source, docs = _source(tmp_path, "gpt2")
    path = tmp_path / "first.qmc"
    pack_stock_checkpoint(
        source,
        docs,
        path,
        layers={_FAMILIES["gpt2"][0]: LayerCalibrationOptions()},
        context_size=7,
    )
    packed = load_model_checkpoint(path, original)
    out = tmp_path / "contested.qmc"
    link = archive.os.link

    def contender(source_path, target):
        out.write_bytes(b"concurrent winner")
        link(source_path, target)

    monkeypatch.setattr(archive.os, "link", contender)
    with pytest.raises(FileExistsError):
        save_model_checkpoint(out, packed, overwrite=False)
    assert out.read_bytes() == b"concurrent winner"
    assert not list(tmp_path.glob(".slatequant-*"))


@pytest.mark.parametrize(
    "family,count,down",
    [
        ("gpt2", 4, "mlp.c_proj"),
        ("llama", 7, "mlp.down_proj"),
        ("mistral", 7, "mlp.down_proj"),
        ("opt", 6, "fc2"),
        ("falcon", 4, "mlp.dense_4h_to_h"),
    ],
)
def test_select_complete_blocks_with_wide_down_projections(
    tmp_path, capsys, family, count, down
):
    original, directory, docs = _source(tmp_path, family, depth=2)
    output = tmp_path / "packed"
    main(
        [
            "pack-stock",
            str(directory),
            str(docs),
            str(output),
            "--all-blocks",
            "--int8-down",
            "--context-size",
            "6",
            "--group-size",
            "8",
            "--activation-bits",
            "4",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert len(report["layers"]) == count * 2
    restored = load_model_checkpoint(output, original)
    selected = {
        name: layer
        for name, layer in restored.named_modules()
        if isinstance(layer, PackedProjection)
    }
    assert selected.keys() == report["layers"].keys()
    assert sum(name.endswith("." + down) for name in selected) == 2
    for name, layer in selected.items():
        expected = 8 if name.endswith("." + down) else 4
        assert layer.shape.bits == layer.shape.activation_bits == expected
    assert (
        restored.get_input_embeddings().weight
        is restored.get_output_embeddings().weight
    )
    with torch.no_grad():
        logits = restored(torch.tensor([[1, 2, 3]]), use_cache=False).logits
    assert logits.shape == (1, 3, 37)
    assert torch.isfinite(logits).all()


def test_block_subset_maintains_model_order_and_skips_unselected_layers(
    tmp_path, capsys
):
    original, source, docs = _source(tmp_path, "llama", depth=3)
    output = tmp_path / "subset"
    main(
        [
            "pack-stock",
            str(source),
            str(docs),
            str(output),
            "--block",
            "2",
            "--block",
            "0",
            "--context-size",
            "6",
        ]
    )
    names = list(json.loads(capsys.readouterr().out)["layers"])
    assert [int(name.split(".")[2]) for name in names] == [0] * 7 + [2] * 7
    restored = load_model_checkpoint(output, original)
    for name, value in original.model.layers[1].state_dict().items():
        assert torch.equal(value, restored.model.layers[1].state_dict()[name])


@pytest.mark.parametrize(
    "selection",
    [
        ["--all-blocks", "--block", "0"],
        ["--layer", "transformer.h.0.attn.c_attn", "--int8-down"],
        ["--layer", "transformer.h.0.attn.c_attn", "--progressive"],
        ["--block", "0", "--block", "0"],
        ["--block", "1"],
        ["--block", "-1"],
    ],
)
def test_invalid_block_selection_cannot_publish(tmp_path, selection, capsys):
    _, source, docs = _source(tmp_path, "gpt2")
    output = tmp_path / "absent"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "pack-stock",
                str(source),
                str(docs),
                str(output),
                "--context-size",
                "4",
                *selection,
            ]
        )
    assert error.value.code == 2
    assert capsys.readouterr().out == ""
    assert not output.exists()


@pytest.mark.parametrize("blocks", [(), (True,), (0.0,), (0, 0), (-1,), "01"])
def test_invalid_block_selection_rejected_by_python_api(blocks):
    with pytest.raises(ValueError):
        StockBlockPlan(blocks=blocks)


def test_overflow_after_last_target_prevents_publication(tmp_path):
    model = _dense("gpt2")
    # Every parameter is finite, but final normalization overflows downstream
    # of every sampled projection.
    with torch.no_grad():
        maximum = torch.finfo(torch.float32).max
        model.transformer.ln_f.weight.fill_(maximum)
        model.transformer.ln_f.bias.fill_(maximum)
    source = tmp_path / "dense"
    model.save_pretrained(source, safe_serialization=True)
    docs = tmp_path / "tokens.jsonl"
    docs.write_text("[3, 1, 4]\n")
    output = tmp_path / "rejected"
    with pytest.raises(RuntimeError, match="batch 1") as error:
        pack_stock_checkpoint(
            source, docs, output, layers=StockBlockPlan(), context_size=4
        )
    assert "Non-finite decoder output" in str(error.value.__cause__)
    assert not output.exists()


def test_progressive_block_replay_agrees_with_ordered_model_api(tmp_path):
    dense, source, docs = _source(tmp_path, "llama", depth=3)
    destination = tmp_path / "progressive"
    policy = StockBlockPlan(
        LayerCalibrationOptions(group_size=8, activation_bits=4),
        blocks=(2, 0),
        int8_down=True,
    )
    documents = [[3, 1, 4, 1, 5, 9], [2, 6, 5]]
    summary = pack_stock_checkpoint(
        source,
        docs,
        destination,
        layers=policy,
        progressive=True,
        max_windows=2,
        context_size=6,
        max_rows=7,
        seed=4,
    )
    assert summary["calibration"]["documents"] == 2
    assert summary["calibration"]["tokens"] == 9
    assert summary["storage"]["replay_capacity_bytes"] == 2 * 6 * 8
    assert summary["storage"]["sample_capacity_bytes"] == 2 * (6 * 16 + 32) * 7 * 4
    initial, final = summary["stages"]
    assert initial["packed_prefix_groups"] == 0
    assert final["packed_prefix_groups"] == 1
    assert all(d["mean_squared_error"] == 0 for d in initial["drift"].values())
    later = final["drift"]["model.layers.2.self_attn.q_proj"]
    assert later["mean_squared_error"] > 0
    assert later["paired_rows"] == 7
    blocks = policy.groups(dense.config)
    direct = calibrate_model_progressively(
        dense,
        {k: v for group in blocks for k, v in group.items()},
        [tuple(group) for group in blocks],
        [torch.tensor([tokens]) for tokens in documents],
        max_batches=2,
        max_rows=7,
        seed=4,
        forward=lambda model, x: model(x, use_cache=False).logits,
    )
    restored = load_model_checkpoint(destination, dense)
    with torch.no_grad():
        heldout = torch.tensor([[1, 5, 7, 18, 21]])
        packed = restored(heldout, use_cache=False).logits
        reference = direct.model(heldout, use_cache=False).logits
        assert torch.equal(packed, reference)


def test_progressive_budget_charges_one_shared_first_capture_and_token_replay(tmp_path):
    _, source, docs = _source(tmp_path, "gpt2")
    # GPT-2 QKV, attention output and MLP input each consume 16 features,
    # the MLP output consumes 64. The extra row stores the per-column peak.
    expected = (3 * 16 + 64) * 4 * (5 + 1) + 8 * 3 * 6
    output = tmp_path / "packed"
    options = dict(
        context_size=6,
        max_windows=3,
        max_rows=5,
        progressive=True,
        layers=StockBlockPlan(
            LayerCalibrationOptions(keep=1, residual_selection="activation-peak")
        ),
    )
    with pytest.raises(ValueError, match=rf"require {expected} bytes"):
        pack_stock_checkpoint(
            source,
            tmp_path / "unread",
            output,
            max_sample_bytes=expected - 1,
            **options,
        )
    assert not output.exists()
    summary = pack_stock_checkpoint(
        source, docs, output, max_sample_bytes=expected, **options
    )
    assert len(summary["stages"]) == 1
    assert output.is_file()


def test_progressive_rejects_arbitrary_member_order_before_import(tmp_path):
    with pytest.raises(ValueError, match="StockBlockPlan"):
        pack_stock_checkpoint(
            tmp_path / "missing",
            tmp_path / "missing",
            tmp_path / "unused",
            layers={"lm_head": LayerCalibrationOptions()},
            context_size=8,
            progressive=True,
        )


def test_progressive_cli_reports_drift_and_consumes_documents_once(tmp_path, capsys):
    dense, source, docs = _source(tmp_path, "gpt2", depth=2)
    docs.write_text("[1,3,5,7,9,11,13]\nunreadable suffix\n")
    output = tmp_path / "shards"
    main(
        [
            "pack-stock",
            str(source),
            str(docs),
            str(output),
            "--progressive",
            "--all-blocks",
            "--context-size",
            "4",
            "--max-windows",
            "2",
            "--max-shard-bytes",
            "2048",
            "--weight-method",
            "gptq",
            "--group-size",
            "8",
            "--int8-down",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["calibration"]["tokens"] == 7
    assert report["calibration"]["documents"] == 1
    assert report["storage"]["format"] == "sharded"
    assert [s["packed_prefix_groups"] for s in report["stages"]] == [0, 1]
    layer = "transformer.h.1.attn.c_attn"
    assert report["stages"][1]["drift"][layer]["paired_rows"] == 7
    assert report["stages"][1]["drift"][layer]["max_absolute_error"] > 0
    restored = load_model_checkpoint(output, dense)
    assert isinstance(restored.get_submodule(layer), PackedProjection)


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize("packed", [True, False])
def test_cache_scores_follow_observed_continuation_with_eos(tmp_path, family, packed):
    model, source, docs = _source(tmp_path, family)
    if packed:
        output = tmp_path / "cache"
        pack_stock_checkpoint(
            source, docs, output, layers=StockBlockPlan(), context_size=6, max_rows=6
        )
        model = load_model_checkpoint(output, model)
    prompt = [1, 3, 4, 6, 9, 11, 13, 14, 21]
    truth = [2, 19, 4, 36, 17]
    observed_inputs = []

    def record(module, args, kwargs):
        observed_inputs.extend(kwargs["input_ids"][0].tolist())

    with model.register_forward_pre_hook(record, with_kwargs=True):
        result = list(
            iter_cached_scores(model, iter(prompt), iter(truth), prefill_chunk_size=3)
        )
    assert observed_inputs == prompt + truth[:-1]
    assert [step.token_id for step in result] == truth
    assert any(step.token_id != step.predicted_id for step in result)
    with torch.no_grad():
        for step in result:
            prefix = (prompt + truth)[: step.position]
            inputs = torch.tensor([prefix])
            logits = (
                model(inputs, attention_mask=torch.ones_like(inputs), use_cache=False)
                .logits[0, -1]
                .double()
            )
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor(step.token_id)
            )
            assert step.predicted_id == int(logits.argmax())
            assert step.negative_log_likelihood == pytest.approx(loss.item(), abs=3e-6)
            expected_cache = (
                min(7, step.position) if family == "mistral" else step.position
            )
            assert step.cached_tokens == expected_cache


def test_cache_score_preflight_validates_every_target_and_limits_iterator():
    model = _dense("gpt2")
    calls = []
    visits = []

    def targets():
        for i in range(99):
            visits.append(i)
            yield 1

    with model.register_forward_pre_hook(lambda m, args: calls.append(args)):
        for bad in [[], [1, 37], [2, -1], [3, False], [2.5], [3, 4, 1]]:
            with pytest.raises(ValueError):
                list(iter_cached_scores(model, [1, 2], bad, context_size=4))
        with pytest.raises(ValueError, match="Continuation"):
            list(iter_cached_scores(model, [1], targets(), context_size=5))
        with pytest.raises(ValueError, match="KV cache"):
            list(iter_cached_scores(model, [1], [2], max_cache_bytes=1))
    assert calls == []
    assert visits == list(range(5))


def test_cli_reports_fixed_token_timings_from_packed_shards_and_stock_files(
    tmp_path, capsys
):
    _, source, docs = _source(tmp_path, "llama", split=True)
    output = tmp_path / "shards"
    built = pack_stock_checkpoint(
        source,
        docs,
        output,
        layers=StockBlockPlan(),
        context_size=4,
        max_shard_bytes=512,
    )
    tokens = tmp_path / "heldout.json"
    tokens.write_text("[9, 10, 11, 3, 4, 8, 7, 6]")
    command = [
        "benchmark-stock",
        str(output),
        str(source / "config.json"),
        str(tokens),
        "--workload",
        "paired",
        "--prompt-length",
        "3",
        "--max-targets",
        "4",
        "--warmup",
        "0",
        "--repeats",
        "2",
        "--prefill-chunk-size",
        "2",
    ]
    comparison = [
        "--reference",
        str(source),
        "--expect-checkpoint-sha256",
        built["checkpoint_sha256"],
        "--expect-reference-sha256",
        built["model_sha256"],
    ]
    assert main(command + comparison) == 0
    paired = json.loads(capsys.readouterr().out)
    assert paired["checkpoint_sha256"] == built["checkpoint_sha256"]
    assert paired["reference_sha256"] == built["model_sha256"]
    assert paired["scored_tokens"] == 4
    assert paired["context_size"] == 7
    assert paired["comparison"]["top1_agreement_count"] <= 4
    assert (
        paired["candidate"]["peak_cache_bytes"]
        == paired["reference"]["peak_cache_bytes"]
    )
    assert main(command) == 0
    single = json.loads(capsys.readouterr().out)
    assert single["checkpoint_sha256"] == paired["checkpoint_sha256"]
    assert "reference_sha256" not in single
    for index, reason in ((3, "Checkpoint SHA-256"), (5, "Stock model SHA-256")):
        rejected = comparison.copy()
        rejected[index] = "a" * 64
        with pytest.raises(SystemExit) as error:
            main([*command, *rejected])
        message = capsys.readouterr()
        assert error.value.code == 2 and reason in message.err and not message.out
    assert single["token_sha256"] == paired["token_sha256"]
    assert "reference" not in single
    assert (
        single["candidate"]["mean_negative_log_likelihood"]
        == paired["candidate"]["mean_negative_log_likelihood"]
    )
    for option in (
        "--max-token-bytes",
        "--max-template-bytes",
        "--max-cache-bytes",
        "--max-shard-bytes",
    ):
        with pytest.raises(SystemExit) as error:
            main([*command, option, "1"])
        assert error.value.code == 2
        assert not capsys.readouterr().out
    # Even a target excluded by the scoring cap must be a valid token.
    tokens.write_text("[9, 10, 11, 3, 4, 8, 7, 37]")
    with pytest.raises(SystemExit) as error:
        main(command)
    assert error.value.code == 2
    assert "Benchmark token ID" in capsys.readouterr().err


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_owned_progressive_reuses_tensor_storage_and_matches_fresh_model_replays(
    tmp_path, monkeypatch, family
):
    from dataclasses import asdict
    from itertools import chain

    from slatequant import progressive, stock_calibration

    _, source, docs = _source(tmp_path, family, depth=2)
    reference = load_stock_model(source)
    steps = 2
    policy = StockBlockPlan(
        LayerCalibrationOptions(
            group_size=8, activation_bits=4, weight_method="gptq", keep=1
        ),
        int8_down=True,
    )
    groups = policy.groups(reference.config)
    settings = dict(max_rows=5, seed=11)
    oracle = calibrate_model_progressively(
        reference,
        {k: v for block in groups for k, v in block.items()},
        [tuple(block) for block in groups],
        [torch.tensor([[3, 1, 4, 1, 5, 9]]), torch.tensor([[2, 6, 5]])],
        max_batches=steps,
        forward=stock_calibration._backbone,
        **settings,
    )
    saved = tmp_path / "oracle.qmc"
    save_model_checkpoint(saved, oracle.model)
    dense_tensors = []
    observed = []
    original_prefix = stock_calibration._stock_prefix

    def tracking(model):
        prefix = original_prefix(model)
        observed.append((model, prefix))
        assert {id(m) for m in model.modules()}.isdisjoint(
            id(m) for m in prefix.modules()
        )
        for pairs in (
            (model.named_parameters(), prefix.named_parameters()),
            (model.named_buffers(), prefix.named_buffers()),
        ):
            for (name, a), (other, b) in zip(*pairs, strict=True):
                assert name == other and a is b
        dense_tensors.extend(
            (tensor, tensor._version)
            for tensor in chain(model.parameters(), model.buffers())
        )
        return prefix

    def no_full_copy(*args, **kwargs):
        pytest.fail(
            "the owned calibration pipeline should never clone all dense tensors"
        )

    monkeypatch.setattr(stock_calibration, "_stock_prefix", tracking)
    monkeypatch.setattr(progressive, "_private_model", no_full_copy)
    out = tmp_path / "candidate.qmc"
    report = pack_stock_checkpoint(
        source,
        docs,
        out,
        layers=policy,
        progressive=True,
        max_windows=steps,
        context_size=6,
        **settings,
    )
    assert len(observed) == 1
    original, prefix = observed[0]
    assert all(tensor._version == version for tensor, version in dense_tensors)
    assert not any(isinstance(layer, PackedProjection) for layer in original.modules())
    assert all(
        isinstance(prefix.get_submodule(name), PackedProjection)
        for group in groups
        for name in group
    )
    assert [asdict(stage) for stage in oracle.stages] == report["stages"]
    assert out.read_bytes() == saved.read_bytes()


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_profiled_residuals_survive_packed_prefix_replay_on_sharded_inputs(
    tmp_path, family
):
    dense, source, docs = _source(tmp_path, family, split=True, depth=2)
    profiles = profile_stock_inputs(source, docs, context_size=4)
    order = rank_profile_columns(dense, profiles, fraction=0.125, metric="weighted-rms")
    target = tmp_path / "fixed"
    report = pack_stock_checkpoint(
        source,
        docs,
        target,
        layers=StockBlockPlan(
            LayerCalibrationOptions(group_size=8, keep_fraction=0.125),
            int8_down=True,
        ),
        context_size=5,
        progressive=True,
        max_rows=2,
        input_profiles=profiles,
        profile_metric="weighted-rms",
    )
    assert len(report["stages"]) == 2
    assert set(report["input_profiles"]["layers"]) == set(profiles)
    restored = load_model_checkpoint(target, dense)
    for name, columns in order.items():
        layer = restored.get_submodule(name)
        assert layer.residual_columns.tolist() == list(columns)
        assert report["layers"][name]["residual_selection"] == "fixed"
        assert report["layers"][name]["sampled_rows"] == 2
        assert profiles[name].rows == 9
    with torch.no_grad():
        output = restored(torch.tensor([[7, 6, 5]]), use_cache=False).logits
    assert output.shape == (1, 3, 37)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_scale_consumers_match_observed_normalization_outputs(family):
    from slatequant.stock_smoothing import _verify_fanouts

    model = _dense(family, depth=2)
    groups = stock_smoothing_groups(model.config, blocks=(1, 0))
    assert _verify_fanouts(model, groups) == 2
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()
    )


def test_smoothing_probe_rejects_a_projection_that_transforms_the_norm_input():
    from slatequant.stock_smoothing import _verify_fanouts

    model = _dense("llama")
    groups = stock_smoothing_groups(model.config)
    target = model.get_submodule(groups[0].projections[0])
    original = target.register_forward_pre_hook(lambda layer, args: (args[0].clone(),))
    try:
        with pytest.raises(ValueError, match="Unexpected consumers"):
            _verify_fanouts(model, groups)
        assert len(target._forward_pre_hooks) == 1
    finally:
        original.remove()
    assert _verify_fanouts(model, groups) == 2
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()
    )


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_stock_scale_fold_preserves_logits_with_shifted_normalization_and_tied_head(
    family, tmp_path
):
    dense = _dense(family, depth=2)
    groups = stock_smoothing_groups(dense.config, blocks=(1,))
    with torch.no_grad():
        for group in groups:
            norm = dense.get_submodule(group.normalization)
            norm.weight.copy_(torch.linspace(0.25, 2, norm.weight.numel()))
            if getattr(norm, "bias", None) is not None:
                norm.bias.copy_(torch.linspace(-0.3, 0.6, norm.bias.numel()))
            for name in group.projections:
                bias = getattr(dense.get_submodule(name), "bias", None)
                if bias is not None:
                    bias.copy_(torch.linspace(-0.1, 0.2, bias.numel()))
    source = tmp_path / "local"
    dense.save_pretrained(source, safe_serialization=True, max_shard_size=2048)
    docs = tmp_path / "ids"
    docs.write_bytes(b"[1, 2, 3, 4, 5, 6]\n")
    profiles = profile_stock_inputs(source, docs, context_size=4)
    folded = smooth_stock_model(source, profiles, blocks=[1])
    assert folded.plan.groups == groups
    original = load_stock_model(source)
    state = folded.model.state_dict()
    expected = original.state_dict()
    assert state.keys() == expected.keys()
    assert (
        folded.model.get_input_embeddings().weight
        is folded.model.get_output_embeddings().weight
    )
    for name in expected:
        if ".0." in name:
            assert torch.equal(state[name], expected[name])
    for scale in folded.scales:
        factors = torch.tensor(scale.factors)
        assert torch.any(factors != 1)
        key = scale.group.normalization + ".bias"
        if key in state:
            assert torch.equal(state[key] * factors, expected[key])
        for path in scale.group.projections:
            key = path + ".weight"
            row_scale = factors[:, None] if family == "gpt2" else factors
            assert torch.equal(state[key], expected[key] * row_scale)
            if path + ".bias" in state:
                assert torch.equal(state[path + ".bias"], expected[path + ".bias"])
    with torch.no_grad():
        for token_ids in (torch.tensor([[10]]), torch.tensor([[11, 8, 12, 16, 31]])):
            baseline = original(token_ids, use_cache=False).logits
            actual = folded.model(token_ids, use_cache=False).logits
            assert torch.equal(baseline, actual)


def _prepared_split(tmp_path):
    _, source, docs = _source(tmp_path, "gpt2", depth=2)
    docs.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    split = tmp_path / "split"
    report = split_token_documents(
        docs, split, split=TokenSplit(fit=9, ranking=0, seed=23313), vocabulary_size=37
    )
    return source, split, report


@pytest.mark.parametrize("progressive", [False, True])
def test_pack_verifies_whole_split_and_fits_only_training_tokens(tmp_path, progressive):
    source, folder, report = _prepared_split(tmp_path)
    options = dict(
        layers=StockBlockPlan(LayerCalibrationOptions(group_size=8, keep=1)),
        context_size=4,
        progressive=progressive,
        seed=42,
    )
    file_path = tmp_path / "file.qmc"
    split_path = tmp_path / "split.qmc"
    plain = pack_stock_checkpoint(source, folder / "fit.jsonl", file_path, **options)
    checked = pack_stock_checkpoint(
        source,
        destination=split_path,
        token_split=folder,
        expected_split_sha256=report.sha256,
        **options,
    )
    assert checked.pop("token_split_role") == "fit"
    assert checked.pop("token_split_sha256") == report.sha256
    assert checked == plain
    assert checked["calibration"]["tokens"] == 4
    assert checked["calibration"]["documents"] == 2
    assert split_path.read_bytes() == file_path.read_bytes()


def test_pack_refuses_changed_test_set_before_publishing_shards(tmp_path):
    source, folder, _ = _prepared_split(tmp_path)
    (folder / "heldout.jsonl").write_bytes(b"[1,23]\n[12,2]\n")
    destination = tmp_path / "shards"
    with pytest.raises(ValueError, match="differ for held_out"):
        pack_stock_checkpoint(
            source,
            destination=destination,
            token_split=folder,
            layers=StockBlockPlan(),
            context_size=4,
            max_windows=1,
            max_shard_bytes=2048,
        )
    assert not destination.exists()


def test_pack_requires_an_explicit_destination(tmp_path):
    with pytest.raises(ValueError, match="destination"):
        pack_stock_checkpoint(
            "decoder", token_split=tmp_path, layers=StockBlockPlan(), context_size=4
        )


def test_pack_cli_calibrates_and_scores_complementary_roles(tmp_path, capsys):
    source, folder, split = _prepared_split(tmp_path)
    output = tmp_path / "packed"
    fit = [
        "pack-stock",
        str(source),
        str(output),
        "--token-split",
        str(folder),
        "--context-size",
        "8",
        "--group-size",
        "8",
        "--all-blocks",
        "--progressive",
        "--max-shard-bytes",
        "1024",
    ]
    for args, message in (
        (fit + ["--expect-split-sha256", "a" * 64], "Manifest SHA"),
        (fit + ["--max-split-bytes", "1"], "combined output"),
        ([*fit[:2], str(folder / "fit.jsonl"), *fit[2:]], "either token documents"),
    ):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
        assert message in capsys.readouterr().err
        assert not output.exists()
    pin = ["--expect-split-sha256", split.sha256]
    main(fit + pin)
    packed = json.loads(capsys.readouterr().out)
    assert packed["token_split_role"] == "fit"
    assert packed["calibration"]["tokens"] == 4
    assert packed["storage"]["format"] == "sharded"

    main(
        [
            "score-stock",
            str(output),
            str(source / "config.json"),
            "--token-split",
            str(folder),
            "--context-size",
            "8",
            "--workload",
            "held-out",
            "--reference",
            str(source),
            *pin,
        ]
    )
    score = json.loads(capsys.readouterr().out)
    assert score["token_split_role"] == "held_out"
    assert score["token_split_sha256"] == packed["token_split_sha256"] == split.sha256
    assert score["scored_tokens"] == 2
    assert score["documents"] == 2
