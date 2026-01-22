import json
from copy import deepcopy

import pytest
import torch

from slatequant import (
    PackedProjection,
    benchmark_cached_continuation,
    checkpoint,
    inspect_sharded_model_checkpoint,
    iter_cached_greedy,
    load_model_checkpoint,
    plan_projection_bindings,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
)
from slatequant.cli import main


def fixture(architecture):
    common = dict(
        vocab_size=37, pad_token_id=0, use_cache=False, tie_word_embeddings=True
    )
    torch.manual_seed(36018)
    if architecture == "gpt2":
        stock = pytest.importorskip("transformers.models.gpt2.modeling_gpt2")
        config = stock.GPT2Config(
            n_embd=16, n_layer=2, n_head=2, n_positions=20, **common
        )
        return stock.GPT2LMHeadModel(config).eval(), "transformer.h.0.attn.c_attn"
    stock = pytest.importorskip("transformers.models.llama.modeling_llama")
    config = stock.LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        max_position_embeddings=20,
        **common,
    )
    return stock.LlamaForCausalLM(config).eval(), "model.layers.0.self_attn.o_proj"


def pack(model, name):
    packed = deepcopy(model)
    layer = packed.get_submodule(name)
    projection = PackedProjection.from_linear(
        layer,
        bits=4,
        group_size=8,
        activation_bits=4,
        activation_mode="affine",
        residual_columns=(0, 7),
    )
    plan_projection_bindings(packed, {name: projection}).apply()
    return packed


@torch.no_grad()
def full_reference(model, prompt, count):
    tokens = list(prompt)
    logits = []
    for _ in range(count):
        batch = torch.tensor([tokens])
        observed = model(
            input_ids=batch, attention_mask=torch.ones_like(batch), use_cache=False
        ).logits[0, -1]
        logits.append(observed.clone())
        tokens.append(observed.argmax().item())
    return tokens[len(prompt) :], logits


@pytest.mark.parametrize("architecture", ["gpt2", "llama"])
@pytest.mark.parametrize("chunk_size", [1, 3, 20])
@pytest.mark.parametrize("storage", ["file", "shards"])
def test_chunking_uses_stock_cache_and_matches_full_forward(
    tmp_path,
    architecture,
    chunk_size,
    storage,
):
    source, name = fixture(architecture)
    model = pack(source, name)
    checkpoint = tmp_path / "model.qmc"
    if storage == "shards":
        save_sharded_model_checkpoint(checkpoint, model, max_shard_bytes=509)
    else:
        save_model_checkpoint(checkpoint, model)
    restored = load_model_checkpoint(checkpoint, source)
    prompt = [3, 15, 22, 5, 7, 11, 8]
    wanted, oracle = full_reference(model, prompt, 4)
    calls = []

    def verify_partial_inputs(_model, _args, kwargs):
        inputs = kwargs["input_ids"]
        cache = kwargs.get("past_key_values")
        cache_length = cache.get_seq_length() if cache is not None else 0
        assert kwargs["attention_mask"].shape == (1, cache_length + inputs.shape[1])
        assert kwargs["attention_mask"].all()
        calls.append((inputs.shape[1], cache_length))

    bytes_per_step = 256 if architecture == "gpt2" else 128
    with restored.register_forward_pre_hook(verify_partial_inputs, with_kwargs=True):
        result = list(
            iter_cached_greedy(
                restored,
                iter(prompt),
                max_new_tokens=4,
                prefill_chunk_size=chunk_size,
                max_cache_bytes=10 * bytes_per_step,
                return_logits=True,
            )
        )
    assert [event.token_id for event in result] == wanted
    assert [event.position for event in result] == list(range(7, 11))
    assert [event.cached_tokens for event in result] == list(range(7, 11))
    assert [event.cache_bytes for event in result] == [
        amount * bytes_per_step for amount in range(7, 11)
    ]
    pieces = [
        min(chunk_size, len(prompt) - start)
        for start in range(0, len(prompt), chunk_size)
    ]
    assert [count for count, _ in calls] == pieces + [1, 1, 1]
    assert [past for _, past in calls] == [
        sum((pieces + [1, 1, 1])[:i]) for i in range(len(calls))
    ]
    for step, expected in zip(result, oracle, strict=True):
        torch.testing.assert_close(step.logits, expected, rtol=1e-6, atol=2e-7)
        assert step.logits.shape == (37,) and not step.logits.requires_grad
    assert not restored.config.use_cache
    assert not source.training and isinstance(
        restored.get_submodule(name), PackedProjection
    )


def test_reservation_failures_precede_forward_and_stop_consuming_prompt():
    source, name = fixture("gpt2")
    model = pack(source, name)
    calls = []
    with model.register_forward_pre_hook(lambda module, args: calls.append(len(args))):
        with pytest.raises(ValueError, match="byte limit"):
            list(
                iter_cached_greedy(
                    model, [1, 4, 7], max_new_tokens=2, max_cache_bytes=1023
                )
            )
        with pytest.raises(ValueError, match="vocabulary"):
            list(iter_cached_greedy(model, [1, -2], max_new_tokens=2))
        with pytest.raises(ValueError, match="context limit"):
            list(iter_cached_greedy(model, [1], max_new_tokens=2, context_size=21))

        def bounded_prompt():
            yield from [2, 3, 4]
            raise AssertionError("decode overread an oversized prompt")

        with pytest.raises(ValueError, match="reserved context"):
            list(
                iter_cached_greedy(
                    model, bounded_prompt(), max_new_tokens=2, context_size=4
                )
            )
    assert calls == []


def test_eos_and_cache_failures_do_not_leave_state_in_the_model():
    source, name = fixture("llama")
    model = pack(source, name)
    prompt = [4, 8, 2, 3]
    wanted, _ = full_reference(model, prompt, 1)
    stream = iter_cached_greedy(model, prompt, max_new_tokens=5, eos_token_ids=wanted)
    assert [step.token_id for step in stream] == wanted
    assert torch.is_grad_enabled()

    def missing_cache(_module, _args, output):
        return {"logits": output.logits}

    with model.register_forward_hook(missing_cache):
        with pytest.raises(ValueError, match="KV cache"):
            list(iter_cached_greedy(model, prompt, max_new_tokens=1))
    assert [
        step.token_id for step in iter_cached_greedy(model, prompt, max_new_tokens=1)
    ] == wanted


def test_decode_cli_streams_local_checkpoint_and_rejects_bad_input(tmp_path, capsys):
    model, name = fixture("gpt2")
    packed = pack(model, name)
    archive, config, tokens = [
        tmp_path / leaf for leaf in ("model.qmc", "config.json", "prompt.json")
    ]
    save_model_checkpoint(archive, packed)
    model.config.to_json_file(config)
    prompt = [3, 4, 5, 8, 2]
    tokens.write_text(json.dumps(prompt))
    arguments = [
        "decode",
        str(archive),
        str(config),
        str(tokens),
        "--max-new-tokens",
        "3",
        "--prefill-chunk-size",
        "2",
    ]
    assert main(arguments) == 0
    emitted = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [step["token_id"] for step in emitted] == full_reference(packed, prompt, 3)[
        0
    ]
    assert [step["cached_tokens"] for step in emitted] == [5, 6, 7]

    with pytest.raises(SystemExit) as caught:
        main(arguments + ["--expect-checkpoint-sha256", "0" * 64])
    output = capsys.readouterr()
    assert (
        caught.value.code == 2 and not output.out and "Checkpoint SHA-256" in output.err
    )

    with pytest.raises(SystemExit) as caught:
        main(arguments + ["--max-template-bytes", "1"])
    assert caught.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "template tensor byte limit" in output.err

    data = bytearray(archive.read_bytes())
    data[-1] ^= 1
    archive.write_bytes(data)
    with pytest.raises(SystemExit) as caught:
        main(arguments)
    assert caught.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "checksum mismatch" in output.err


def test_decode_cli_uses_fresh_sharded_template_without_copy(
    tmp_path, capsys, monkeypatch
):
    model, name = fixture("gpt2")
    packed = pack(model, name)
    archive, config, tokens = [
        tmp_path / leaf for leaf in ("shards", "config.json", "prompt.json")
    ]
    identity = save_sharded_model_checkpoint(archive, packed, max_shard_bytes=257)
    model.config.to_json_file(config)
    prompt = [3, 4, 5, 2]
    tokens.write_text(json.dumps(prompt))
    arguments = [
        "decode",
        str(archive),
        str(config),
        str(tokens),
        "--max-new-tokens",
        "2",
        "--max-shard-bytes",
        "257",
        "--expect-checkpoint-sha256",
        identity,
    ]

    def unexpected_copy(*args, **kwargs):
        raise AssertionError("Decode attempted to copy the fresh template")

    monkeypatch.setattr(checkpoint, "_copy_model", unexpected_copy)
    assert main(arguments) == 0
    emitted = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [step["token_id"] for step in emitted] == full_reference(packed, prompt, 2)[
        0
    ]

    last = archive / inspect_sharded_model_checkpoint(archive)["shards"][-1]["name"]
    stored = bytearray(last.read_bytes())
    stored[-1] ^= 1
    last.write_bytes(stored)
    with pytest.raises(SystemExit) as caught:
        main(arguments)
    assert caught.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "checkpoint shard hash mismatch" in output.err.lower()


@pytest.mark.parametrize("architecture", ["gpt2", "llama"])
def test_fixed_continuation_benchmark_uses_identical_prefixes_and_fresh_caches(
    architecture,
):
    dense, name = fixture(architecture)
    candidate = pack(dense, name)
    prompt, continuation = [1, 7, 4, 2], [4, 1, 9, 32]
    order = []
    inputs = {"reference": [], "candidate": []}

    def observe(which):
        def remember(module, args, kwargs):
            if kwargs["past_key_values"] is None:
                order.append(which)
            inputs[which].extend(kwargs["input_ids"][0].tolist())

        return remember

    with (
        candidate.register_forward_pre_hook(observe("candidate"), with_kwargs=True),
        dense.register_forward_pre_hook(observe("reference"), with_kwargs=True),
    ):
        report = benchmark_cached_continuation(
            candidate,
            iter(prompt),
            iter(continuation),
            workload="common-prefix",
            reference=dense,
            prefill_chunk_size=3,
            warmup=1,
            repeats=2,
        )
    assert order == ["candidate", "reference"] * 3 + ["reference", "candidate"]
    assert report["scored_tokens"] == 4
    assert report["prompt_tokens"] == 4
    assert report["attention_implementation"] == dense.config._attn_implementation
    assert len(report["token_sha256"]) == 64
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    output_losses = {}
    for label, model in (("candidate", candidate), ("reference", dense)):
        assert inputs[label] == (prompt + continuation[:-1]) * 4
        record = report[label]
        assert record["peak_cached_tokens"] == 7
        assert record["peak_cache_bytes"] == 7 * (
            256 if architecture == "gpt2" else 128
        )
        times = record["timings"]
        assert all(t["first_call_ns"] > 0 for t in times.values())
        assert all(len(t["samples_ns"]) == 2 for t in times.values())
        for i, total in enumerate(times["complete"]["samples_ns"]):
            assert (
                total
                == times["first_score"]["samples_ns"][i]
                + times["following_scores"]["samples_ns"][i]
            )
        tokens = torch.tensor([prompt + continuation])
        with torch.no_grad():
            logits = (
                model(tokens, use_cache=False).logits[0, len(prompt) - 1 : -1].double()
            )
        labels = torch.tensor(continuation)
        expected = torch.nn.functional.cross_entropy(logits, labels)
        output_losses[label] = float(expected)
        assert record["mean_negative_log_likelihood"] == pytest.approx(
            expected.item(), abs=1e-6
        )
        assert record["top1_correct"] == int((logits.argmax(-1) == labels).sum())
    assert report["comparison"]["mean_nll_delta"] == pytest.approx(
        output_losses["candidate"] - output_losses["reference"], abs=2e-6
    )


def test_single_target_has_no_cached_followup_latency():
    model, _ = fixture("llama")
    measured = benchmark_cached_continuation(
        model, [1, 2, 3], [4], workload="single", warmup=0, repeats=1
    )
    assert "reference" not in measured
    assert "comparison" not in measured
    times = measured["candidate"]["timings"]
    assert times["following_scores"] is None
    assert times["complete"] == times["first_score"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context_size": 1},
        {"context_size": 21},
        {"context_size": 3},
        {"prompt_tokens": []},
        {"continuation_tokens": []},
        {"workload": " "},
        {"prefill_chunk_size": 0},
        {"max_cache_bytes": 1},
    ],
)
def test_cached_benchmark_rejects_invalid_inputs_before_forward(kwargs):
    model, _ = fixture("gpt2")
    calls = []
    args = dict(prompt_tokens=[1, 2], continuation_tokens=[5, 6], workload="invalid")
    with model.register_forward_pre_hook(lambda m, args: calls.append(m)):
        with pytest.raises(ValueError):
            benchmark_cached_continuation(model, **(args | kwargs))
    assert not calls


def test_cached_benchmark_rejects_nondeterminism_in_the_warmup():
    model, _ = fixture("gpt2")
    calls = []

    def change_logits(module, args, result):
        calls.append(1)
        if len(calls) == 2:
            result.logits[..., 8] = 10

    with model.register_forward_hook(change_logits):
        with pytest.raises(ValueError, match="between trials"):
            benchmark_cached_continuation(
                model, [3, 4], [8], workload="unstable", warmup=1, repeats=1
            )
    assert len(calls) == 2
