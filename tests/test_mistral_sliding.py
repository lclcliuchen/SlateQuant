import json
from copy import deepcopy

import pytest
import torch

from slatequant import (
    LayerCalibrationOptions,
    calibrate_model,
    checkpoint,
    iter_cached_greedy,
    load_model_checkpoint,
    plan_projection_bindings,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
)
from slatequant.cli import main

_GROUPED_KEY = "model.layers.0.self_attn.k_proj"
_OUTPUT = "model.layers.0.self_attn.o_proj"


def _mistral(window, *, rope_theta=10_000.0, context=32, attention=None):
    stock = pytest.importorskip("transformers.models.mistral.modeling_mistral")
    config = stock.MistralConfig(
        vocab_size=37,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        max_position_embeddings=context,
        sliding_window=window,
        rope_theta=rope_theta,
        use_cache=False,
        tie_word_embeddings=True,
        pad_token_id=0,
        attn_implementation=attention,
    )
    torch.manual_seed(88319)
    return stock.MistralForCausalLM(config).eval()


def _packed(source):
    settings = LayerCalibrationOptions(
        group_size=8,
        activation_mode="affine",
        activation_bits=4,
        keep_fraction=0.125,
        residual_selection="activation-peak",
    )
    fit = [torch.tensor([[3, 13, 11, 5, 9, 23, 35]])]
    result = calibrate_model(
        source, dict.fromkeys((_GROUPED_KEY, _OUTPUT), settings), fit
    )
    assert result.projections[_GROUPED_KEY].shape.outputs == 12
    assert result.projections[_OUTPUT].shape.outputs == 24
    packed = deepcopy(source)
    plan_projection_bindings(packed, result.projections).apply()
    return packed


@torch.no_grad()
def _full(model, tokens, count):
    prefix = list(tokens)
    logits = []
    for _ in range(count):
        batch = torch.tensor([prefix])
        step = model(
            input_ids=batch, attention_mask=torch.ones_like(batch), use_cache=False
        ).logits[0, -1]
        logits.append(step.clone())
        prefix.append(step.argmax().item())
    return prefix[len(tokens) :], torch.stack(logits)


def _storage(cache):
    tensors = [value for layer in cache.layers for value in (layer.keys, layer.values)]
    logical = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    physical = sum(
        {
            tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
            for tensor in tensors
        }.values()
    )
    return logical, physical


@pytest.mark.parametrize(
    ("chunk", "attention"),
    [(1, "sdpa"), (3, "sdpa"), (7, "sdpa"), (32, "sdpa"), (7, "eager")],
)
def test_sliding_prefill_preserves_real_cache_and_absolute_position(
    tmp_path, chunk, attention
):
    source = _mistral(4, attention=attention)
    bound = _packed(source)
    atlas = tmp_path / "shards"
    save_sharded_model_checkpoint(atlas, bound, max_shard_bytes=809)
    restored = load_model_checkpoint(atlas, source)
    assert (
        restored.get_input_embeddings().weight
        is restored.get_output_embeddings().weight
    )
    prompt = [2, 11, 4, 18, 7, 13, 20, 25, 8, 17, 3]
    tokens, expected = _full(bound, prompt, 4)
    batch = torch.tensor([prompt])
    stock = restored.generate(
        input_ids=batch,
        attention_mask=torch.ones_like(batch),
        max_new_tokens=4,
        use_cache=True,
        do_sample=False,
        pad_token_id=0,
        eos_token_id=None,
        return_dict_in_generate=True,
        output_logits=True,
    )
    assert stock.sequences[0, len(prompt) :].tolist() == tokens

    inputs, raw, mutable = [], [], []

    def before(_model, _args, kw):
        positions = kw["cache_position"]
        assert torch.equal(positions.unsqueeze(0), kw["position_ids"])
        start, stop = positions[0].item(), positions[-1].item() + 1
        assert kw["attention_mask"] is None
        cache = kw["past_key_values"]
        if cache is not None:
            assert cache.get_seq_length() == start
            expected_bytes = 192 * min(start, 3)
            assert _storage(cache) == (expected_bytes, expected_bytes)
        inputs.append((start, stop))

    def after(_model, _args, output):
        mutable.append(output.past_key_values)
        raw.append(_storage(output.past_key_values))

    with (
        restored.register_forward_pre_hook(before, with_kwargs=True),
        restored.register_forward_hook(after),
    ):
        generated = list(
            iter_cached_greedy(
                restored,
                prompt,
                max_new_tokens=4,
                prefill_chunk_size=chunk,
                max_cache_bytes=576,
                return_logits=True,
            )
        )
    assert [step.token_id for step in generated] == tokens
    assert [step.position for step in generated] == [11, 12, 13, 14]
    assert [step.cached_tokens for step in generated] == [3, 3, 3, 3]
    assert [step.cache_bytes for step in generated] == [576] * 4
    assert inputs[0][0] == 0 and inputs[-1][-1] == 14
    assert all(
        stop == next_start for (_, stop), (next_start, _) in zip(inputs, inputs[1:])
    )
    if chunk > 4:
        assert inputs[0][-1] > 4 and raw[0][1] > raw[0][0]
    assert _storage(mutable[-1]) == (576, 576)
    torch.testing.assert_close(
        torch.stack([step.logits for step in generated]), expected, atol=2e-7, rtol=1e-6
    )
    torch.testing.assert_close(
        torch.stack([step.logits for step in generated]),
        torch.cat(stock.logits),
        atol=2e-7,
        rtol=1e-6,
    )


@pytest.mark.parametrize("family", ["wrong window", "wrong rotary", "wrong context"])
def test_mistral_checkpoint_requires_same_attention_configuration(tmp_path, family):
    bound = _packed(_mistral(4))
    archive = tmp_path / "mistral.qmc"
    save_model_checkpoint(archive, bound)
    with archive.open("rb") as stream:
        manifest, _ = checkpoint._read_manifest(stream)
    assert manifest["schema"] == "slatequant-model/2"
    assert manifest["architecture"]["sliding_window"] == 4
    template = {
        "wrong window": lambda: _mistral(5),
        "wrong rotary": lambda: _mistral(4, rope_theta=20_000),
        "wrong context": lambda: _mistral(4, context=40),
    }[family]().train()
    before = template.get_input_embeddings().weight.detach().clone()
    selected = template.get_submodule(_GROUPED_KEY)
    with pytest.raises(ValueError, match="architecture metadata"):
        load_model_checkpoint(archive, template)
    assert template.training and template.get_submodule(_GROUPED_KEY) is selected
    torch.testing.assert_close(
        template.get_input_embeddings().weight, before, atol=0, rtol=0
    )


def test_mistral_limits_and_malformed_absolute_cache_state():
    model = _packed(_mistral(4))
    calls = []
    with model.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="KV cache byte limit"):
            list(
                iter_cached_greedy(
                    model, [2, 3, 4, 5, 6], max_new_tokens=4, max_cache_bytes=575
                )
            )
        with pytest.raises(ValueError, match="at least two tokens"):
            list(iter_cached_greedy(_mistral(1), [2, 3], max_new_tokens=1))
        model.config.layer_types = ["sliding_attention", "full_attention"]
        with pytest.raises(ValueError, match="uniform full or sliding KV cache"):
            list(iter_cached_greedy(model, [2, 3, 4, 5, 6], max_new_tokens=1))
        del model.config.layer_types
    assert not calls

    def wrong_cache(_model, _args, result):
        result.past_key_values.layers[0].cumulative_length -= 1

    with model.register_forward_hook(wrong_cache):
        with pytest.raises(ValueError, match="absolute position"):
            list(iter_cached_greedy(model, [2, 3, 4, 5, 6], max_new_tokens=2))
    assert len(list(iter_cached_greedy(model, [2, 3, 4, 5, 6], max_new_tokens=2))) == 2


def test_full_attention_legacy_archive_and_cli_sliding_budget(
    tmp_path, capsys, monkeypatch
):
    plain = _packed(_mistral(None))
    old = tmp_path / "v1.qmc"
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_model_architecture", lambda _: None)
        save_model_checkpoint(old, plain)
    loaded = load_model_checkpoint(old, _mistral(None))
    prompt = [2, 11, 4, 18, 7]
    full = list(iter_cached_greedy(loaded, prompt, max_new_tokens=3))
    assert [step.cached_tokens for step in full] == [5, 6, 7]

    source = _mistral(4)
    bound = _packed(source)
    archive, config, tokens = [
        tmp_path / leaf for leaf in ("shards", "config.json", "tokens.json")
    ]
    save_sharded_model_checkpoint(archive, bound, max_shard_bytes=809)
    source.config.to_json_file(config)
    tokens.write_text(json.dumps(prompt))
    assert (
        main(
            [
                "decode",
                str(archive),
                str(config),
                str(tokens),
                "--max-new-tokens",
                "3",
                "--prefill-chunk-size",
                "7",
                "--max-cache-bytes",
                "576",
            ]
        )
        == 0
    )
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [item["token_id"] for item in events] == _full(bound, prompt, 3)[0]
    assert [item["cached_tokens"] for item in events] == [3, 3, 3]
