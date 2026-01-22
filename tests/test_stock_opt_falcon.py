import json
from copy import deepcopy

import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    PackedProjection,
    calibrate_model,
    evaluate_calibrated_causal_lm,
    iter_cached_greedy,
    load_model_checkpoint,
    plan_projection_bindings,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
)
from slatequant.cli import main
from slatequant.transformers_cli import _stock_config

_MODES = ("opt", "falcon-mqa", "falcon-gqa", "falcon-mha-alibi")


def _fixture(mode):
    common = {
        "hidden_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embeddings": 24,
        "vocab_size": 37,
        "pad_token_id": 0,
        "use_cache": False,
        "tie_word_embeddings": True,
    }
    torch.manual_seed(77103 + _MODES.index(mode))
    if mode == "opt":
        opt = pytest.importorskip("transformers.models.opt.modeling_opt")
        config = opt.OPTConfig(word_embed_proj_dim=16, ffn_dim=48, **common)
        return (
            opt.OPTForCausalLM(config).eval(),
            "model.decoder.layers.0.self_attn.q_proj",
            24,
            4,
        )
    falcon = pytest.importorskip("transformers.models.falcon.modeling_falcon")
    settings, features, kv_heads = {
        "falcon-mqa": ({"multi_query": True}, 36, 1),
        "falcon-gqa": (
            {"new_decoder_architecture": True, "multi_query": False, "num_kv_heads": 2},
            48,
            4,
        ),
        "falcon-mha-alibi": ({"multi_query": False, "alibi": True}, 72, 4),
    }[mode]
    config = falcon.FalconConfig(bias=True, **common, **settings)
    return (
        falcon.FalconForCausalLM(config).eval(),
        "transformer.h.0.self_attention.query_key_value",
        features,
        kv_heads,
    )


@torch.no_grad()
def _full_reference(model, prompt, new_tokens):
    prefix = list(prompt)
    logits = []
    for _ in range(new_tokens):
        inputs = torch.tensor([prefix])
        current = model(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            use_cache=False,
        ).logits[0, -1]
        logits.append(current)
        prefix.append(current.argmax().item())
    return prefix[len(prompt) :], torch.stack(logits)


@pytest.mark.parametrize("family", _MODES)
def test_stock_quantization_checkpoint_cache_and_decode_cli(tmp_path, capsys, family):
    source, path, outputs, cache_heads = _fixture(family)
    layer = source.get_submodule(path)
    with torch.no_grad():
        layer.bias.copy_(torch.arange(outputs) * 1e-4)
    fit = torch.tensor([[3, 5, 8, 13, 21], [1, 7, 18, 27, 4]])
    names = [path]
    if family == "opt":
        names.append("model.decoder.project_in")
    result = calibrate_model(
        source,
        dict.fromkeys(
            names,
            LayerCalibrationOptions(
                group_size=8,
                activation_bits=4,
                activation_mode="affine",
                keep_fraction=0.125,
                residual_selection="activation-peak",
            ),
        ),
        [fit],
    )
    primary = result.projections[path]
    expected_kind = "linear" if family == "opt" else "falcon-linear"
    assert result.layers[path].binding.source_kind == expected_kind
    assert primary.shape.inputs == 24 and primary.shape.outputs == outputs
    torch.testing.assert_close(primary.bias, layer.bias, atol=0, rtol=0)
    if family == "opt":
        shape = result.projections[names[-1]].shape
        assert (shape.inputs, shape.outputs) == (16, 24)
    assert source.get_input_embeddings().weight is source.get_output_embeddings().weight

    bound = deepcopy(source)
    plan_projection_bindings(bound, result.projections).apply()
    mono, shards = tmp_path / "legacy.qmc", tmp_path / "shards"
    save_model_checkpoint(mono, bound)
    save_sharded_model_checkpoint(shards, bound, max_shard_bytes=1319)
    restored = load_model_checkpoint(shards, source, max_shard_bytes=1319)
    legacy = load_model_checkpoint(mono, source)
    assert bound.get_input_embeddings().weight is bound.get_output_embeddings().weight
    assert (
        restored.get_input_embeddings().weight
        is restored.get_output_embeddings().weight
    )
    assert source.get_submodule(path) is layer
    prompt = [16, 14, 23, 8, 4, 1, 34]
    wanted, reference = _full_reference(bound, prompt, 3)
    observed = restored.generate(
        input_ids=torch.tensor([prompt]),
        attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
        max_new_tokens=3,
        use_cache=True,
        do_sample=False,
        pad_token_id=0,
        eos_token_id=None,
        return_dict_in_generate=True,
        output_logits=True,
    )
    assert observed.sequences[0, len(prompt) :].tolist() == wanted
    bytes_per_token = 2 * 2 * cache_heads * 6 * 4
    for chunk in (1, 3, 21):
        generated = list(
            iter_cached_greedy(
                restored,
                prompt,
                max_new_tokens=3,
                prefill_chunk_size=chunk,
                return_logits=True,
                max_cache_bytes=bytes_per_token * (len(prompt) + 2),
            )
        )
        native = list(
            iter_cached_greedy(
                legacy,
                prompt,
                max_new_tokens=3,
                prefill_chunk_size=chunk,
                return_logits=True,
            )
        )
        assert [token.token_id for token in generated] == wanted
        assert [token.cache_bytes for token in generated] == [
            bytes_per_token * position
            for position in range(len(prompt), len(prompt) + 3)
        ]
        logits = torch.stack([token.logits for token in generated])
        torch.testing.assert_close(
            logits, torch.stack([step.logits for step in native]), atol=0, rtol=0
        )
        torch.testing.assert_close(logits, reference, atol=2e-7, rtol=1e-6)
        torch.testing.assert_close(
            logits, torch.cat(observed.logits), atol=2e-7, rtol=1e-6
        )
    with pytest.raises(ValueError, match="KV cache byte limit"):
        list(
            iter_cached_greedy(
                restored,
                prompt,
                max_new_tokens=3,
                max_cache_bytes=bytes_per_token * (len(prompt) + 2) - 1,
            )
        )
    with pytest.raises(ValueError, match="model context limit"):
        list(iter_cached_greedy(restored, prompt, max_new_tokens=1, context_size=25))
    causal = evaluate_calibrated_causal_lm(
        source,
        result.projections,
        [prompt],
        context_size=5,
        stride=3,
        workload=family,
    )
    assert causal["scored_tokens"] == len(prompt) - 1

    cfg = tmp_path / "config.json"
    local = source.config.to_dict()
    local["auto_map"] = {"AutoModelForCausalLM": "unsupported/external--runnable.Model"}
    local["trust_remote_code"] = True
    local["_attn_implementation_internal"] = "unsupported/external"
    cfg.write_text(json.dumps(local))
    _, verified = _stock_config(local)
    assert not hasattr(verified, "auto_map") and not hasattr(
        verified, "trust_remote_code"
    )
    assert verified._attn_implementation is None
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps(prompt))
    assert (
        main(
            [
                "decode",
                str(shards),
                str(cfg),
                str(tokens),
                "--max-new-tokens",
                "3",
                "--prefill-chunk-size",
                "3",
                "--max-shard-bytes",
                "1319",
            ]
        )
        == 0
    )
    stream = [json.loads(value) for value in capsys.readouterr().out.splitlines()]
    assert [step["token_id"] for step in stream] == wanted


def test_falcon_linear_binding_preserves_aliases_bias_and_qualified_source(tmp_path):
    module = pytest.importorskip("transformers.models.falcon.modeling_falcon")

    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.falcon = module.FalconLinear(8, 12, bias=True)
            self.alias = self.falcon
            self.head = nn.Linear(12, 3)

        def forward(self, rows):
            return self.head(self.falcon(input=rows) + self.alias(rows))

    source = Mixed().eval()
    with torch.no_grad():
        source.falcon.bias.copy_(torch.linspace(-0.8, 0.7, 12))
    rows = torch.sin(torch.arange(96, dtype=torch.float32)).reshape(2, 6, 8)
    native = source.falcon(input=rows)
    dense_reference = rows @ source.falcon.weight.T + source.falcon.bias
    torch.testing.assert_close(native, dense_reference, atol=0, rtol=0)
    packed = PackedProjection.from_linear(
        source.falcon, group_size=4, residual_columns=(2, 7)
    )
    direct = PackedProjection.from_weight(
        source.falcon.weight,
        bias=source.falcon.bias,
        group_size=4,
        residual_columns=(2, 7),
    )
    torch.testing.assert_close(packed(input=rows), direct(rows), atol=0, rtol=0)
    bound = deepcopy(source)
    plan = plan_projection_bindings(bound, {"falcon": packed})
    assert plan.bindings[0].paths == ("alias", "falcon")
    plan.apply()
    assert bound.alias is bound.falcon
    path = tmp_path / "mixed"
    save_sharded_model_checkpoint(path, bound, max_shard_bytes=133)
    restored = load_model_checkpoint(path, source)
    assert restored.alias is restored.falcon
    torch.testing.assert_close(restored(rows), bound(rows), atol=0, rtol=0)
    wrong = Mixed().eval()
    wrong.falcon = wrong.alias = nn.Linear(8, 12)
    with pytest.raises(ValueError, match="module topology"):
        load_model_checkpoint(path, wrong)
    assert type(wrong.falcon) is nn.Linear

    class Customized(module.FalconLinear):
        pass

    wrong.falcon = wrong.alias = Customized(8, 12).eval()
    with pytest.raises(TypeError, match="FalconLinear"):
        plan_projection_bindings(wrong, {"falcon": packed})
    shared = Mixed().eval()
    shared.external = module.FalconLinear(8, 12).eval()
    shared.external.weight = shared.falcon.weight
    with pytest.raises(ValueError, match="shares a parameter"):
        plan_projection_bindings(shared, {"falcon": packed})


@pytest.mark.parametrize("model_type", ["external_code", ["falcon"], None])
def test_unlisted_config_cannot_request_remote_architecture(model_type):
    with pytest.raises(ValueError, match="stock GPT-2, Llama, OPT, Falcon, or Mistral"):
        _stock_config(
            {
                "model_type": model_type,
                "trust_remote_code": True,
                "auto_map": {
                    "AutoModelForCausalLM": "unlisted/repository--module.Class"
                },
            }
        )


@pytest.mark.parametrize("attention", ["unsupported/external", "flash_attention_2"])
def test_local_decode_rejects_non_cpu_or_remote_attention(attention):
    with pytest.raises(ValueError, match="only eager or SDPA attention"):
        _stock_config({"model_type": "falcon", "attn_implementation": attention})
