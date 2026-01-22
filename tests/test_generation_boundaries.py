import json
from copy import deepcopy

import pytest
import torch

from slatequant import (
    PackedProjection,
    iter_cached_greedy,
    plan_projection_bindings,
    save_model_checkpoint,
)
from slatequant.cli import main


@pytest.fixture
def longrope_model():
    stock = pytest.importorskip("transformers.models.llama.modeling_llama")
    torch.manual_seed(0)
    config = stock.LlamaConfig(
        vocab_size=17,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        max_position_embeddings=16,
        original_max_position_embeddings=4,
        rope_theta=10.0,
        initializer_range=0.15,
        rope_scaling={
            "rope_type": "longrope",
            "short_factor": [1.0] * 4,
            "long_factor": [8.0] * 4,
            "factor": 4.0,
            "attention_factor": 1.0,
        },
        attn_implementation="eager",
    )
    return stock.LlamaForCausalLM(config).eval()


@pytest.mark.parametrize("prompt_length,chunk_size,new_tokens", [(5, 4, 1), (4, 4, 2)])
def test_longrope_rejects_mixed_scale_cache_before_forward(
    longrope_model, prompt_length, chunk_size, new_tokens
):
    called = []
    with (
        longrope_model.register_forward_pre_hook(lambda *_: called.append(True)),
        pytest.raises(ValueError, match="LongRoPE scale boundary at 4 input tokens"),
    ):
        list(
            iter_cached_greedy(
                longrope_model,
                range(1, prompt_length + 1),
                prefill_chunk_size=chunk_size,
                max_new_tokens=new_tokens,
            )
        )
    assert called == []


@pytest.mark.parametrize("prompt_length,chunk_size,new_tokens", [(3, 2, 2), (6, 5, 3)])
def test_longrope_with_a_stable_scale_matches_full_forward(
    longrope_model, prompt_length, chunk_size, new_tokens
):
    oracle = deepcopy(longrope_model)
    prefix = list(range(1, prompt_length + 1))
    observed = list(
        iter_cached_greedy(
            longrope_model,
            prefix,
            prefill_chunk_size=chunk_size,
            max_new_tokens=new_tokens,
            return_logits=True,
        )
    )
    assert len(observed) == new_tokens
    with torch.no_grad():
        for step in observed:
            batch = torch.tensor([prefix])
            expected = oracle(input_ids=batch, use_cache=False).logits[0, -1]
            torch.testing.assert_close(step.logits, expected, atol=1e-5, rtol=1e-5)
            assert step.token_id == expected.argmax().item()
            prefix.append(step.token_id)


def test_decode_reports_a_longrope_scale_change_before_output(
    longrope_model, tmp_path, capsys
):
    name = "model.layers.0.self_attn.o_proj"
    packed = PackedProjection.from_linear(
        longrope_model.get_submodule(name), bits=4, group_size=8
    )
    plan_projection_bindings(longrope_model, {name: packed}).apply()
    checkpoint = tmp_path / "model.qmc"
    config = tmp_path / "config.json"
    tokens = tmp_path / "tokens.json"
    save_model_checkpoint(checkpoint, longrope_model)
    longrope_model.config.to_json_file(config)
    tokens.write_text(json.dumps([1, 2, 3, 4]))

    with pytest.raises(SystemExit) as error:
        main(
            [
                "decode",
                str(checkpoint),
                str(config),
                str(tokens),
                "--max-new-tokens",
                "2",
            ]
        )
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "LongRoPE scale boundary at 4 input tokens" in captured.err


@pytest.fixture
def gpt2_decode_inputs(tmp_path):
    stock = pytest.importorskip("transformers.models.gpt2.modeling_gpt2")
    torch.manual_seed(0)
    model = stock.GPT2LMHeadModel(
        stock.GPT2Config(
            vocab_size=17,
            n_embd=16,
            n_layer=1,
            n_head=2,
            n_positions=16,
            initializer_range=0.3,
            scale_attn_weights=True,
            attn_implementation="eager",
        )
    ).eval()
    name = "transformer.h.0.attn.c_attn"
    packed = PackedProjection.from_linear(
        model.get_submodule(name), bits=4, group_size=8
    )
    plan_projection_bindings(model, {name: packed}).apply()
    checkpoint = tmp_path / "model.qmc"
    config = tmp_path / "config.json"
    tokens = tmp_path / "tokens.json"
    save_model_checkpoint(checkpoint, model)
    tokens.write_text(json.dumps([1, 2, 3, 4, 5]))
    settings = model.config.to_dict()
    settings["attn_implementation"] = "eager"
    config.write_text(json.dumps(settings))
    args = [
        "decode",
        str(checkpoint),
        str(config),
        str(tokens),
        "--max-new-tokens",
        "4",
    ]
    return args, config, settings


def test_decode_rejects_shape_compatible_checkpoint_configuration(
    gpt2_decode_inputs, capsys
):
    args, config, settings = gpt2_decode_inputs
    assert main(args) == 0
    assert len(capsys.readouterr().out.splitlines()) == 4

    settings["scale_attn_weights"] = False
    config.write_text(json.dumps(settings))
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Checkpoint architecture" in captured.err


def test_decode_reports_unknown_activation_as_a_config_error(
    gpt2_decode_inputs, capsys
):
    args, config, settings = gpt2_decode_inputs
    settings["activation_function"] = "unknown-test-activation"
    config.write_text(json.dumps(settings))
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Invalid stock model configuration" in captured.err
    assert "unknown-test-activation" in captured.err
