"""Model-specific normalization groups and end-to-end scale folding."""

from types import SimpleNamespace

import pytest
import torch

from quik import (
    StockBlockPlan,
    inspect_stock_smoothing,
    load_stock_model,
    profile_stock_inputs,
    stock_smoothing_groups,
)


def config(family, **kwargs):
    return SimpleNamespace(model_type=family, num_hidden_layers=3, **kwargs)


@pytest.mark.parametrize(
    ("configuration", "widths", "norms"),
    [
        (config("llama"), [3, 2], ["input_layernorm", "post_attention_layernorm"]),
        (config("mistral"), [3, 2], ["input_layernorm", "post_attention_layernorm"]),
        (config("gpt2"), [1, 1], ["ln_1", "ln_2"]),
        (
            config("opt", do_layer_norm_before=True),
            [3, 1],
            ["self_attn_layer_norm", "final_layer_norm"],
        ),
        (
            config("falcon", parallel_attn=True, new_decoder_architecture=False),
            [2],
            ["input_layernorm"],
        ),
        (
            config("falcon", parallel_attn=False, new_decoder_architecture=False),
            [1, 1],
            ["input_layernorm", "post_attention_layernorm"],
        ),
        (
            config("falcon", parallel_attn=True, new_decoder_architecture=True),
            [1, 1],
            ["ln_attn", "ln_mlp"],
        ),
        (
            config(
                "falcon",
                parallel_attn=True,
                new_decoder_architecture=True,
                num_ln_in_parallel_attn=1,
            ),
            [2],
            ["input_layernorm"],
        ),
    ],
)
def test_norm_consumer_layout_matches_backbone_and_excludes_outputs(
    configuration, widths, norms
):
    chosen = (2, 0)
    groups = stock_smoothing_groups(configuration, blocks=chosen)
    assert [len(g.projections) for g in groups] == widths * 2
    assert [g.normalization.rsplit(".", 1)[1] for g in groups] == norms * 2
    assert [g.block for g in groups] == [0] * len(norms) + [2] * len(norms)
    selected = [name for group in groups for name in group.projections]
    backbone = StockBlockPlan(blocks=chosen).groups(configuration)
    assert len(set(selected)) == len(selected)
    assert set(selected) < set(backbone[0]) | set(backbone[1])
    assert all(
        not name.endswith(
            (
                "out_proj",
                "o_proj",
                "c_proj",
                "fc2",
                "down_proj",
                "dense",
                "dense_4h_to_h",
            )
        )
        for name in selected
    )


@pytest.mark.parametrize(
    "unsupported",
    [
        config("opt", do_layer_norm_before=False),
        config("falcon", parallel_attn=False, new_decoder_architecture=True),
        config(
            "falcon",
            parallel_attn=True,
            new_decoder_architecture=True,
            num_ln_in_parallel_attn=3,
        ),
        config("unknown"),
    ],
)
def test_no_scale_group_for_unsupported_normalization(unsupported):
    with pytest.raises(ValueError):
        stock_smoothing_groups(unsupported)


def test_inspected_profile_budget_is_exact_for_planned_readers(decoder, tmp_path):
    inputs = tmp_path / "tokens.jsonl"
    inputs.write_bytes(b"[1, 2, 3]\n")
    plan = inspect_stock_smoothing(decoder, blocks=[0])
    assert plan.model_type == "llama" and plan.probe_tokens == 2
    assert len(plan.layers) == 5
    assert plan.profile_bytes == 5 * 16 * 12
    profiles = profile_stock_inputs(
        decoder,
        inputs,
        context_size=3,
        layers=plan.layers,
        max_profile_bytes=plan.profile_bytes,
    )
    assert sum(p.payload_bytes for p in profiles.values()) == plan.profile_bytes
    for group in plan.groups:
        assert (
            len({p.rows for name, p in profiles.items() if name in group.projections})
            == 1
        )
        for name in group.projections:
            assert torch.equal(
                profiles[name].peaks, profiles[group.projections[0]].peaks
            )


def test_plan_rejects_invalid_normalization_and_aliases_before_forward(decoder):
    from quik.stock_smoothing import _checked_plan

    model = load_stock_model(decoder)
    block = model.model.layers[0]
    block.input_layernorm.weight.detach()[1] = torch.inf
    with pytest.raises(ValueError, match="finite normalization"):
        _checked_plan(model, None)
    block.alias = block.self_attn.k_proj
    with pytest.raises(ValueError, match="independently registered"):
        _checked_plan(model, None)
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()
    )
