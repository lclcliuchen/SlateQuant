"""Model-specific normalization groups and end-to-end scale folding."""

from types import SimpleNamespace

import pytest

from quik import StockBlockPlan, stock_smoothing_groups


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
