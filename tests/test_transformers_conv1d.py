from copy import deepcopy

import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    PackedProjection,
    calibrate_model,
    calibrate_model_progressively,
    calibrate_projection,
    evaluate_calibrated_causal_lm,
    load_bundle,
    load_model_checkpoint,
    plan_precision_budget,
    plan_projection_bindings,
    rank_residual_columns,
    save_bundle,
    save_model_checkpoint,
)

Conv1D = pytest.importorskip("transformers.pytorch_utils").Conv1D


class SharedConvNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = Conv1D(12, 8)
        self.alias = self.front
        self.head = nn.Linear(12, 4)

    def forward(self, rows):
        features = (self.front(x=rows) + 0.25 * self.alias(rows)).tanh()
        return self.head(features)


def test_pack_stock_conv_layout_preserves_shape_bias_and_x_keyword():
    generator = torch.Generator().manual_seed(742)
    module = Conv1D(12, 8)
    with torch.no_grad():
        module.weight.uniform_(-0.5, 0.5, generator=generator)
        module.bias.uniform_(-0.25, 0.25, generator=generator)
    geometry = {"group_size": 4, "activation_mode": "affine", "activation_bits": 4}
    direct = PackedProjection.from_linear(module, **geometry)
    oracle = PackedProjection.from_weight(module.weight.T, bias=module.bias, **geometry)
    assert (direct.shape.inputs, direct.shape.outputs) == (8, 12)
    for size in ((8,), (3, 8), (2, 3, 8)):
        rows = torch.randn(size, generator=generator)
        dense = torch.addmm(module.bias, rows.reshape(-1, 8), module.weight)
        torch.testing.assert_close(
            dense.reshape(*size[:-1], 12), module(x=rows), rtol=0, atol=0
        )
        torch.testing.assert_close(direct(x=rows), oracle(rows), rtol=0, atol=0)
    with pytest.raises(TypeError, match="single argument"):
        direct(rows, x=rows)
    with pytest.raises(TypeError, match="single argument"):
        direct(input=rows, x=rows)
    torch.testing.assert_close(direct.bias, module.bias, rtol=0, atol=0)


def test_calibration_and_progressive_checkpoint_preserve_conv1d_aliases(tmp_path):
    generator = torch.Generator().manual_seed(742)
    source = SharedConvNetwork()
    rows = [torch.randn(7, 8, generator=generator) for _ in range(2)]
    settings = {
        "front": LayerCalibrationOptions(group_size=4, keep=1, weight_method="gptq"),
        "head": LayerCalibrationOptions(group_size=4, activation_bits=4),
    }
    result = calibrate_model(source, settings, rows)
    report = result.layers["front"]
    assert report.calls == 4 and report.observed_rows == 28
    assert report.binding.paths == ("alias", "front")
    assert report.binding.source_kind == "conv1d"
    assert result.layers["head"].binding.source_kind == "linear"
    all_rows = torch.cat([batch for batch in rows for _ in range(2)])
    weight = source.front.weight.detach().T
    residual = rank_residual_columns(weight, all_rows, 1)
    oracle = calibrate_projection(
        weight,
        all_rows,
        group_size=4,
        bias=source.front.bias,
        residual_columns=residual,
        weight_method="gptq",
    ).projection
    torch.testing.assert_close(
        oracle.codes, result.projections["front"].codes, rtol=0, atol=0
    )
    assert source.training and source.front is source.alias

    fitted = calibrate_model_progressively(
        source, settings, [("front",), ("head",)], rows
    )
    assert fitted.stages[1].drift["head"].mean_squared_error > 0
    assert fitted.model.alias is fitted.model.front
    archive = tmp_path / "network.qmc"
    save_model_checkpoint(archive, fitted.model)
    template = SharedConvNetwork()
    held = torch.randn(5, 8, generator=generator)
    loaded = load_model_checkpoint(archive, template)
    torch.testing.assert_close(loaded(held), fitted.model(held), rtol=0, atol=0)
    assert loaded.front is loaded.alias
    assert template.training and type(template.alias) is Conv1D

    bundle = tmp_path / "legacy.sqpack"
    save_bundle(bundle, fitted.projections)
    bound = deepcopy(source).eval()
    plan_projection_bindings(bound, load_bundle(bundle)).apply()
    torch.testing.assert_close(bound(held), fitted.model(held), rtol=0, atol=0)

    wrong_type = SharedConvNetwork()
    wrong_type.front = wrong_type.alias = nn.Linear(8, 12)
    before = wrong_type.front.weight.detach().clone()
    with pytest.raises(ValueError, match="module topology"):
        load_model_checkpoint(archive, wrong_type)
    assert wrong_type.training and type(wrong_type.alias) is nn.Linear
    torch.testing.assert_close(wrong_type.front.weight, before, rtol=0, atol=0)

    wrong_shape = SharedConvNetwork()
    wrong_shape.front = wrong_shape.alias = Conv1D(8, 12)
    with pytest.raises(ValueError, match="projection shape or bias"):
        load_model_checkpoint(archive, wrong_shape)
    assert wrong_shape.training and wrong_shape.front is wrong_shape.alias


def test_conv1d_module_preflight_rejects_subclasses_and_tied_parameters():
    source = nn.Sequential(Conv1D(12, 8), Conv1D(12, 8)).eval()
    packed = PackedProjection.from_linear(source[0], group_size=4)
    source[1].weight = source[0].weight
    with pytest.raises(ValueError, match="shares a parameter"):
        plan_projection_bindings(source, {"0": packed})
    assert source[0].weight is source[1].weight

    class CustomizedProjection(Conv1D):
        pass

    source[1] = CustomizedProjection(12, 8).eval()
    with pytest.raises(TypeError, match="plain.*Conv1D"):
        plan_projection_bindings(source, {"1": packed})
    source[0].bias = None
    with pytest.raises(ValueError, match="requires a dense float32 Conv1D bias"):
        plan_projection_bindings(source, {"0": packed})


def test_stock_gpt2_binds_budget_causal_forward_and_cached_generation(tmp_path):
    native = pytest.importorskip("transformers.models.gpt2.modeling_gpt2")
    config = native.GPT2Config(
        vocab_size=29,
        n_positions=16,
        n_embd=16,
        n_layer=1,
        n_head=2,
        tie_word_embeddings=True,
        pad_token_id=0,
        use_cache=True,
    )
    torch.manual_seed(904)
    source = native.GPT2LMHeadModel(config).eval()
    generator = torch.Generator().manual_seed(721)
    inputs = [
        torch.randint(2, config.vocab_size, (1, 9), generator=generator)
        for _ in range(4)
    ]
    fit, rank, held, decode = inputs
    names = ("transformer.h.0.attn.c_attn", "transformer.h.0.mlp.c_proj")
    options = {
        name: {
            label: LayerCalibrationOptions(
                bits=int(label[-1]),
                activation_mode="affine",
                group_size=8,
            )
            for label in ("w4", "w8")
        }
        for name in names
    }
    projections = {
        name: PackedProjection.from_linear(source.get_submodule(name), group_size=8)
        for name in names
    }
    bound = deepcopy(source)
    plan_projection_bindings(bound, projections).apply()
    preflight = tmp_path / "baseline.qmc"
    save_model_checkpoint(preflight, bound)
    result = plan_precision_budget(
        source,
        options,
        [fit],
        [rank],
        max_model_bytes=99_000,
        max_checkpoint_bytes=preflight.stat().st_size,
        workload="stock-gpt2",
        search="joint",
        ranking_metric="logit_kl",
        output=lambda response: response.logits,
    )
    assert result.status == "selected" and result.search_complete
    assert result.allocation == dict.fromkeys(names, "w4")
    assert source.transformer.wte.weight is source.lm_head.weight
    assert type(source.get_submodule(names[0])) is Conv1D
    selected = tmp_path / "selected.qmc"
    save_model_checkpoint(selected, result.model)
    assert selected.stat().st_size == result.measured_checkpoint_bytes
    restored = load_model_checkpoint(selected, native.GPT2LMHeadModel(config))
    assert restored.transformer.wte.weight is restored.lm_head.weight
    torch.testing.assert_close(
        restored(held).logits, result.model(held).logits, rtol=0, atol=0
    )
    paired = evaluate_calibrated_causal_lm(
        source,
        result.projections,
        [held[0]],
        workload="stock-gpt2",
        context_size=6,
        stride=3,
    )
    assert paired["scored_tokens"] == torch.numel(held) - 1

    decoding = {
        "max_new_tokens": 2,
        "do_sample": False,
        "eos_token_id": None,
        "pad_token_id": 0,
    }
    wanted = result.model.generate(decode[:, :4], **decoding)
    actual = restored.generate(decode[:, :4], **decoding)
    assert actual.shape == (1, 6)
    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
