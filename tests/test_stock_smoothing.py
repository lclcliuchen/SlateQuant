"""Model-specific normalization groups and end-to-end scale folding."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from slatequant import (
    ProfileOrigin,
    StockBlockPlan,
    inspect_stock_model,
    inspect_stock_smoothing,
    load_stock_model,
    profile_stock_inputs,
    smooth_stock_model,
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
    from slatequant.stock_smoothing import _checked_plan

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


@pytest.fixture
def profile_inputs(decoder, tmp_path):
    docs = tmp_path / "input.jsonl"
    docs.write_bytes(b"[1,2,3,4,5,6,7,8,9]\n[7, 9, 11]\n")
    return profile_stock_inputs(decoder, docs, context_size=5)


def test_weight_limits_include_all_projections_with_a_common_input(
    decoder, profile_inputs
):
    from slatequant.stock_smoothing import _checked_plan, _shared_statistics

    model = load_stock_model(decoder)
    plan, targets = _checked_plan(model, None)
    for group in plan.groups:
        statistics = _shared_statistics(model, group, targets, profile_inputs, 64)
        weights = (
            torch.cat(
                [
                    model.get_submodule(name).weight.detach()
                    for name in group.projections
                ]
            )
            .abs()
            .double()
        )
        reference = profile_inputs[group.projections[0]].peaks.double()
        assert torch.equal(statistics.activation_peak, reference)
        assert torch.equal(statistics.weight_peak, weights.amax(0))
        assert torch.equal(
            statistics.weight_minimum,
            weights.masked_fill(weights == 0, torch.inf).amin(0),
        )


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("missing", "Missing"),
        ("changed", "does not match"),
        ("calls", "Different input"),
        ("rows", "Different input"),
    ],
)
def test_shared_statistics_reject_partial_or_stale_profiles(
    decoder, profile_inputs, fault, reason
):
    from slatequant.stock_smoothing import _checked_plan, _shared_statistics

    model = load_stock_model(decoder)
    plan, targets = _checked_plan(model, None)
    group = plan.groups[0]
    name = group.projections[-1]
    if fault == "missing":
        profile_inputs.pop(name)
    elif fault == "changed":
        model.get_submodule(name).weight.detach().add_(1)
    else:
        old = profile_inputs[name]
        profile_inputs[name] = replace(old, **{fault: getattr(old, fault) + 1})
    with pytest.raises(ValueError, match=reason):
        _shared_statistics(model, group, targets, profile_inputs, 64)


@pytest.mark.parametrize("maximum", [1.0, 1.5, 3.1, 64.0, 256.0])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_discrete_scaling_respects_original_feature_bounds(maximum, alpha):
    from slatequant.smoothing import _statistics, smoothing_factors
    from slatequant.stock_smoothing import _channel_scales

    fp32 = torch.finfo(torch.float32)
    subnormal = fp32.tiny * fp32.eps
    x = torch.tensor([[0.0, 2.5, 1.2, fp32.max, subnormal, 6.0, 1.5]])
    weight = torch.tensor([[1.0, 8.0, 0.2, subnormal, fp32.max, 0.0, 0.03]])
    statistics = _statistics(weight, x, maximum)
    scales = _channel_scales(statistics, alpha, "power-of-two")
    assert torch.all(scales.double() >= statistics.lower)
    assert torch.all(scales.double() <= statistics.upper)
    assert torch.equal(scales.log2(), scales.log2().round())
    assert scales[0] == scales[5] == 1
    actual = _channel_scales(statistics, alpha, "continuous")
    assert torch.equal(
        actual, smoothing_factors(weight, x, alpha=alpha, max_factor=maximum)
    )


def test_power_of_two_scales_round_in_log_space_and_stop_inside_cap():
    from slatequant.smoothing import _statistics
    from slatequant.stock_smoothing import _channel_scales

    x = torch.tensor([[0.2, 0.38, 1.5, 2.6, 4.0, 9.0]])
    statistics = _statistics(torch.ones_like(x), x, 6)
    factors = _channel_scales(statistics, 1.0, "power-of-two")
    assert factors.tolist() == [0.25, 0.5, 2.0, 2.0, 4.0, 4.0]
    with pytest.raises(ValueError, match="Scale mode"):
        _channel_scales(statistics, 0.5, "other")


@pytest.mark.parametrize("mode", ["power-of-two", "continuous"])
def test_dense_smoothing_changes_only_consumers_and_preserves_outputs(
    decoder, profile_inputs, mode
):
    original = {file.name: file.read_bytes() for file in decoder.iterdir()}
    dense = load_stock_model(decoder)
    result = smooth_stock_model(decoder, profile_inputs, scale_mode=mode)
    assert {file.name: file.read_bytes() for file in decoder.iterdir()} == original
    assert tuple(scale.group for scale in result.scales) == result.plan.groups
    assert (
        result.model.get_input_embeddings().weight
        is result.model.get_output_embeddings().weight
    )
    changed = set()
    for scale in result.scales:
        assert scale.rows == 12
        assert (
            scale.statistics_sha256
            == profile_inputs[scale.group.projections[0]].statistics_sha256
        )
        factors = torch.tensor(scale.factors)
        assert torch.any(factors != 1)
        name = scale.group.normalization
        changed.add(f"{name}.weight")
        assert torch.equal(
            result.model.get_submodule(name).weight,
            (dense.get_submodule(name).weight.double() / factors).float(),
        )
        for name in scale.group.projections:
            changed.add(f"{name}.weight")
            assert torch.equal(
                result.model.get_submodule(name).weight,
                (dense.get_submodule(name).weight.double() * factors).float(),
            )
    for name, value in dense.state_dict().items():
        if name not in changed:
            assert torch.equal(value, result.model.state_dict()[name])
    with torch.no_grad():
        ids = torch.tensor([[17, 34, 25, 11, 16]])
        expected = dense(ids, use_cache=False).logits
        actual = result.model(ids, use_cache=False).logits
    if mode == "power-of-two":
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {"alpha": float("nan")},
        {"alpha": False},
        {"max_factor": 0.9},
        {"scale_mode": "float"},
    ],
)
def test_smoothing_settings_fail_before_reading_weights(options):
    with pytest.raises(ValueError):
        smooth_stock_model("absent", {}, **options)


def test_logit_validation_is_optional_and_returns_a_checked_result(
    decoder, profile_inputs, tmp_path
):
    from slatequant import StockLogitCheck, StockLogitReport

    source = tmp_path / "check"
    source.write_bytes(b"[9,10,11,12,13,14,15]\n[4,3,2]\n")
    check = StockLogitCheck(source, context_size=4, stride=2)
    result = smooth_stock_model(decoder, profile_inputs, validation=check)
    assert isinstance(result.validation, StockLogitReport)
    assert result.validation.accepted and result.validation.scored_tokens == 8
    assert result.validation.top1_changes == result.validation.differing_values == 0
    assert smooth_stock_model(decoder, profile_inputs).validation is None
    with pytest.raises(TypeError, match="StockLogitCheck"):
        smooth_stock_model("missing", {}, validation={})


def test_logit_gate_rejects_a_changed_projection_without_altering_the_source(
    decoder, profile_inputs, tmp_path, monkeypatch
):
    import slatequant.stock_smoothing as runtime
    from slatequant import SmoothingValidationError, StockLogitCheck

    path = tmp_path / "gate"
    path.write_bytes(b"[17,22,23,11]\n")
    before = load_stock_model(decoder).state_dict()
    original = runtime._fold_group

    def break_weight(model, group, targets, factors):
        original(model, group, targets, factors)
        model.get_submodule(group.projections[-1]).weight.zero_()

    monkeypatch.setattr(runtime, "_fold_group", break_weight)
    check = StockLogitCheck(path, context_size=4)
    with pytest.raises(SmoothingValidationError) as caught:
        smooth_stock_model(decoder, profile_inputs, validation=check)
    report = caught.value.report
    assert not report.accepted and report.max_absolute_error > 0
    assert report.outside_tolerance > 0
    assert report.scored_tokens == 3
    for name, tensor in load_stock_model(decoder).state_dict().items():
        assert torch.equal(tensor, before[name])


def test_smoothing_rechecks_the_whole_decoder_before_folding(
    decoder, tmp_path, monkeypatch
):
    import slatequant.stock_smoothing as smoothing

    pin = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    data = tmp_path / "tokens"
    data.write_bytes(b"[1,2,3,4]\n")
    profiles = profile_stock_inputs(decoder, data, context_size=4, smoothing_only=True)
    scope = ProfileOrigin("f" * 64, 4, ((0, 1),), pin)
    bound = {k: replace(v, origin=scope) for k, v in profiles.items()}
    assert inspect_stock_smoothing(
        decoder, expected_model_sha256=pin
    ) == inspect_stock_smoothing(decoder)
    assert (
        smooth_stock_model(decoder, bound, expected_model_sha256=pin).profile_origin
        == scope
    )

    def unexpected(*args):
        pytest.fail("Stale profiles reached normalization folding")

    monkeypatch.setattr(smoothing, "_fold_group", unexpected)
    with pytest.raises(ValueError, match="profile and requested model"):
        smooth_stock_model(decoder, bound, expected_model_sha256="f" * 64)
    with pytest.raises(ValueError, match="Stock model SHA-256"):
        inspect_stock_smoothing(decoder, expected_model_sha256="f" * 64)
    original = load_stock_model(decoder)
    with torch.no_grad():
        original.get_input_embeddings().weight[1, 0] += 1
    original.save_pretrained(decoder, safe_serialization=True)
    with pytest.raises(ValueError, match="Stock model SHA-256"):
        smooth_stock_model(decoder, bound)
