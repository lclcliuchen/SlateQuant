"""Fold a common input scale into a decoder normalization and its consumers."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .generation import _configuration
from .model import _projection_input, _projection_weight, _resolve_targets
from .model_calibration import _activation_tiles
from .profiles import _FEATURE_BYTES, _check_reference
from .smoothing import _absolute_extrema, _factors, _smoothing_statistics
from .stock_blocks import _LAYOUTS, StockBlockPlan
from .stock_calibration import _backbone
from .stock_import import load_stock_model
from .transformers_cli import _TEMPLATE_LIMIT


@dataclass(frozen=True)
class StockSmoothingGroup:
    """All projections that receive the same normalized activation."""

    block: int
    normalization: str
    projections: tuple[str, ...]


def _normalization_layout(config):
    # Each consumer index refers to the architecture's StockBlockPlan order.
    if config.model_type in ("llama", "mistral"):
        return (
            ("input_layernorm", (0, 1, 2)),
            ("post_attention_layernorm", (4, 5)),
        )
    if config.model_type == "gpt2":
        return (("ln_1", (0,)), ("ln_2", (2,)))
    if config.model_type == "opt":
        if not config.do_layer_norm_before:
            raise ValueError("OPT smoothing requires pre-normalized decoder blocks")
        return (("self_attn_layer_norm", (0, 1, 2)), ("final_layer_norm", (4,)))
    if config.model_type != "falcon":
        raise ValueError("Unknown normalization layout")
    if not config.parallel_attn:
        if config.new_decoder_architecture:
            raise ValueError("Unsupported sequential Falcon normalization layout")
        return (("input_layernorm", (0,)), ("post_attention_layernorm", (2,)))
    if config.new_decoder_architecture:
        count = getattr(config, "num_ln_in_parallel_attn", None)
        if count is None or count == 2:
            return (("ln_attn", (0,)), ("ln_mlp", (2,)))
        if count != 1:
            raise ValueError("Expected one or two Falcon normalization layers")
    return (("input_layernorm", (0, 2)),)


def stock_smoothing_groups(config, *, blocks=None):
    """List shared normalization inputs in block order before profiling.

    Only projections that read the unmodified normalization output are eligible.
    Every listed consumer needs the same input factor. The attention output,
    MLP output, embeddings and prediction head remain outside these groups.
    """
    plan = StockBlockPlan(blocks=None if blocks is None else tuple(blocks))
    indices = plan.indices(config)
    prefix, paths = _LAYOUTS[config.model_type]
    layout = _normalization_layout(config)
    groups = []
    for block in indices:
        base = f"{prefix}.{block}."
        for normalization, consumers in layout:
            groups.append(
                StockSmoothingGroup(
                    block,
                    base + normalization,
                    tuple(base + paths[i] for i in consumers),
                )
            )
    return tuple(groups)


@torch.no_grad()
def _verify_fanouts(model, groups):
    """Check actual CPU module wiring with one short decoder pass."""
    geometry = _configuration(model.config, 4)
    tokens = torch.arange(min(2, geometry.context, geometry.vocabulary), device="cpu")[
        None
    ]
    selected = tuple(sorted({group.block for group in groups}))
    projections = StockBlockPlan(blocks=selected).groups(model.config)
    produced, consumed = {}, {}

    def record_norm(name):
        def remember(module, args, output):
            if name in produced or not torch.is_tensor(output):
                raise ValueError(f"Expected one tensor from normalization {name!r}")
            produced[name] = output

        return remember

    def record_projection(name):
        def remember(module, args, kwargs):
            if name in consumed:
                raise ValueError(f"Repeated projection in smoothing probe: {name!r}")
            consumed[name] = _projection_input(args, kwargs)

        return remember

    with ExitStack() as hooks:
        for group in groups:
            name = group.normalization
            hook = model.get_submodule(name).register_forward_hook(record_norm(name))
            hooks.callback(hook.remove)
        for block in projections:
            for name in block:
                hook = model.get_submodule(name).register_forward_pre_hook(
                    record_projection(name), with_kwargs=True
                )
                hooks.callback(hook.remove)
        _backbone(model, tokens)

    for group in groups:
        values = produced.get(group.normalization)
        if values is None:
            raise ValueError(
                f"Missing output from normalization {group.normalization!r}"
            )
        readers = {name for name, value in consumed.items() if value is values}
        if readers != set(group.projections):
            raise ValueError(
                f"Unexpected consumers of normalization {group.normalization!r}"
            )
    return tokens.numel()


@dataclass(frozen=True)
class StockSmoothingPlan:
    """A checked trace and the exact input statistics needed for folding."""

    model_type: str
    groups: tuple[StockSmoothingGroup, ...]
    probe_tokens: int
    profile_bytes: int

    @property
    def layers(self):
        return tuple(name for group in self.groups for name in group.projections)


def _norm_parameters(norm, width, name):
    weight = getattr(norm, "weight", None)
    bias = getattr(norm, "bias", None)
    values = (weight,) if bias is None else (weight, bias)
    for tensor in values:
        if (
            not isinstance(tensor, torch.nn.Parameter)
            or tensor.shape != (width,)
            or tensor.dtype != torch.float32
            or tensor.device.type != "cpu"
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Expected finite normalization parameters for {name!r}")
    return values


def _checked_plan(model, blocks):
    groups = stock_smoothing_groups(model.config, blocks=blocks)
    names = [name for group in groups for name in group.projections]
    paths, targets = _resolve_targets(model, names)
    found = {spec.name: (spec, layer) for spec, layer in targets}
    if any(len(spec.paths) != 1 for spec, _ in targets):
        raise ValueError("Smoothing requires independently registered projections")
    for group in groups:
        inputs = {found[name][0].inputs for name in group.projections}
        if len(inputs) != 1:
            raise ValueError(
                f"Inconsistent projection widths for {group.normalization!r}"
            )
        norm = paths.get(group.normalization)
        _norm_parameters(norm, inputs.pop(), group.normalization)
    tokens = _verify_fanouts(model, groups)
    size = sum(spec.inputs * _FEATURE_BYTES for spec, _ in targets)
    return StockSmoothingPlan(model.config.model_type, groups, tokens, size), found


@torch.no_grad()
def inspect_stock_smoothing(
    source,
    *,
    blocks=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Check normalized input routing before reading any calibration documents."""
    model = load_stock_model(
        source, max_template_bytes=max_template_bytes, max_tensor_bytes=max_tensor_bytes
    )
    plan, _ = _checked_plan(model, blocks)
    return plan


def _shared_statistics(model, group, targets, profiles, max_factor):
    """Pool all consumer weight extrema and check that each saw the same inputs."""
    primary = None
    for name in group.projections:
        if name not in profiles:
            raise ValueError(f"Missing smoothing profile for {name!r}")
        spec, layer = targets[name]
        profile = profiles[name]
        _check_reference(spec, layer, profile)
        if primary is None:
            primary = profile
            statistics = primary.statistics_sha256
            w_peak = torch.zeros(spec.inputs, dtype=torch.float64, device="cpu")
            w_min = torch.full_like(w_peak, torch.inf)
        elif profile.statistics_sha256 != statistics:
            raise ValueError(f"Different input statistics for {group.normalization!r}")
        weight = _projection_weight(layer, spec.source_kind)
        for tile in _activation_tiles(weight.detach(), spec.outputs):
            high, low = _absolute_extrema(tile)
            torch.maximum(w_peak, high, out=w_peak)
            torch.minimum(w_min, low, out=w_min)
    norm = model.get_submodule(group.normalization)
    coefficients = _norm_parameters(norm, primary.binding.inputs, group.normalization)
    norm_peak, norm_min = _absolute_extrema(torch.stack(coefficients).detach())
    activation_peak = primary.peaks.double()
    # Archives retain activation peaks and energy, but no minimum magnitude.
    # Protect both the observed peaks and each nonzero stored coefficient.
    minimum = activation_peak.masked_fill(activation_peak == 0, torch.inf)
    return _smoothing_statistics(
        activation_peak,
        torch.minimum(norm_min, minimum),
        w_peak,
        w_min,
        max_factor,
        divisor_peak=norm_peak,
    )


def _channel_scales(statistics, alpha, scale_mode):
    values = _factors(statistics, alpha)
    if scale_mode == "continuous":
        return values
    if scale_mode != "power-of-two":
        raise ValueError("Scale mode must be continuous or power-of-two")
    # Prefer exact exponent changes when both products stay in the normal
    # range. Every legal interval contains the identity scale.
    exponents = torch.log2(values.double()).round()
    lower = torch.log2(statistics.lower).ceil()
    upper = torch.log2(statistics.upper).floor()
    powers = torch.exp2(exponents.clamp(min=lower, max=upper))
    inside = (powers >= statistics.lower) & (powers <= statistics.upper)
    return torch.where(inside, powers, 1.0).float()
