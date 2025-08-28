"""Fold a common input scale into a decoder normalization and its consumers."""

from contextlib import ExitStack
from dataclasses import dataclass, field, replace

import torch

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .generation import _configuration
from .model import _projection_input, _projection_weight, _resolve_targets
from .model_calibration import _activation_tiles
from .profile_origin import ProfileOrigin
from .profile_selection import _profile_pin, _profile_source
from .profiles import _FEATURE_BYTES, _check_reference
from .smoothing import (
    _DEFAULT_FACTOR,
    _FACTOR_LIMIT,
    _absolute_extrema,
    _factors,
    _in_range,
    _rescale,
    _smoothing_statistics,
)
from .stock_blocks import _LAYOUTS, StockBlockPlan
from .stock_calibration import _backbone
from .stock_import import load_stock_model
from .stock_validation import (
    StockLogitCheck,
    StockLogitReport,
    _capture_reference,
    _compare_reference,
)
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
    expected_model_sha256=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Check normalized input routing before reading any calibration documents."""
    model = load_stock_model(
        source,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
        expected_model_sha256=expected_model_sha256,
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


@dataclass(frozen=True)
class StockScale:
    """A common per-channel factor and the evidence used to choose it."""

    group: StockSmoothingGroup
    rows: int
    statistics_sha256: str
    factors: tuple[float, ...] = field(repr=False)


@dataclass(frozen=True)
class SmoothedStockModel:
    """An owned FP32 decoder whose original layer types and paths are intact."""

    model: torch.nn.Module = field(repr=False)
    plan: StockSmoothingPlan
    alpha: float
    max_factor: float
    scale_mode: str
    scales: tuple[StockScale, ...]
    validation: StockLogitReport | None = None
    profile_origin: ProfileOrigin | None = None


class SmoothingValidationError(ValueError):
    """The transformed decoder failed its requested logit checks."""

    def __init__(self, report):
        self.report = report
        super().__init__(
            f"Smoothing validation failed over {report.scored_tokens} targets "
            f"({report.outside_tolerance} logits outside tolerance, "
            f"{report.top1_changes} changed first choices)"
        )


def _fold_group(model, group, targets, factors):
    norm = model.get_submodule(group.normalization)
    for parameter in _norm_parameters(norm, factors.numel(), group.normalization):
        parameter.copy_(_rescale(parameter, factors, folding=False))
    for name in group.projections:
        spec, layer = targets[name]
        weight = _projection_weight(layer, spec.source_kind)
        # Keep slices as views into the owner even for transposed GPT-2 weights.
        rows = max(1, (1 << 18) // spec.inputs)
        for tile in weight.split(rows, dim=0):
            tile.copy_(_rescale(tile, factors, folding=True))


@torch.no_grad()
def smooth_stock_model(
    source,
    input_profiles,
    *,
    blocks=None,
    alpha=0.5,
    max_factor=_DEFAULT_FACTOR,
    scale_mode="power-of-two",
    validation: StockLogitCheck | None = None,
    expected_model_sha256=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Balance dense model channels before fitting an integer checkpoint.

    Divide each selected normalization weight and bias by a common vector
    and multiply every directly consuming projection's input columns by it.
    Projection biases and the residual paths stay intact. Scales come from the
    original model's input statistics. Recollect profiles before using them
    for any later packing pass on the transformed model. Supply a StockLogitCheck
    to compare selected positions before and after the fold. Failed checks raise
    SmoothingValidationError with a report and do not return a transformed model.
    """
    alpha = _in_range(alpha, 0.0, 1.0, "Smoothing alpha")
    limit = _in_range(max_factor, 1.0, _FACTOR_LIMIT, "Maximum smoothing factor")
    if scale_mode not in ("continuous", "power-of-two"):
        raise ValueError("Scale mode must be continuous or power-of-two")
    if validation is not None and not isinstance(validation, StockLogitCheck):
        raise TypeError("Expected a StockLogitCheck")
    profiles, expected_model_sha256 = _profile_source(
        input_profiles, expected_model_sha256
    )
    origin = next(iter(profiles.values())).origin
    if (
        origin is not None
        and validation is not None
        and validation.token_split is not None
    ):
        validation = replace(
            validation,
            expected_split_sha256=_profile_pin(
                origin.as_dict(), validation.expected_split_sha256
            ),
        )
    model = load_stock_model(
        source,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
        expected_model_sha256=expected_model_sha256,
    )
    plan, targets = _checked_plan(model, blocks)
    scales = []
    for group in plan.groups:
        stats = _shared_statistics(model, group, targets, profiles, limit)
        factors = _channel_scales(stats, alpha, scale_mode)
        profile = profiles[group.projections[0]]
        scales.append(
            StockScale(
                group, profile.rows, profile.statistics_sha256, tuple(factors.tolist())
            )
        )
    reference = (
        _capture_reference(model, validation) if validation is not None else None
    )
    for scale in scales:
        factors = torch.tensor(scale.factors, dtype=torch.float32, device="cpu")
        _fold_group(model, scale.group, targets, factors)
    _verify_fanouts(model, plan.groups)
    report = None
    if reference is not None:
        report = _compare_reference(model, reference)
        if not report.accepted:
            raise SmoothingValidationError(report)
    return SmoothedStockModel(
        model, plan, alpha, limit, scale_mode, tuple(scales), report, origin
    )
