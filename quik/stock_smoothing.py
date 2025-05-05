"""Fold a common input scale into a decoder normalization and its consumers."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch

from .generation import _configuration
from .model import _projection_input
from .stock_blocks import _LAYOUTS, StockBlockPlan
from .stock_calibration import _backbone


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
