"""Capture decoder input statistics from a bounded local token stream."""

from contextlib import closing

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .generation import _configuration
from .model_calibration import _positive_integer
from .profiles import _DEFAULT_PROFILE_BYTES, profile_model_inputs
from .stock_blocks import StockBlockPlan
from .stock_calibration import _backbone, _inputs
from .stock_evaluation import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
    iter_stock_token_documents,
)
from .transformers_cli import _TEMPLATE_LIMIT


def profile_stock_inputs(
    source,
    documents,
    *,
    context_size,
    layers=None,
    blocks=None,
    smoothing_only=False,
    max_windows=32,
    max_profile_bytes=_DEFAULT_PROFILE_BYTES,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Profile named backbone layers, selected blocks or all decoder blocks.

    Read token documents in disjoint windows, preserving short tails. Every
    input token contributes to the statistics, including unscored prompts.
    With smoothing_only, check each normalization fan-out and profile just
    its direct consumers in the selected blocks.
    The returned mapping can be saved, merged or ranked directly.
    """
    from .stock_import import load_stock_model

    context_size = _positive_integer(context_size, "Profile context size")
    max_windows = _positive_integer(max_windows, "Profile window limit")
    max_profile_bytes = _positive_integer(max_profile_bytes, "Profile byte limit")
    if not isinstance(smoothing_only, bool):
        raise TypeError("smoothing_only must be a boolean")
    if layers is not None:
        if smoothing_only:
            raise ValueError("Smoothing profiles require a block selection")
        if blocks is not None:
            raise ValueError("Choose named layers or decoder blocks")
        if isinstance(layers, str):
            raise TypeError("Expected a collection of layer paths")
        names = tuple(layers)
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError("Select at least one named backbone layer")
        if len(set(names)) != len(names):
            raise ValueError("Profile layer paths must be distinct")
    else:
        plan = StockBlockPlan(blocks=None if blocks is None else tuple(blocks))
    model = load_stock_model(
        source, max_template_bytes=max_template_bytes, max_tensor_bytes=max_tensor_bytes
    )
    geometry = _configuration(model.config, 4)
    if context_size > geometry.context:
        raise ValueError(
            f"Profile context exceeds the model limit of {geometry.context}"
        )
    if smoothing_only:
        from .stock_smoothing import _checked_plan

        selection, _ = _checked_plan(model, plan.blocks)
        names = selection.layers
    elif layers is None:
        names = tuple(name for group in plan.groups(model.config) for name in group)
    prefix = model.base_model_prefix + "."
    if any(not name.startswith(prefix) for name in names):
        raise ValueError(f"Profiling requires backbone layers under {prefix!r}")
    with closing(
        iter_stock_token_documents(
            documents,
            max_line_bytes=max_line_bytes,
            max_document_tokens=max_document_tokens,
            vocabulary_size=geometry.vocabulary,
        )
    ) as corpus:
        return profile_model_inputs(
            model,
            names,
            _inputs(corpus, context_size, {"documents": 0, "tokens": 0}),
            max_batches=max_windows,
            max_profile_bytes=max_profile_bytes,
            forward=_backbone,
        )
