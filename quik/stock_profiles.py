"""Capture decoder input statistics from a bounded local token stream."""

from dataclasses import replace

from ._stock_inputs import StockInput
from ._token_records import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
)
from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .generation import _configuration
from .model_calibration import _positive_integer
from .profile_origin import ProfileOrigin, _index
from .profiles import _DEFAULT_PROFILE_BYTES, profile_model_inputs
from .stock_blocks import StockBlockPlan
from .stock_calibration import _backbone, _inputs
from .text_preparation import _DEFAULT_OUTPUT_BYTES
from .transformers_cli import _TEMPLATE_LIMIT


def profile_stock_inputs(
    source,
    documents=None,
    *,
    context_size,
    token_split=None,
    expected_split_sha256=None,
    max_split_bytes=_DEFAULT_OUTPUT_BYTES,
    layers=None,
    blocks=None,
    smoothing_only=False,
    start_window=0,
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
    Pass token_split instead of documents to profile just the verified fit set.
    Skip start_window complete windows across document boundaries and
    collect at most max_windows more. A verified capture records exactly
    which windows contributed, including any short final windows.
    With smoothing_only, check each normalization fan-out and profile just
    its direct consumers in the selected blocks.
    The returned mapping can be saved, merged or ranked directly.
    """
    inputs = StockInput(
        documents=documents,
        token_split=token_split,
        expected_split_sha256=expected_split_sha256,
        max_split_bytes=max_split_bytes,
        max_line_bytes=max_line_bytes,
        max_document_tokens=max_document_tokens,
    )
    profiles, _ = _capture_stock_profiles(
        source,
        inputs,
        context_size=context_size,
        layers=layers,
        blocks=blocks,
        smoothing_only=smoothing_only,
        start_window=start_window,
        max_windows=max_windows,
        max_profile_bytes=max_profile_bytes,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
    )
    return profiles


def _capture_stock_profiles(
    source,
    inputs,
    *,
    context_size,
    layers,
    blocks,
    smoothing_only,
    start_window=0,
    max_windows,
    max_profile_bytes,
    max_template_bytes,
    max_tensor_bytes,
):
    from .stock_import import load_stock_model

    context_size = _positive_integer(context_size, "Profile context size")
    start_window = _index(start_window, "window start")
    max_windows = _positive_integer(max_windows, "Profile window limit")
    _index(start_window + max_windows, "window stop")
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
    counts = {"documents": 0, "tokens": 0, "windows": 0}
    with inputs.open("fit", geometry.vocabulary) as (corpus, provenance):
        profiles = profile_model_inputs(
            model,
            names,
            _inputs(corpus, context_size, counts, start_window=start_window),
            max_batches=max_windows,
            max_profile_bytes=max_profile_bytes,
            forward=_backbone,
        )
    if provenance:
        origin = ProfileOrigin(
            provenance["token_split_sha256"],
            context_size,
            ((start_window, start_window + counts["windows"]),),
        )
        profiles = {
            name: replace(item, origin=origin) for name, item in profiles.items()
        }
    return profiles, provenance
