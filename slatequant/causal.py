"""Streaming next-token evaluation for local causal language models."""

from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain, islice, zip_longest
from math import exp, isfinite

import torch
from numpy import bool_
from torch.nn import functional as F

from ._model_copy import _copy_model
from .evaluation import _payload_bytes, _storage_report
from .model import plan_projection_bindings
from .model_calibration import (
    _copy_evaluation_batch,
    _evaluation_mode,
    _positive_integer,
    _run_batch,
)
from .projection import _dense_tensor, _integer

_CPU = torch.device("cpu")
_MAX_TOKEN_ID = (1 << 63) - 1
_SCORE_CHUNK = 32
_MISSING = object()


@dataclass(frozen=True)
class CausalDocument:
    """One independent token stream and an optional mask aligned to its tokens."""

    tokens: Iterable[int] | torch.Tensor
    score_mask: Iterable[bool] | torch.Tensor | None = None


@dataclass(frozen=True)
class CausalWindow:
    """A context window with a label mask aligned to one-dimensional input IDs."""

    input_ids: torch.Tensor
    score_mask: torch.Tensor
    start: int
    prefix_tokens: int


def _window_sizes(context_size, stride):
    context_size = _positive_integer(context_size, "Context size")
    if context_size < 2:
        raise ValueError("Context size must be at least two tokens")
    stride = context_size - 1 if stride is None else _positive_integer(stride, "Stride")
    if stride >= context_size:
        raise ValueError("Stride must be smaller than context size for overlap")
    return context_size, stride


def _scalar(value, label):
    if torch.is_tensor(value):
        if _dense_tensor(value, label, _CPU).ndim != 0:
            raise ValueError(f"{label} entries must be scalars")
        return value.item()
    return value


def _document_entries(document):
    tokens = document.tokens
    mask = document.score_mask
    for value, label in ((tokens, "Token stream"), (mask, "Score mask")):
        if torch.is_tensor(value) and _dense_tensor(value, label, _CPU).ndim != 1:
            raise ValueError(f"{label} must be one-dimensional")
    if mask is None:
        entries = ((token, True) for token in tokens)
    else:
        entries = zip_longest(tokens, mask, fillvalue=_MISSING)
    for raw_token, raw_score in entries:
        if raw_token is _MISSING or raw_score is _MISSING:
            raise ValueError("Score mask length must match the token stream")
        token = _integer(_scalar(raw_token, "Token ID"), "Token ID")
        if not 0 <= token <= _MAX_TOKEN_ID:
            raise ValueError("Token ID must fit a nonnegative int64")
        score = _scalar(raw_score, "Score mask")
        if not isinstance(score, (bool, bool_)):
            raise ValueError("Score mask entries must be Boolean")
        yield token, bool(score)


def iter_causal_windows(document, *, context_size, stride=None):
    """Yield bounded windows, assigning each eligible target to one window.

    The first window admits up to `context_size` tokens. Each following
    window retains `context_size - stride` predecessor tokens and admits at
    most `stride` new tokens. Retained tokens can supply context to new
    predictions. Only newly admitted targets contribute to the score.
    """
    context_size, stride = _window_sizes(context_size, stride)
    if not isinstance(document, CausalDocument):
        document = CausalDocument(document)
    entries = iter(_document_entries(document))
    window = list(islice(entries, context_size))
    start = prefix = 0
    overlap = context_size - stride
    while window:
        yield CausalWindow(
            torch.tensor([token for token, _ in window], dtype=torch.long, device=_CPU),
            torch.tensor(
                [score and i >= max(1, prefix) for i, (_, score) in enumerate(window)],
                dtype=torch.bool,
                device=_CPU,
            ),
            start,
            prefix,
        )
        if len(window) < context_size:
            return
        fresh = list(islice(entries, stride))
        if not fresh:
            return
        start += stride
        prefix = overlap
        window = window[-overlap:] + fresh


def _default_forward(model, window):
    return model(window.input_ids.unsqueeze(0))


def _default_output(result):
    if torch.is_tensor(result):
        return result
    if isinstance(result, Mapping):
        return result["logits"]
    return result.logits


@dataclass
class _CompensatedSum:
    total: float = 0.0
    correction: float = 0.0

    def add(self, value):
        adjusted = value - self.correction
        summed = self.total + adjusted
        self.correction = (summed - self.total) - adjusted
        self.total = summed


@dataclass
class _TokenMetrics:
    losses: _CompensatedSum
    correct: int = 0

    def add(self, losses, predictions, labels):
        self.losses.add(losses.sum().item())
        self.correct += int((predictions == labels).sum().item())

    def report(self, count):
        total = self.losses.total
        if not isfinite(total):
            raise ValueError("Accumulated token loss exceeded the float64 range")
        mean = total / count
        try:
            perplexity = exp(mean)
        except OverflowError:
            perplexity = None
        return {
            "scored_tokens": count,
            "negative_log_likelihood": total,
            "mean_negative_log_likelihood": mean,
            "perplexity": perplexity,
            "perplexity_overflow": perplexity is None,
            "top1_correct": self.correct,
            "top1_accuracy": self.correct / count,
        }


def _score_window(logits, window, positions, labels, name):
    tensor = _dense_tensor(logits, f"{name} logits", _CPU)
    if (
        not tensor.is_floating_point()
        or tensor.ndim != 3
        or tensor.shape[:2] != (1, len(window.input_ids))
        or tensor.shape[-1] < 1
    ):
        raise ValueError(
            f"{name} logits must have floating shape [1, window_tokens, vocabulary]"
        )
    vocab = tensor.shape[-1]
    if labels.max().item() >= vocab:
        raise ValueError(
            f"A scored token ID is outside the {name} vocabulary of {vocab}"
        )
    losses = torch.empty(len(labels), dtype=torch.float64, device=_CPU)
    predictions = torch.empty_like(labels)
    for start in range(0, len(labels), _SCORE_CHUNK):
        current = slice(start, start + _SCORE_CHUNK)
        values = tensor[0].detach().index_select(0, positions[current]).double()
        if not torch.isfinite(values).all():
            raise ValueError(f"{name} logits at scored positions must be finite")
        losses[current] = F.cross_entropy(values, labels[current], reduction="none")
        predictions[current] = values.argmax(-1)
    if not torch.isfinite(losses).all():
        raise ValueError(f"{name} token loss exceeded the float64 range")
    return losses, predictions, vocab


def _window_scorer(forward, output):
    forward = _default_forward if forward is None else forward
    output = _default_output if output is None else output
    if not callable(forward) or not callable(output):
        raise TypeError("Causal forward and output adapters must be callable")

    def score(model, window, positions, labels, name, index):
        batch = _copy_evaluation_batch(window, index)
        logits = _run_batch(
            model, batch, forward, f"{name} causal evaluation", index, output
        )
        return _score_window(logits, window, positions, labels, name)

    return score


def _registered_payload(model):
    unique = {
        id(tensor): tensor for tensor in chain(model.parameters(), model.buffers())
    }
    total = uninitialized = 0
    for tensor in unique.values():
        if tensor.device != _CPU:
            raise ValueError("Causal evaluation requires CPU model tensors")
        if torch.nn.parameter.is_lazy(tensor):
            uninitialized += 1
        else:
            total += _payload_bytes(tensor)
    return {"logical_tensor_bytes": total, "uninitialized_tensors": uninitialized}


def _bound_copy(model, projections):
    packed = _copy_model(model, operation="Packed causal evaluation")
    plan = plan_projection_bindings(packed, projections)
    plan.apply()
    storage = {}
    for binding in plan.bindings:
        dense = model.get_submodule(binding.name)
        projection = packed.get_submodule(binding.name)
        storage[binding.name] = {
            "paths": list(binding.paths),
            **_storage_report(projection, dense.weight, dense.bias),
        }
    return packed, storage


class _CausalComparison:
    def __init__(self, paired):
        self.dense = _TokenMetrics(_CompensatedSum())
        self.packed = _TokenMetrics(_CompensatedSum()) if paired else None
        self.absolute = _CompensatedSum()
        self.max_difference = 0.0
        self.agreement = 0
        self.vocab = None

    def update(self, dense, packed, labels):
        dense_losses, dense_ids, vocab = dense
        if self.vocab is not None and self.vocab != vocab:
            raise ValueError("The dense model vocabulary changed between windows")
        self.vocab = vocab
        self.dense.add(dense_losses, dense_ids, labels)
        if packed is not None:
            packed_losses, packed_ids, packed_vocab = packed
            if packed_vocab != vocab:
                raise ValueError("Dense and packed models must use the same vocabulary")
            self.packed.add(packed_losses, packed_ids, labels)
            difference = (packed_losses - dense_losses).abs()
            self.absolute.add(difference.sum().item())
            self.max_difference = max(self.max_difference, difference.amax().item())
            self.agreement += int((dense_ids == packed_ids).sum().item())

    def report(self, count):
        dense = self.dense.report(count)
        result = {"vocabulary_size": self.vocab, "dense": dense}
        if self.packed is not None:
            packed = self.packed.report(count)
            if not isfinite(self.absolute.total):
                raise ValueError(
                    "Paired token loss differences exceeded the float64 range"
                )
            result["packed"] = packed
            result["comparison"] = {
                "mean_nll_delta": packed["mean_negative_log_likelihood"]
                - dense["mean_negative_log_likelihood"],
                "mean_abs_target_nll_delta": self.absolute.total / count,
                "max_abs_target_nll_delta": self.max_difference,
                "top1_agreement_count": self.agreement,
                "top1_agreement": self.agreement / count,
            }
        return result


@torch.no_grad()
def _evaluate_windows(
    model,
    projections,
    documents,
    *,
    workload,
    context_size,
    stride,
    max_windows,
    score_window,
    packed_model=None,
    score_pair=None,
):
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    context_size, stride = _window_sizes(context_size, stride)
    if max_windows is not None:
        max_windows = _positive_integer(max_windows, "Window limit")
    documents_seen = 0

    def windows():
        nonlocal documents_seen
        for document in documents:
            documents_seen += 1
            yield from iter_causal_windows(
                document, context_size=context_size, stride=stride
            )

    unique_tokens = window_count = scored_windows = scored_tokens = 0
    model_input_tokens = reused_context = peak = 0
    comparison = _CausalComparison(projections is not None or packed_model is not None)
    with ExitStack() as evaluation:
        evaluation.enter_context(_evaluation_mode(model))
        storage = {"dense_model": _registered_payload(model)}
        packed = packed_model
        if projections is not None:
            packed, layers = _bound_copy(model, projections)
            storage["replaced_layers"] = layers
        if packed is not None:
            evaluation.enter_context(_evaluation_mode(packed))
            storage["packed_model"] = _registered_payload(packed)
        for window_count, window in enumerate(islice(windows(), max_windows), 1):
            length = len(window.input_ids)
            unique_tokens += length - window.prefix_tokens
            peak = max(peak, length)
            positions = window.score_mask[1:].nonzero().flatten()
            if not positions.numel():
                continue
            labels = window.input_ids[1:].index_select(0, positions)
            scored_windows += 1
            scored_tokens += len(labels)
            model_input_tokens += length
            reused_context += window.prefix_tokens
            if score_pair is not None:
                dense_scores, packed_scores = score_pair(
                    model,
                    packed,
                    window,
                    positions,
                    labels,
                    window_count,
                    documents_seen,
                )
            else:
                dense_scores = score_window(
                    model, window, positions, labels, "Dense", window_count
                )
                packed_scores = (
                    score_window(
                        packed,
                        window,
                        positions,
                        labels,
                        "Packed",
                        window_count,
                    )
                    if packed is not None
                    else None
                )
            comparison.update(dense_scores, packed_scores, labels)
    if scored_tokens == 0:
        raise ValueError(
            "Causal evaluation requires at least one scored next-token target"
        )
    return {
        "workload": workload,
        "context_size": context_size,
        "stride": stride,
        "overlap": context_size - stride,
        "max_windows": max_windows,
        "documents": documents_seen,
        "windows": window_count,
        "scored_windows": scored_windows,
        "input_tokens": unique_tokens,
        "scored_tokens": scored_tokens,
        "model_input_tokens_per_variant": model_input_tokens,
        "reused_context_tokens_per_variant": reused_context,
        "peak_window_tokens": peak,
        **comparison.report(scored_tokens),
        "storage": storage,
    }


def evaluate_causal_lm(
    model,
    documents,
    *,
    workload,
    context_size,
    stride=None,
    max_windows=None,
    forward=None,
    output=None,
):
    """Score next-token predictions for independent documents from one CPU model.

    `forward(model, window)` can adapt the model call. The default passes
    input IDs with a batch dimension. Outputs can be a tensor, a mapping
    with `logits`, or an object with a `logits` attribute.
    """
    return _evaluate_windows(
        model,
        None,
        documents,
        workload=workload,
        context_size=context_size,
        stride=stride,
        max_windows=max_windows,
        score_window=_window_scorer(forward, output),
    )


def evaluate_calibrated_causal_lm(
    model,
    projections,
    documents,
    *,
    workload,
    context_size,
    stride=None,
    max_windows=None,
    forward=None,
    output=None,
):
    """Compare dense and packed next-token outcomes on one stream of windows."""
    if not isinstance(projections, Mapping) or not projections:
        raise ValueError("Packed causal evaluation requires named projections")
    return _evaluate_windows(
        model,
        projections,
        documents,
        workload=workload,
        context_size=context_size,
        stride=stride,
        max_windows=max_windows,
        score_window=_window_scorer(forward, output),
    )


def compare_causal_lm(
    dense,
    packed,
    documents,
    *,
    workload,
    context_size,
    stride=None,
    max_windows=None,
    forward=None,
    output=None,
):
    """Compare two loaded CPU models on the same stream of causal windows.

    Each model receives its own copy of the window. Training flags are
    restored after evaluation, including when either forward fails.
    """
    if not isinstance(packed, torch.nn.Module):
        raise TypeError("Expected a packed torch.nn.Module")
    return _evaluate_windows(
        dense,
        None,
        documents,
        workload=workload,
        context_size=context_size,
        stride=stride,
        max_windows=max_windows,
        score_window=_window_scorer(forward, output),
        packed_model=packed,
    )
