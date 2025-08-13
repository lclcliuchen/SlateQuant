"""Replay a bounded set of stock decoder predictions across an in-place change."""

from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import torch

from ._stock_inputs import StockInput
from ._token_records import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .causal import CausalWindow, _window_sizes, iter_causal_windows
from .evaluation import _tolerance
from .generation import _configuration
from .model_calibration import _positive_integer
from .stock_evaluation import stock_causal_forward
from .text_preparation import _DEFAULT_OUTPUT_BYTES

_DEFAULT_REFERENCE_BYTES = 64 << 20


@dataclass(frozen=True)
class StockLogitCheck:
    """Bounded next-token validation on a local JSONL document stream.

    The byte cap applies separately to retained reference tensors and the
    logits produced by any one forward pass. Absolute and relative limits
    apply to every vocabulary entry at each selected position.
    """

    documents: str | Path | None
    context_size: int
    stride: int | None = None
    max_windows: int = 32
    max_reference_bytes: int = _DEFAULT_REFERENCE_BYTES
    max_line_bytes: int = _DEFAULT_LINE_BYTES
    max_document_tokens: int = _DEFAULT_DOCUMENT_TOKENS
    atol: float = 0.0
    rtol: float = 0.0
    require_top1: bool = True
    token_split: str | Path | None = None
    expected_split_sha256: str | None = None
    max_split_bytes: int = _DEFAULT_OUTPUT_BYTES

    @classmethod
    def from_split(cls, directory, *, context_size, **options):
        """Validate held-out logits after checking all roles of a token split."""
        return cls(None, context_size, token_split=directory, **options)

    def _source(self):
        return StockInput(
            documents=self.documents,
            token_split=self.token_split,
            expected_split_sha256=self.expected_split_sha256,
            max_split_bytes=self.max_split_bytes,
            max_line_bytes=self.max_line_bytes,
            max_document_tokens=self.max_document_tokens,
        )

    def __post_init__(self):
        _window_sizes(self.context_size, self.stride)
        _positive_integer(self.max_windows, "Validation window limit")
        _positive_integer(self.max_reference_bytes, "Validation reference byte limit")
        self._source()
        _tolerance(self.atol, "Absolute logit tolerance")
        _tolerance(self.rtol, "Relative logit tolerance")
        if not isinstance(self.require_top1, bool):
            raise TypeError("require_top1 must be a boolean")


@dataclass(frozen=True)
class _ReferenceWindow:
    window: CausalWindow
    logits: torch.Tensor


@dataclass(frozen=True)
class _Reference:
    options: StockLogitCheck
    windows: int
    retained_bytes: int
    entries: tuple[_ReferenceWindow, ...]
    token_split_sha256: str | None


def _logits(model, window, vocabulary):
    scores = stock_causal_forward(model, window).logits
    if (
        scores.dtype != torch.float32
        or scores.shape != (1, len(window.input_ids), vocabulary)
        or scores.device.type != "cpu"
    ):
        raise ValueError("Validation requires one FP32 CPU logit vector per token")
    positions = window.score_mask[1:].nonzero().flatten()
    selected = scores[0].index_select(0, positions)
    if not torch.isfinite(selected).all():
        raise ValueError("Non-finite stock logits at a validation target")
    return selected


@torch.no_grad()
def _capture_reference(model, options):
    if not isinstance(options, StockLogitCheck):
        raise TypeError("Expected a StockLogitCheck")
    spec = _configuration(model.config, 4)
    if options.context_size > spec.context:
        raise ValueError("Logit validation exceeds the decoder context limit")
    entries = []
    used = seen = 0
    with options._source().open("held_out", spec.vocabulary) as (corpus, provenance):
        windows = (
            window
            for doc in corpus
            for window in iter_causal_windows(
                doc, context_size=options.context_size, stride=options.stride
            )
        )
        for window in islice(windows, options.max_windows):
            seen += 1
            targets = int(window.score_mask.sum())
            if not targets:
                continue
            length = len(window.input_ids)
            row_bytes = 4 * spec.vocabulary
            if length * row_bytes > options.max_reference_bytes:
                raise ValueError("Validation forward logits exceed the byte limit")
            # Retain IDs, the exact target mask and a compact copy of selected logits.
            used += length * (
                window.input_ids.element_size() + window.score_mask.element_size()
            )
            used += targets * row_bytes
            if used > options.max_reference_bytes:
                raise ValueError("Validation reference tensors exceed the byte limit")
            entries.append(
                _ReferenceWindow(window, _logits(model, window, spec.vocabulary))
            )
    if not entries:
        raise ValueError("Validation needs a scored next-token target")
    return _Reference(
        options, seen, used, tuple(entries), provenance.get("token_split_sha256")
    )


@dataclass(frozen=True)
class StockLogitReport:
    """Elementwise errors and decisions on the same held-out predictions."""

    windows: int
    scored_windows: int
    scored_tokens: int
    vocabulary: int
    reference_bytes: int
    atol: float
    rtol: float
    max_absolute_error: float
    differing_values: int
    outside_tolerance: int
    top1_changes: int
    require_top1: bool
    token_split_sha256: str | None = None

    @property
    def accepted(self):
        return self.outside_tolerance == 0 and (
            not self.require_top1 or self.top1_changes == 0
        )


@torch.no_grad()
def _compare_reference(model, reference):
    """Evaluate retained windows in order without touching the document file."""
    options = reference.options
    vocabulary = _configuration(model.config, 4).vocabulary
    largest = 0.0
    changes = violations = differing = scored = 0
    for entry in reference.entries:
        expected = entry.logits
        if vocabulary != expected.shape[1]:
            raise ValueError("Validation vocabulary changed after reference capture")
        result = _logits(model, entry.window, vocabulary)
        changes += int((result.argmax(-1) != expected.argmax(-1)).sum())
        scored += len(result)
        # Keep the FP64 comparison workspace independent of context length.
        for left, right in zip(result.split(16), expected.split(16)):
            baseline = right.double()
            error = (left.double() - baseline).abs_()
            largest = max(largest, error.max().item())
            differing += int(torch.count_nonzero(error))
            allowed = baseline.abs_().mul_(options.rtol).add_(options.atol)
            violations += int((error > allowed).sum())
        del result, left, right
    return StockLogitReport(
        windows=reference.windows,
        scored_windows=len(reference.entries),
        scored_tokens=scored,
        vocabulary=vocabulary,
        reference_bytes=reference.retained_bytes,
        atol=float(options.atol),
        rtol=float(options.rtol),
        max_absolute_error=largest,
        differing_values=differing,
        outside_tolerance=violations,
        top1_changes=changes,
        require_top1=options.require_top1,
        token_split_sha256=reference.token_split_sha256,
    )
