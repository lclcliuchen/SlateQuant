"""Compute exact full-vocabulary next-token metrics in bounded matrix blocks."""

from dataclasses import dataclass

import torch

from .model_calibration import _positive_integer

# Each short-lived linear output coexists with one FP64 reduction matrix.
_LOGIT_PAIR_BYTES = 4 + 8
_TARGET_TILE_ROWS = 32


def _block_capacity(max_logit_bytes):
    maximum = _positive_integer(max_logit_bytes, "Logit matrix byte limit")
    if maximum < _LOGIT_PAIR_BYTES:
        raise ValueError(f"Logit blocks need at least {_LOGIT_PAIR_BYTES} bytes")
    return maximum // _LOGIT_PAIR_BYTES


@dataclass(frozen=True)
class _BlockLayout:
    rows: int
    columns: int

    @property
    def matrix_bytes(self):
        return self.rows * self.columns * _LOGIT_PAIR_BYTES


def _block_layout(targets, vocabulary_size, max_logit_bytes):
    """Keep a few target vectors together for each vocabulary read."""
    count = _positive_integer(targets, "Target count")
    size = _positive_integer(vocabulary_size, "Vocabulary size")
    elements = _block_capacity(max_logit_bytes)
    # Avoid splitting a row unless required or it leaves at least 1,024
    # contiguous vocabulary entries per matrix multiplication.
    minimum_width = min(1024, size)
    rows = min(count, _TARGET_TILE_ROWS, max(1, elements // minimum_width))
    return _BlockLayout(rows, min(size, elements // rows))


class _VocabularyReduction:
    """Combine disjoint, ascending vocabulary slices for the same target rows.

    Keep the maximum and the sum of exponentials relative to that maximum.
    This representation preserves the normalizer even if an entire block
    has logits near the largest finite FP32 value.
    """

    def __init__(self, labels, vocabulary_size):
        size = _positive_integer(vocabulary_size, "Vocabulary size")
        if (
            labels.ndim != 1
            or labels.device.type != "cpu"
            or labels.dtype != torch.long
            or not labels.numel()
            or labels.min() < 0
            or labels.max() >= size
        ):
            raise ValueError("Expected nonempty CPU target IDs in the vocabulary")
        self.labels = labels
        self.size = size
        self._next = 0
        self._max = torch.full_like(labels, -torch.inf, dtype=torch.float64)
        self._mass = torch.zeros_like(self._max)
        self._target = torch.zeros_like(self._max)
        self._winner = torch.zeros_like(labels)

    def add(self, start, logits):
        """Consume a block once, resolving equal logits to the lowest token ID."""
        if (
            logits.device.type != "cpu"
            or logits.dtype != torch.float32
            or logits.ndim != 2
            or logits.shape[0] != len(self.labels)
            or not logits.shape[1]
            or self._next != start
            or start + logits.shape[1] > self.size
        ):
            raise ValueError(
                "Expected consecutive FP32 CPU logit columns for every target"
            )
        low, high = torch.aminmax(logits)
        if not torch.isfinite(low) or not torch.isfinite(high):
            raise ValueError("Scored logits must be finite")
        values = logits.detach().double()
        maximum, local = values.max(dim=1)
        update = maximum > self._max
        self._winner = torch.where(update, local + start, self._winner)
        current = torch.maximum(maximum, self._max)
        # Extract targets before reusing the FP64 block for exponentials.
        offset = self.labels - start
        valid = (offset >= 0) & (offset < values.shape[1])
        self._target[valid] = values[valid, offset[valid]]
        self._mass.mul_((self._max - current).exp_())
        self._mass.add_(values.sub_(current[:, None]).exp_().sum(dim=1))
        self._max = current
        self._next += logits.shape[1]

    def finish(self):
        if self._next != self.size:
            raise ValueError("Cannot score an incomplete vocabulary")
        # Subtract before adding log(mass). The opposite order loses the
        # probability of ties when the common maximum is very large.
        return (self._max - self._target) + self._mass.log(), self._winner
