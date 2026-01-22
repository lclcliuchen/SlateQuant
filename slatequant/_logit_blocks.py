"""Compute exact full-vocabulary next-token metrics in bounded matrix blocks."""

from dataclasses import dataclass

import torch

from .model_calibration import _positive_integer, _run_batch

# Each short-lived linear output coexists with one FP64 reduction matrix.
_LOGIT_PAIR_BYTES = 4 + 8
_TARGET_TILE_ROWS = 32


def _block_capacity(max_logit_bytes, *, bytes_per_logit=_LOGIT_PAIR_BYTES):
    maximum = _positive_integer(max_logit_bytes, "Logit matrix byte limit")
    width = _positive_integer(bytes_per_logit, "Concurrent logit storage")
    if maximum < width:
        raise ValueError(f"Logit blocks need at least {width} bytes")
    return maximum // width


@dataclass(frozen=True)
class _BlockLayout:
    rows: int
    columns: int
    bytes_per_logit: int = _LOGIT_PAIR_BYTES

    @property
    def matrix_bytes(self):
        return self.rows * self.columns * self.bytes_per_logit


def _block_layout(
    targets, vocabulary_size, max_logit_bytes, *, bytes_per_logit=_LOGIT_PAIR_BYTES
):
    """Keep a few target vectors together for each vocabulary read."""
    count = _positive_integer(targets, "Target count")
    size = _positive_integer(vocabulary_size, "Vocabulary size")
    elements = _block_capacity(max_logit_bytes, bytes_per_logit=bytes_per_logit)
    # Avoid splitting a row unless required or it leaves at least 1,024
    # contiguous vocabulary entries per matrix multiplication.
    minimum_width = min(1024, size)
    rows = min(count, _TARGET_TILE_ROWS, max(1, elements // minimum_width))
    return _BlockLayout(rows, min(size, elements // rows), int(bytes_per_logit))


def _check_labels(labels, size):
    if (
        labels.ndim != 1
        or labels.device.type != "cpu"
        or labels.dtype != torch.long
        or not labels.numel()
        or labels.min() < 0
        or labels.max() >= size
    ):
        raise ValueError("Expected nonempty CPU target IDs in the vocabulary")


@dataclass(frozen=True)
class _LogNormalizer:
    maximum: torch.Tensor
    log_mass: torch.Tensor

    def log_probabilities(self, logits):
        """Normalize any group of columns after the complete first pass."""
        if (
            logits.ndim != 2
            or logits.shape[0] != len(self.maximum)
            or not logits.shape[1]
            or logits.device.type != "cpu"
            or logits.dtype != torch.float32
        ):
            raise ValueError("Expected FP32 CPU logits for every target row")
        low, high = torch.aminmax(logits)
        if not torch.isfinite(low) or not torch.isfinite(high):
            raise ValueError("Scored logits must be finite")
        values = logits.detach().double()
        return values.sub_(self.maximum[:, None]).sub_(self.log_mass[:, None])


class _VocabularyReduction:
    """Combine disjoint, ascending vocabulary slices for the same target rows.

    Keep the maximum and the sum of exponentials relative to that maximum.
    This representation preserves the normalizer even if an entire block
    has logits near the largest finite FP32 value.
    """

    def __init__(self, labels, vocabulary_size):
        size = _positive_integer(vocabulary_size, "Vocabulary size")
        _check_labels(labels, size)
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

    def normalizer(self):
        if self._next != self.size:
            raise ValueError("Cannot score an incomplete vocabulary")
        return _LogNormalizer(self._max, self._mass.log())

    def finish(self):
        stats = self.normalizer()
        # Subtract before adding log(mass). The opposite order loses the
        # probability of ties when the common maximum is very large.
        return (stats.maximum - self._target) + stats.log_mass, self._winner


def _stock_hidden(model, window):
    inputs = window.input_ids.unsqueeze(0)
    with torch.autocast("cpu", enabled=False):
        hidden = model.base_model(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
    if hidden.ndim != 3 or hidden.shape[:2] != inputs.shape:
        raise ValueError("Expected a hidden state for every input token")
    return hidden[0]


def _check_head(head, hidden, positions, labels):
    if type(head) is not torch.nn.Linear:
        raise ValueError("Block scoring requires a dense linear decoder head")
    if any(
        value.device.type != "cpu" or value.dtype != torch.float32
        for value in (hidden, head.weight, head.bias)
        if value is not None
    ):
        raise ValueError("Block scoring requires FP32 CPU states and head")
    if hidden.ndim != 2 or hidden.shape[1] != head.in_features:
        raise ValueError("Hidden states do not match the decoder head")
    if (
        positions.device.type != "cpu"
        or positions.dtype != torch.long
        or positions.ndim != 1
        or not positions.numel()
        or labels.shape != positions.shape
        or positions.min() < 0
        or positions.max() >= hidden.shape[0]
    ):
        raise ValueError("Expected one valid hidden position per target")
    if head.weight.shape != (head.out_features, head.in_features) or (
        head.bias is not None and head.bias.shape != (head.out_features,)
    ):
        raise ValueError("Decoder head parameters disagree with its dimensions")
    _check_labels(labels, head.out_features)


def _linear_block(head, inputs, first, width):
    columns = slice(first, first + width)
    bias = None if head.bias is None else head.bias[columns]
    return torch.nn.functional.linear(inputs, head.weight[columns], bias)


class _HeadScorer:
    """Project only selected context rows and account for the two logit buffers."""

    def __init__(self, max_logit_bytes):
        _block_capacity(max_logit_bytes)
        self.limit = int(max_logit_bytes)
        self.peak_bytes = 0
        self.calls = 0
        self.projected_rows = 0

    def report(self):
        return {
            "max_logit_bytes": self.limit,
            "peak_logit_bytes": self.peak_bytes,
            "head_blocks": self.calls,
            "projected_rows": self.projected_rows,
        }

    def __call__(self, model, window, positions, labels, name, index):
        hidden = _run_batch(
            model, window, _stock_hidden, f"{name} decoder backbone", index
        )
        return self.score(model.get_output_embeddings(), hidden, positions, labels)

    @torch.no_grad()
    def score(self, head, hidden, positions, labels):
        _check_head(head, hidden, positions, labels)
        size = head.out_features
        block = _block_layout(len(labels), size, self.limit)
        predictions = torch.empty_like(positions)
        losses = torch.empty_like(positions, dtype=torch.float64)
        with torch.autocast("cpu", enabled=False):
            for row in range(0, len(labels), block.rows):
                selection = slice(row, row + block.rows)
                reduction = _VocabularyReduction(labels[selection], size)
                inputs = hidden.index_select(0, positions[selection])
                for first in range(0, size, block.columns):
                    # Release both matrices before starting the next multiplication.
                    reduction.add(
                        first, _linear_block(head, inputs, first, block.columns)
                    )
                    self.calls += 1
                losses[selection], predictions[selection] = reduction.finish()
        self.peak_bytes = max(self.peak_bytes, block.matrix_bytes)
        self.projected_rows += len(labels)
        return losses, predictions, size
