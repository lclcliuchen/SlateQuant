"""Paired vocabulary statistics for bounded CPU decoder evaluation."""

from dataclasses import dataclass, field, fields

import torch

from ._logit_blocks import (
    _block_capacity,
    _block_layout,
    _check_head,
    _linear_block,
    _stock_hidden,
    _VocabularyReduction,
)
from .causal import _CompensatedSum
from .model_calibration import _run_batch

# During comparison the two FP64 log probabilities coexist with one
# FP64 difference. Scoring and normalization require less space.
_DISTANCE_BYTES = 3 * 8


@dataclass(frozen=True)
class _Distances:
    dense_to_packed_kl: torch.Tensor
    packed_to_dense_kl: torch.Tensor
    total_variation: torch.Tensor
    squared_hellinger: torch.Tensor
    max_probability_delta: torch.Tensor


def _row_products(a, b):
    """Row-wise dot products with no intermediate matrix of products."""
    return torch.bmm(a.unsqueeze(1), b.unsqueeze(2)).view(-1)


class _DistanceReduction:
    """Reduce one batch of target rows across the complete vocabulary."""

    def __init__(self, targets, size):
        self._size = size
        self._next = 0
        self._forward = torch.zeros(targets, device="cpu", dtype=torch.float64)
        self._reverse = torch.zeros_like(self._forward)
        self._variation = torch.zeros_like(self._forward)
        self._hellinger = torch.zeros_like(self._forward)
        self._maximum = torch.zeros_like(self._forward)

    def consume(self, start, dense, packed):
        """Consume two independent FP64 log-probability buffers in place."""
        if (
            dense.ndim != 2
            or dense.shape != packed.shape
            or dense.shape[0] != len(self._forward)
            or not dense.shape[1]
            or dense.dtype != torch.float64
            or packed.dtype != torch.float64
            or dense.device.type != "cpu"
            or packed.device.type != "cpu"
            or start != self._next
            or start + dense.shape[1] > self._size
            or dense.data_ptr() == packed.data_ptr()
        ):
            raise ValueError("Expected matching consecutive FP64 probability blocks")
        # Work in log space until subtraction. A very small probability
        # may round to zero while its log is still a finite KL contribution.
        gap = dense - packed
        dense.exp_()
        packed.exp_()
        self._forward.add_(_row_products(dense, gap))
        self._reverse.sub_(_row_products(packed, gap))
        torch.sub(dense, packed, out=gap).abs_()
        self._maximum = torch.maximum(self._maximum, gap.amax(dim=1))
        self._variation.add_(gap.sum(dim=1), alpha=0.5)
        dense.sqrt_().sub_(packed.sqrt_()).square_()
        self._hellinger.add_(dense.sum(dim=1), alpha=0.5)
        self._next += dense.shape[1]

    def finish(self):
        if self._next != self._size:
            raise ValueError("Incomplete paired vocabulary")
        if any(
            not torch.isfinite(v).all()
            for v in (
                self._forward,
                self._reverse,
                self._variation,
                self._hellinger,
                self._maximum,
            )
        ):
            raise ValueError("Non-finite vocabulary distance")
        # Clip only after summing the signed KL contributions of all tokens.
        return _Distances(
            self._forward.clamp_min(0),
            self._reverse.clamp_min(0),
            self._variation.clamp_max(1),
            self._hellinger.clamp_max(1),
            self._maximum.clamp_max(1),
        )


class _PairedHeads:
    """Reuse hidden states and repeat the head only for split vocabularies."""

    def __init__(self, max_logit_bytes):
        _block_capacity(max_logit_bytes, bytes_per_logit=_DISTANCE_BYTES)
        self.limit = int(max_logit_bytes)
        self.calls = 0
        self.peak = 0
        self.projected_rows = 0

    def _columns(self, head, rows, start, width):
        result = _linear_block(head, rows, start, width)
        self.calls += 1
        return result

    def _first_pass(self, head, inputs, labels, width):
        reduction = _VocabularyReduction(labels, head.out_features)
        for first in range(0, head.out_features, width):
            reduction.add(first, self._columns(head, inputs, first, width))
        return reduction

    def _complete_rows(self, head, inputs, labels):
        # Release the FP32 product before computing the partition function.
        # During the second head we can keep one FP64 reference matrix,
        # one working matrix and one temporary for exponentials.
        logits = self._columns(head, inputs, 0, head.out_features)
        low, high = torch.aminmax(logits)
        if not torch.isfinite(low) or not torch.isfinite(high):
            raise ValueError("Scored logits must be finite")
        values = logits.double()
        del logits
        maximum, winners = values.max(1)
        targets = values.gather(1, labels[:, None]).flatten()
        values.sub_(maximum[:, None])
        log_mass = values.exp().sum(1).log_()
        loss = (maximum - targets) + log_mass
        return (loss, winners), values.sub_(log_mass[:, None])

    def _tile(self, dense, packed, positions, labels, width):
        source, left = dense
        deployed, right = packed
        x = left.index_select(0, positions)
        y = right.index_select(0, positions)
        reducer = _DistanceReduction(len(labels), source.out_features)
        if width == source.out_features:
            first, dense_log = self._complete_rows(source, x, labels)
            second, packed_log = self._complete_rows(deployed, y, labels)
            reducer.consume(0, dense_log, packed_log)
            return first, second, reducer.finish()
        p = self._first_pass(source, x, labels, width)
        q = self._first_pass(deployed, y, labels, width)
        ref, alt = p.normalizer(), q.normalizer()
        for first in range(0, source.out_features, width):
            reducer.consume(
                first,
                ref.log_probabilities(self._columns(source, x, first, width)),
                alt.log_probabilities(self._columns(deployed, y, first, width)),
            )
        return p.finish(), q.finish(), reducer.finish()

    @torch.no_grad()
    def score(self, dense, packed, positions, labels):
        for head, hidden in (dense, packed):
            _check_head(head, hidden, positions, labels)
        size = dense[0].out_features
        if packed[0].out_features != size:
            raise ValueError("Paired heads require the same vocabulary")
        block = _block_layout(
            len(labels), size, self.limit, bytes_per_logit=_DISTANCE_BYTES
        )
        output = [
            (
                torch.empty_like(labels, dtype=torch.float64),
                torch.empty_like(labels),
                size,
            )
            for _ in range(2)
        ]
        changes = _Distances(
            *(torch.empty_like(labels, dtype=torch.float64) for _ in fields(_Distances))
        )
        with torch.autocast("cpu", enabled=False):
            for row in range(0, len(labels), block.rows):
                selection = slice(row, row + block.rows)
                p, q, distances = self._tile(
                    dense,
                    packed,
                    positions[selection],
                    labels[selection],
                    block.columns,
                )
                for target, values in zip(output, (p, q)):
                    target[0][selection], target[1][selection] = values
                for entry in fields(changes):
                    getattr(changes, entry.name)[selection] = getattr(
                        distances, entry.name
                    )
        self.peak = max(self.peak, block.matrix_bytes)
        self.projected_rows += (2 if block.columns == size else 4) * len(labels)
        return output[0], output[1], changes

    def report(self):
        return {
            "max_logit_bytes": self.limit,
            "peak_logit_bytes": self.peak,
            "head_blocks": self.calls,
            "projected_rows": self.projected_rows,
        }


@dataclass
class _Metric:
    total: _CompensatedSum = field(default_factory=_CompensatedSum)
    maximum: float = -1.0
    location: dict | None = None

    def update(self, values, positions, document, start):
        self.total.add(values.sum().item())
        peak, index = values.max(0)
        if peak.item() > self.maximum:
            self.maximum = peak.item()
            self.location = {
                "document": document,
                "window_start": start,
                "target": start + positions[index].item() + 1,
            }

    def report(self, count):
        return {
            "mean": self.total.total / count,
            "maximum": self.maximum,
            "first_maximum": self.location,
        }


class _DistanceSummary:
    """Accumulate target-weighted distances without retaining logits or token IDs."""

    def __init__(self):
        self._metrics = {item.name: _Metric() for item in fields(_Distances)}
        self.count = 0

    def update(self, values, positions, *, document, start):
        for name, metric in self._metrics.items():
            metric.update(getattr(values, name), positions, document, start)
        self.count += len(positions)

    def report(self):
        if not self.count:
            raise ValueError("No paired vocabulary rows were scored")
        return {
            "scored_tokens": self.count,
            **{
                name: metric.report(self.count)
                for name, metric in self._metrics.items()
            },
        }


def _decoder_states(model, window, name, index):
    hidden = _run_batch(model, window, _stock_hidden, f"{name} decoder backbone", index)
    return model.get_output_embeddings(), hidden


class _DistributionScorer:
    """Run each backbone once per scored window and retain only row statistics."""

    def __init__(self, max_logit_bytes):
        self.heads = _PairedHeads(max_logit_bytes)
        self.summary = _DistanceSummary()

    def __call__(self, dense, packed, window, positions, labels, index, document):
        return self.compare(
            _decoder_states(dense, window, "Dense", index),
            _decoder_states(packed, window, "Packed", index),
            positions,
            labels,
            document=document,
            start=window.start,
        )

    def compare(self, source, deployed, positions, labels, *, document, start):
        """Reuse a source forward pass across candidates from one window."""
        reference, candidate, changes = self.heads.score(
            source, deployed, positions, labels
        )
        self.summary.update(changes, positions, document=document, start=start)
        return reference, candidate
