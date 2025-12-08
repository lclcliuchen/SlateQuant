"""Paired vocabulary statistics for bounded CPU decoder evaluation."""

from dataclasses import dataclass

import torch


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
