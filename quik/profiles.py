"""Streaming per-feature input statistics for named CPU projections."""

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
import torch

from .model import LinearBinding, _resolve_targets
from .model_calibration import (
    _activation_input,
    _activation_tiles,
    _evaluation_mode,
    _forwards,
    _observe_inputs,
    _positive_integer,
)

_DEFAULT_PROFILE_BYTES = 64 << 20
_FEATURE_BYTES = 12


def _layer_digest(layer):
    # Domain, shape, bias presence and registered aliases are checked separately
    # through the binding. Hash parameters in their native logical order.
    digest = sha256()
    for tensor in (layer.weight, layer.bias):
        if tensor is None:
            continue
        rows = tensor.numel() // tensor.shape[-1]
        for tile in _activation_tiles(tensor.detach(), rows):
            if not torch.isfinite(tile).all():
                raise ValueError("Profile reference weights must be finite")
            values = tile.contiguous().numpy().astype("<f4", copy=False)
            digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


@dataclass(frozen=True)
class LayerInputProfile:
    """One layer's complete row count, absolute peaks and sums of squares.

    The retained vectors are immutable little-endian bytes. Accessors return
    independent CPU tensors so callers can edit them without altering the
    profile or other consumers.
    """

    binding: LinearBinding
    calls: int
    rows: int
    parameter_sha256: str
    _peak_bytes: bytes = field(repr=False)
    _square_bytes: bytes = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.binding, LinearBinding):
            raise TypeError("A profile requires a linear binding")
        width = _positive_integer(self.binding.inputs, "Profile input width")
        for value, label in ((self.calls, "calls"), (self.rows, "rows")):
            if type(value) is not int or not 0 < value < 1 << 63:
                raise ValueError(f"Profile {label} must be a positive int64")
        if (
            not isinstance(self.parameter_sha256, str)
            or len(self.parameter_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.parameter_sha256)
        ):
            raise ValueError("Expected a lowercase parameter SHA-256")
        if (
            not isinstance(self._peak_bytes, bytes)
            or len(self._peak_bytes) != width * 4
            or not isinstance(self._square_bytes, bytes)
            or len(self._square_bytes) != width * 8
        ):
            raise ValueError("Invalid input profile vector size")
        peak = np.frombuffer(self._peak_bytes, dtype="<f4")
        squares = np.frombuffer(self._square_bytes, dtype="<f8")
        if (
            not np.isfinite(peak).all()
            or not np.isfinite(squares).all()
            or (peak < 0).any()
        ):
            raise ValueError("Input profile values must be finite and nonnegative")
        lower = np.square(peak, dtype=np.float64)
        if (squares < lower).any() or (squares > lower * self.rows * (1 + 1e-10)).any():
            raise ValueError("Inconsistent peak and square-sum vectors")

    @property
    def payload_bytes(self):
        return len(self._peak_bytes) + len(self._square_bytes)

    @property
    def peaks(self):
        """Absolute maxima as a fresh FP32 tensor."""
        return torch.from_numpy(
            np.frombuffer(self._peak_bytes, dtype="<f4").astype(np.float32)
        )

    @property
    def square_sums(self):
        return torch.from_numpy(
            np.frombuffer(self._square_bytes, dtype="<f8").astype(np.float64)
        )

    @property
    def rms(self):
        """Root mean square of each feature over every observed row."""
        return self.square_sums.div_(self.rows).sqrt_()


class _ProfileCollector:
    def __init__(self, binding, layer):
        self.binding = binding
        self.digest = _layer_digest(layer)
        self.calls = self.observed = 0
        self.peaks = torch.zeros(binding.inputs, dtype=torch.float32, device="cpu")
        self.squares = torch.zeros(binding.inputs, dtype=torch.float64, device="cpu")

    def capture(self, module, args, kwargs):
        tensor, count, label = _activation_input(self.binding, args, kwargs)
        for tile in _activation_tiles(tensor, count):
            peak = tile.abs().amax(0)
            if not torch.isfinite(peak).all():
                raise ValueError(f"{label} contains non-finite input profile rows")
            torch.maximum(self.peaks, peak, out=self.peaks)
            # Widen before squaring, including FP32 subnormals and maxima.
            self.squares.add_(tile.double().square_().sum(0))
        self.calls += 1
        self.observed += count

    def finish(self, layer):
        if _layer_digest(layer) != self.digest:
            raise ValueError(
                f"Parameters of {self.binding.name!r} changed during input profiling"
            )
        return LayerInputProfile(
            self.binding,
            self.calls,
            self.observed,
            self.digest,
            self.peaks.numpy().astype("<f4", copy=False).tobytes(),
            self.squares.numpy().astype("<f8", copy=False).tobytes(),
        )


@torch.no_grad()
def profile_model_inputs(
    model,
    layers,
    batches,
    *,
    max_batches=32,
    max_profile_bytes=_DEFAULT_PROFILE_BYTES,
    forward=None,
):
    """Observe all rows of selected CPU inputs with bounded retained statistics.

    Supply one registered path per projection, including a single path for a
    shared layer. Every call through an alias contributes rows to the same
    profile. The limit covers the two final vectors per layer. Temporary tiles
    and model activations are outside this allowance.
    """
    if isinstance(layers, str):
        raise TypeError("Expected a collection of layer paths")
    names = tuple(layers)
    if not names:
        raise ValueError("Select at least one layer to profile")
    max_batches = _positive_integer(max_batches, "Profile batch limit")
    capacity = _positive_integer(max_profile_bytes, "Profile byte limit")
    forward = _forwards if forward is None else forward
    if not callable(forward):
        raise TypeError("Profile forward must be callable")
    with _evaluation_mode(model):
        _, targets = _resolve_targets(model, names)
        required = sum(binding.inputs * _FEATURE_BYTES for binding, _ in targets)
        if required > capacity:
            raise ValueError(
                f"Input profiles require {required} bytes, above the {capacity}-byte limit"
            )
        capture = {
            binding.name: _ProfileCollector(binding, layer)
            for binding, layer in targets
        }
        _observe_inputs(
            model, targets, capture, batches, max_batches=max_batches, forward=forward
        )
        return {
            binding.name: capture.pop(binding.name).finish(layer)
            for binding, layer in targets
        }
