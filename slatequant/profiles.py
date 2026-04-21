"""Streaming per-feature input statistics for named CPU projections."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
from struct import pack

import numpy as np
import torch

from ._parameter_digest import _digest_tile
from .model import _SOURCE_TYPES, LinearBinding, _projection_weight, _resolve_targets
from .model_calibration import (
    _activation_input,
    _activation_tiles,
    _evaluation_mode,
    _forwards,
    _observe_inputs,
    _positive_integer,
)
from .profile_origin import ProfileOrigin
from .projection import _residual_count

_DEFAULT_PROFILE_BYTES = 64 << 20
_FEATURE_BYTES = 12
_PROFILE_METRICS = ("peak", "rms", "weighted-peak", "weighted-rms")


def _validate_binding(binding):
    if not isinstance(binding, LinearBinding):
        raise TypeError("A profile requires a linear binding")
    if (
        not isinstance(binding.name, str)
        or not isinstance(binding.paths, tuple)
        or any(not isinstance(path, str) or not path for path in binding.paths)
        or binding.paths != tuple(sorted(set(binding.paths)))
        or binding.name not in binding.paths
        or type(binding.has_bias) is not bool
        or not isinstance(binding.source_kind, str)
        or binding.source_kind not in _SOURCE_TYPES
    ):
        raise ValueError("Invalid projection binding in input profile")
    _positive_integer(binding.inputs, "Profile input width")
    _positive_integer(binding.outputs, "Profile output width")


def _tensor_digest_state(tensor):
    if tensor is None:
        return None
    try:
        version = tensor._version
    except RuntimeError:
        return None
    return (
        tensor,
        version,
        tensor.data_ptr(),
        tensor.dtype,
        tuple(tensor.shape),
        tensor.stride(),
    )


def _same_digest_state(state, tensor):
    if state is None:
        return tensor is None
    if tensor is None:
        return False
    try:
        version = tensor._version
    except RuntimeError:
        return False
    return (
        state[0] is tensor
        and state[1] == version
        and state[2] == tensor.data_ptr()
        and state[3] == tensor.dtype
        and state[4] == tuple(tensor.shape)
        and state[5] == tensor.stride()
    )


def _layer_digest(layer):
    weight, bias = layer.weight, layer.bias
    cached = layer.__dict__.get("_input_profile_digest")
    if cached is not None and _same_digest_state(
        cached[0], weight
    ) and _same_digest_state(cached[1], bias):
        return cached[2]
    # Domain, shape, bias presence and registered aliases are checked separately
    # through the binding. Hash parameters in their native logical order.
    digest = sha256()
    for tensor in (weight, bias):
        if tensor is None:
            continue
        rows = tensor.numel() // tensor.shape[-1]
        for tile in _activation_tiles(tensor.detach(), rows):
            if not torch.isfinite(tile).all():
                raise ValueError("Profile reference weights must be finite")
            _digest_tile(digest, tile)
    result = digest.hexdigest()
    weight_state = _tensor_digest_state(weight)
    bias_state = _tensor_digest_state(bias)
    if weight_state is not None and (bias is None or bias_state is not None):
        layer.__dict__["_input_profile_digest"] = (
            weight_state,
            bias_state,
            result,
        )
    return result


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
    origin: ProfileOrigin | None = None

    def __post_init__(self):
        _validate_binding(self.binding)
        width = self.binding.inputs
        for value, label in ((self.calls, "calls"), (self.rows, "rows")):
            if type(value) is not int or not 0 < value < 1 << 63:
                raise ValueError(f"Profile {label} must be a positive int64")
        if self.origin is not None:
            if not isinstance(self.origin, ProfileOrigin):
                raise TypeError("Expected a ProfileOrigin for a verified fit profile")
            if (
                self.calls < self.origin.windows
                or not self.calls <= self.rows <= self.calls * self.origin.context_size
            ):
                raise ValueError("Inconsistent profile counts and fit windows")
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
    def statistics_sha256(self):
        """Identify equal moments across projections with different parameters.

        The digest covers the column count, calls, rows and raw vectors.
        It cannot determine whether two corpora had identical tokens.
        """
        digest = sha256(b"SQNTAP01-moments")
        digest.update(pack("<QQQ", self.binding.inputs, self.calls, self.rows))
        digest.update(self._peak_bytes)
        digest.update(self._square_bytes)
        return digest.hexdigest()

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


def _profile_set(profiles, limit):
    if not isinstance(profiles, Mapping) or not profiles:
        raise ValueError("Expected a nonempty mapping of input profiles")
    selected = {}
    used = 0
    owners = set()
    origin = None
    for name, item in profiles.items():
        if not isinstance(item, LayerInputProfile) or name != item.binding.name:
            raise ValueError("Profile keys must match their registered layer names")
        if selected and item.origin != origin:
            raise ValueError("All input profile layers must have the same origin")
        origin = item.origin
        if not owners.isdisjoint(item.binding.paths):
            raise ValueError("Multiple input profiles describe the same projection")
        owners.update(item.binding.paths)
        used += item.payload_bytes
        if used > limit:
            raise ValueError(f"Input profiles exceed the {limit}-byte limit")
        selected[name] = item
    return selected


def _weight_peaks(binding, layer):
    weight = _projection_weight(layer, binding.source_kind)
    peaks = torch.zeros(binding.inputs, dtype=torch.float32, device="cpu")
    for tile in _activation_tiles(weight, binding.outputs):
        torch.maximum(peaks, tile.abs().amax(0), out=peaks)
    return peaks


def _check_reference(binding, layer, item):
    if item.binding != binding or item.parameter_sha256 != _layer_digest(layer):
        raise ValueError(f"Input profile does not match projection {binding.name!r}")


def _profile_scores(binding, layer, item, metric):
    _check_reference(binding, layer, item)
    scores = item.rms if metric.endswith("rms") else item.peaks.double()
    if metric.startswith("weighted-"):
        scores = scores * _weight_peaks(binding, layer)
    return scores


def _profile_order(binding, layer, item, metric):
    return _profile_scores(binding, layer, item, metric).argsort(
        descending=True, stable=True
    )


@torch.no_grad()
def rank_profile_columns(model, profiles, count=0, *, fraction=0.0, metric="peak"):
    """Select floating input columns from prior full-stream observations.

    Rank by peak or RMS, optionally multiplied by the maximum absolute
    weight in each input column. Require exact target parameters and aliases.
    Ties favor lower column indices. Results are returned in input order.
    """
    if metric not in _PROFILE_METRICS:
        raise ValueError("Expected peak, rms, weighted-peak or weighted-rms")
    selected = _profile_set(profiles, float("inf"))
    result = {}
    with _evaluation_mode(model):
        _, targets = _resolve_targets(model, selected)
        for binding, layer in targets:
            keep = _residual_count(binding.inputs, count, fraction, "activation-peak")
            scores = _profile_scores(binding, layer, selected[binding.name], metric)
            if keep <= 0:
                result[binding.name] = ()
            elif keep >= binding.inputs:
                result[binding.name] = tuple(range(binding.inputs))
            else:
                order = scores.argsort(descending=True, stable=True)
                result[binding.name] = tuple(sorted(order[:keep].tolist()))
    return result


def merge_input_profiles(parts, *, max_profile_bytes=_DEFAULT_PROFILE_BYTES):
    """Pool disjoint corpus partitions in input order, one partition at a time.

    Add squared magnitudes before normalization. This gives each activation
    row equal weight even when partition lengths differ. All parts must
    reference identical named projections, aliases, parameters and biases.
    Verified inputs must cover disjoint windows of the same split at the
    same context size. Their union retains its complete range information.
    """
    limit = _positive_integer(max_profile_bytes, "Profile byte limit")
    merged = None
    for number, part in enumerate(parts, 1):
        selected = _profile_set(part, limit)
        if merged is None:
            merged = selected
            continue
        if merged.keys() != selected.keys():
            raise ValueError(f"Profile part {number} has a different layer set")
        origin = next(iter(merged.values())).origin
        incoming = next(iter(selected.values())).origin
        if (origin is None) != (incoming is None):
            raise ValueError("Cannot merge verified and unverified profile parts")
        if origin is not None:
            origin = origin.combine(incoming)
        for name, item in selected.items():
            previous = merged[name]
            if (
                previous.binding != item.binding
                or previous.parameter_sha256 != item.parameter_sha256
            ):
                raise ValueError(
                    f"Profile part {number} targets a different projection for {name!r}"
                )
            peaks = np.maximum(
                np.frombuffer(previous._peak_bytes, dtype="<f4"),
                np.frombuffer(item._peak_bytes, dtype="<f4"),
            )
            squares = np.add(
                np.frombuffer(previous._square_bytes, dtype="<f8"),
                np.frombuffer(item._square_bytes, dtype="<f8"),
            )
            merged[name] = replace(
                previous,
                origin=origin,
                rows=previous.rows + item.rows,
                calls=previous.calls + item.calls,
                _peak_bytes=peaks.astype("<f4", copy=False).tobytes(),
                _square_bytes=squares.astype("<f8", copy=False).tobytes(),
            )
    if merged is None:
        raise ValueError("Input profile merge needs at least one part")
    return merged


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
