"""Identify the exact fit windows contributing to decoder input statistics."""

from dataclasses import dataclass, field
from heapq import merge

from ._shards import _valid_hash


def _index(value, name):
    if type(value) is not int or not 0 <= value < 1 << 63:
        raise ValueError(f"Profile {name} must be a nonnegative int64")
    return value


@dataclass(frozen=True)
class ProfileOrigin:
    """Ranges of disjoint windows in the fit role of one token split.

    Number windows from zero in document order. Each range includes its
    start and excludes its stop. Empty documents have no windows. The
    final short window of each nonempty document counts as one window.
    The optional model digest binds every layer in the source decoder,
    including embeddings and earlier blocks that affect later inputs.
    """

    token_split_sha256: str
    context_size: int
    window_ranges: tuple[tuple[int, int], ...]
    model_sha256: str | None = None
    _windows: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not _valid_hash(self.token_split_sha256):
            raise ValueError("Expected a lowercase token split SHA-256")
        if self.model_sha256 is not None and not _valid_hash(self.model_sha256):
            raise ValueError("Expected a lowercase profile model SHA-256")
        if not _index(self.context_size, "context size"):
            raise ValueError("Profile context size must be positive")
        if not isinstance(self.window_ranges, tuple) or not self.window_ranges:
            raise ValueError("Expected a nonempty tuple of profile window ranges")
        previous = -1
        total = 0
        for pair in self.window_ranges:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("Expected a profile window range pair")
            start = _index(pair[0], "window start")
            stop = _index(pair[1], "window stop")
            if start <= previous or start >= stop:
                raise ValueError("Expected sorted, separate, nonempty profile ranges")
            previous = stop
            total += stop - start
        object.__setattr__(self, "_windows", total)

    @property
    def windows(self):
        """Number of covered windows, excluding any gaps."""
        return self._windows

    def as_dict(self):
        """Emit JSON-compatible provenance without dataset paths or raw IDs."""
        data = {
            "token_split_sha256": self.token_split_sha256,
            "token_split_role": "fit",
            "context_size": self.context_size,
            "window_ranges": [list(pair) for pair in self.window_ranges],
        }
        if self.model_sha256 is not None:
            data["model_sha256"] = self.model_sha256
        return data

    @classmethod
    def from_dict(cls, data):
        """Read only the canonical shape of a fit-window record."""
        fields = {
            "token_split_sha256",
            "token_split_role",
            "context_size",
            "window_ranges",
        }
        if not isinstance(data, dict):
            raise ValueError("Invalid fit profile origin")
        if "model_sha256" in data:
            fields.add("model_sha256")
            if data["model_sha256"] is None:
                raise ValueError("Missing profile model SHA-256")
        if set(data) != fields or data["token_split_role"] != "fit":
            raise ValueError("Invalid fit profile origin")
        ranges = data["window_ranges"]
        if not isinstance(ranges, list) or any(
            not isinstance(pair, list) for pair in ranges
        ):
            raise ValueError("Expected an array of profile window ranges")
        return cls(
            data["token_split_sha256"],
            data["context_size"],
            tuple(map(tuple, ranges)),
            data.get("model_sha256"),
        )

    def combine(self, other):
        """Union disjoint ranges and reject repeated observations."""
        if not isinstance(other, ProfileOrigin):
            raise TypeError("Expected another ProfileOrigin")
        if self.token_split_sha256 != other.token_split_sha256:
            raise ValueError("Input profiles use different token splits")
        if self.model_sha256 != other.model_sha256:
            raise ValueError("Input profiles use different source model identities")
        if self.context_size != other.context_size:
            raise ValueError("Input profiles use different context sizes")
        ranges = []
        for start, stop in merge(self.window_ranges, other.window_ranges):
            if ranges and start < ranges[-1][1]:
                raise ValueError(f"Input profile windows overlap at index {start}")
            if ranges and start == ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], stop)
            else:
                ranges.append((start, stop))
        return ProfileOrigin(
            self.token_split_sha256, self.context_size, tuple(ranges), self.model_sha256
        )
