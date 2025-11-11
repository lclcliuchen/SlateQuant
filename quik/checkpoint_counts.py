"""Count exportable precision assignments without enumerating layer products."""

from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal
from math import prod

from .checkpoint import _MANIFEST_LIMIT, _checkpoint_size


@dataclass(frozen=True)
class CheckpointBudget:
    """Inclusive byte limits and work limits for exact checkpoint counts.

    Both byte limits are optional. State and transition caps are hard
    limits. Exceeding either fails the count without returning a prefix.
    """

    max_model_bytes: int | None = None
    max_checkpoint_bytes: int | None = None
    max_states: int = 32_768
    max_transitions: int = 2_000_000

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name.endswith("_bytes"):
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError(f"{name} must be a nonnegative integer or None")
            elif type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


def _decimal(integer):
    """Keep exact counts even when clients parse JSON numbers as doubles."""
    return str(Decimal(integer))


@dataclass(frozen=True)
class _Tail:
    """Optimistic byte requirements of every unassigned projection."""

    tensors: int = 0
    metadata: int = 0
    combined: int = 0
    can_pack: bool = False
    can_retain: bool = False

    def allows(self, limits, payload, entries, packed, registered):
        if not packed and not self.can_pack:
            return False
        if (
            limits.max_model_bytes is not None
            and payload + self.tensors > limits.max_model_bytes
        ):
            return False
        # Each nonempty array saves one separator. Allow every possible
        # saving until the final choice, when the full price is exact.
        correction = 1 + int(registered or self.can_retain)
        if entries + self.metadata - correction > _MANIFEST_LIMIT:
            return False
        if limits.max_checkpoint_bytes is None:
            return True
        size = payload + entries + self.combined + _FRAMING - correction
        return size <= limits.max_checkpoint_bytes


_FRAMING = _checkpoint_size(b"", 0)


def _suffix_prices(rows):
    """At index i, bound the bytes still needed for layers i and later."""
    suffixes = [_Tail()]
    for row in reversed(rows):
        tail = suffixes[-1]
        suffixes.append(
            _Tail(
                tail.tensors + min(c.tensor_bytes for c in row),
                tail.metadata + min(c.entry_bytes for c in row),
                tail.combined + min(c.tensor_bytes + c.entry_bytes for c in row),
                tail.can_pack or any(c.packed for c in row),
                tail.can_retain or any(not c.packed for c in row),
            )
        )
    suffixes.reverse()
    return suffixes


def _count_checkpoints(menu, limits, *, include_prices=False):
    rows = [Counter(options.values()) for options in menu.choices.values()]
    total = prod(len(options) for options in menu.choices.values())
    dense = prod(
        sum(count for choice, count in row.items() if not choice.packed) for row in rows
    )
    suffixes = _suffix_prices(rows)
    initial = (
        menu.fixed_tensor_bytes,
        menu.fixed_entry_bytes,
        False,
        menu.fixed_records,
    )
    states = {initial: 1}
    transitions, peak = 0, 1
    for i, row in enumerate(rows):
        tail = suffixes[i + 1]
        following = Counter()
        for (tensors, metadata, packed, registered), count in states.items():
            for choice, multiplicity in row.items():
                transitions += 1
                if transitions > limits.max_transitions:
                    raise ValueError("Checkpoint counting exceeded max_transitions")
                has_packed = packed or choice.packed
                has_dense = registered or not choice.packed
                payload = tensors + choice.tensor_bytes
                declaration = metadata + choice.entry_bytes
                key = (payload, declaration, has_packed, has_dense)
                if not tail.allows(limits, *key):
                    continue
                if len(following) >= limits.max_states and key not in following:
                    raise ValueError("Checkpoint counting exceeded max_states")
                following[key] += count * multiplicity
        states = following
        peak = max(peak, len(states))
        if not states:
            break

    low, high = None, None
    prices = Counter()
    for (tensors, metadata, _, registered), count in states.items():
        size = tensors + metadata + _FRAMING - 1 - int(registered)
        if low is None or size < low:
            low = size
        if high is None or size > high:
            high = size
        if include_prices:
            prices[tensors, size] += count
    report = {
        "limits": asdict(limits),
        "total_assignments": _decimal(total),
        "all_dense_assignments": _decimal(dense),
        "eligible_assignments": _decimal(sum(states.values())),
        "minimum_checkpoint_bytes": low,
        "maximum_checkpoint_bytes": high,
        "peak_states": peak,
        "transitions": transitions,
    }
    if include_prices:
        report["prices"] = [
            {
                "tensor_bytes": size,
                "checkpoint_bytes": wire,
                "assignments": _decimal(count),
            }
            for (size, wire), count in sorted(prices.items())
        ]
    return report
