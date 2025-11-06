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


def _count_checkpoints(menu, limits):
    rows = [Counter(options.values()) for options in menu.choices.values()]
    total = prod(len(options) for options in menu.choices.values())
    dense = prod(
        sum(count for choice, count in row.items() if not choice.packed) for row in rows
    )
    minimum = [min(c.tensor_bytes for c in row) for row in rows]
    entries = [min(c.entry_bytes for c in row) for row in rows]
    combined = [min(c.tensor_bytes + c.entry_bytes for c in row) for row in rows]
    tail_tensor, tail_entries, tail_total = sum(minimum), sum(entries), sum(combined)
    can_pack = [any(c.packed for c in row) for row in rows]
    can_retain = [any(not c.packed for c in row) for row in rows]
    tail_pack, tail_retain = sum(can_pack), sum(can_retain)
    initial = (
        menu.fixed_tensor_bytes,
        menu.fixed_entry_bytes,
        False,
        menu.fixed_records,
    )
    states = {initial: 1}
    transitions, peak = 0, 1
    framing = _checkpoint_size(b"", 0)
    for i, row in enumerate(rows):
        tail_tensor -= minimum[i]
        tail_entries -= entries[i]
        tail_total -= combined[i]
        tail_pack -= can_pack[i]
        tail_retain -= can_retain[i]
        following = Counter()
        for (tensors, metadata, packed, registered), count in states.items():
            for choice, multiplicity in row.items():
                transitions += 1
                if transitions > limits.max_transitions:
                    raise ValueError("Checkpoint counting exceeded max_transitions")
                has_packed = packed or choice.packed
                if not has_packed and not tail_pack:
                    continue
                has_dense = registered or not choice.packed
                payload = tensors + choice.tensor_bytes
                if (
                    limits.max_model_bytes is not None
                    and payload + tail_tensor > limits.max_model_bytes
                ):
                    continue
                declaration = metadata + choice.entry_bytes
                # Arrays each save one separator if populated. Using every
                # possible saving is optimistic until the last layer.
                correction = 1 + int(has_dense or bool(tail_retain))
                if declaration + tail_entries - correction > _MANIFEST_LIMIT:
                    continue
                smallest = payload + declaration + tail_total + framing - correction
                if (
                    limits.max_checkpoint_bytes is not None
                    and smallest > limits.max_checkpoint_bytes
                ):
                    continue
                key = (payload, declaration, has_packed, has_dense)
                if len(following) >= limits.max_states and key not in following:
                    raise ValueError("Checkpoint counting exceeded max_states")
                following[key] += count * multiplicity
        states = following
        peak = max(peak, len(states))
        if not states:
            break

    sizes = [
        tensors + metadata + framing - 1 - int(registered)
        for tensors, metadata, _, registered in states
    ]
    return {
        "limits": asdict(limits),
        "total_assignments": _decimal(total),
        "all_dense_assignments": _decimal(dense),
        "eligible_assignments": _decimal(sum(states.values())),
        "minimum_checkpoint_bytes": min(sizes, default=None),
        "maximum_checkpoint_bytes": max(sizes, default=None),
        "peak_states": peak,
        "transitions": transitions,
    }
