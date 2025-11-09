"""Verify exact checkpoint pruning against exhaustive labeled competitors."""

from itertools import product

import pytest

from quik.budget import PrecisionCandidate, _joint_allocations
from quik.checkpoint_pricing import _CheckpointMenu, _Choice


def _candidates(menu):
    return [
        [
            PrecisionCandidate(
                label, (name,), cost.tensor_bytes, i / 4, 0.0 if cost.packed else None
            )
            for i, (label, cost) in enumerate(row.items())
        ]
        for name, row in menu.choices.items()
    ]


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("limit", [0, 6, 11, 16, 21])
def test_checkpoint_pruning_preserves_joint_order_for_every_wire_bound(fixed, limit):
    menu = _CheckpointMenu(
        2,
        75,
        fixed,
        {
            "q": {
                "dense": _Choice(False, 4, 21),
                "narrow": _Choice(True, 1, 25),
                "fast": _Choice(True, 3, 12),
            },
            "k": {
                "dense": _Choice(False, 3, 11),
                "fast": _Choice(True, 2, 12),
                "second": _Choice(True, 2, 12),
            },
            "v": {"dense": _Choice(False, 5, 12), "alt": _Choice(True, 1, 30)},
        },
    )
    groups = _candidates(menu)
    prices = {
        picks: menu.measure(dict(zip(menu.choices, picks, strict=True)))
        for picks in product(*menu.choices.values())
    }
    caps = {0, None}
    for price in prices.values():
        if price["packed_projections"]:
            size = price["checkpoint_bytes"]
            caps.update((size - 1, size))
    raw = list(_joint_allocations(groups, 2, limit, 64, require_packed=True))
    for cap in caps:
        expected = [
            state.picks
            for state in raw
            if cap is None or prices[state.picks]["checkpoint_bytes"] <= cap
        ]
        states = list(
            _joint_allocations(
                groups, 2, limit, 64, checkpoint_menu=menu, max_checkpoint_bytes=cap
            )
        )
        assert [state.picks for state in states] == expected
        for state in states:
            assert state.bytes == prices[state.picks]["tensor_bytes"]
            assert (
                state.entry_bytes - int(state.registered) - 1
                == prices[state.picks]["manifest_bytes"]
            )


def test_prune_large_headers_before_the_queue_can_fill():
    # Every tensor price is identical. Exactly one prefix can fit the file.
    row = {"a": _Choice(True, 1, 30), "b": _Choice(True, 1, 5)}
    menu = _CheckpointMenu(0, 77, False, {str(i): row for i in range(70)})
    groups = _candidates(menu)
    cap = 77 + 70 * 6 - 1 + 48
    viable = list(
        _joint_allocations(
            groups, 0, 70, 1, checkpoint_menu=menu, max_checkpoint_bytes=cap
        )
    )
    assert len(viable) == 1
    assert viable[0].picks == ("b",) * 70
    assert not list(
        _joint_allocations(
            groups, 0, 70, 1, checkpoint_menu=menu, max_checkpoint_bytes=cap - 1
        )
    )
    with pytest.raises(ValueError, match="requires a checkpoint menu"):
        next(_joint_allocations(groups, 0, 70, 1, max_checkpoint_bytes=cap))
