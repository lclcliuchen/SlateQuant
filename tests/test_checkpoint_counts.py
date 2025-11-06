"""Compare the bounded price counter with full enumeration on small menus."""

import json
from itertools import product
from random import Random

import pytest

from quik.checkpoint_counts import CheckpointBudget, _count_checkpoints
from quik.checkpoint_pricing import _CheckpointMenu, _Choice


def _menu(seed):
    rng = Random(seed)
    rows = {}
    for number in range(4):
        choices = {
            "first": _Choice(True, rng.randrange(1, 20), rng.randrange(15, 40)),
            "second": _Choice(True, rng.randrange(1, 20), rng.randrange(15, 40)),
        }
        if rng.getrandbits(1):
            choices["duplicate"] = choices["second"]
        if number or seed % 2:
            choices["dense"] = _Choice(
                False, rng.randrange(1, 20), rng.randrange(15, 40)
            )
        rows[str(number)] = choices
    return _CheckpointMenu(10, 120, bool(seed % 3), rows)


def _reference(menu):
    return [
        menu.measure(dict(zip(menu.choices, labels, strict=True)))
        for labels in product(*menu.choices.values())
    ]


@pytest.mark.parametrize("seed", range(8))
def test_all_caps_match_ordinary_enumeration(seed):
    menu = _menu(seed)
    records = _reference(menu)
    dense = sum(r["checkpoint_bytes"] is None for r in records)
    for model_limit in (None, 0, 40, 55):
        for disk_limit in (None, 0, 270, 280, 300, 315):
            limits = CheckpointBudget(model_limit, disk_limit)
            report = _count_checkpoints(menu, limits)
            sizes = [
                r["checkpoint_bytes"]
                for r in records
                if r["manifest_within_limit"]
                and (model_limit is None or r["tensor_bytes"] <= model_limit)
                and (disk_limit is None or r["checkpoint_bytes"] <= disk_limit)
            ]
            assert report["total_assignments"] == str(len(records))
            assert report["all_dense_assignments"] == str(dense)
            assert report["eligible_assignments"] == str(len(sizes))
            assert report["minimum_checkpoint_bytes"] == min(sizes, default=None)
            assert report["maximum_checkpoint_bytes"] == max(sizes, default=None)


def test_equivalent_label_prices_merge_without_losing_multiplicity():
    row = dict.fromkeys(["small", "fast", "fit"], _Choice(True, 42, 101))
    menu = _CheckpointMenu(10, 120, True, {str(i): row for i in range(256)})
    limits = CheckpointBudget(max_states=1, max_transitions=256)
    report = _count_checkpoints(menu, limits)
    assert report["eligible_assignments"] == report["total_assignments"] == str(3**256)
    assert report["peak_states"] == 1
    assert report["transitions"] == 256
    assert json.loads(json.dumps(report)) == report


def test_dense_only_menus_and_tight_record_limits():
    dense = _CheckpointMenu(10, 120, True, {"a": {"x": _Choice(False, 1, 1)}})
    report = _count_checkpoints(dense, CheckpointBudget())
    assert report["all_dense_assignments"] == "1"
    assert report["eligible_assignments"] == "0"
    assert report["minimum_checkpoint_bytes"] is None
    row = {"ok": _Choice(True, 11, 102), "large": _Choice(True, 11, 103)}
    menu = _CheckpointMenu(0, (4 << 20) - 100, True, {"a": row})
    assert _count_checkpoints(menu, CheckpointBudget())["eligible_assignments"] == "1"
    assert (
        _count_checkpoints(menu, CheckpointBudget(11, (4 << 20) + 59))[
            "eligible_assignments"
        ]
        == "1"
    )
    assert (
        _count_checkpoints(menu, CheckpointBudget(11, (4 << 20) + 58))[
            "eligible_assignments"
        ]
        == "0"
    )


@pytest.mark.parametrize("limit", ["max_states", "max_transitions"])
def test_counting_aborts_at_hard_limits(limit):
    with pytest.raises(ValueError, match=limit):
        _count_checkpoints(_menu(13), CheckpointBudget(**{limit: 1}))


@pytest.mark.parametrize(
    "key", ["max_model_bytes", "max_checkpoint_bytes", "max_states", "max_transitions"]
)
def test_require_exact_integer_limits(key):
    invalid = [True, -1, 2.5, "1"]
    if not key.endswith("_bytes"):
        invalid.extend([0, None])
    for value in invalid:
        with pytest.raises(ValueError, match=key):
            CheckpointBudget(**{key: value})
