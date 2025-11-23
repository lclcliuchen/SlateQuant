"""Check a three-dimensional storage and error frontier by exhaustive comparison."""

import importlib
from pathlib import Path
from random import Random

import pytest


@pytest.fixture
def frontier(monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    trial = importlib.import_module("check_budget_report").Trial
    sweep = importlib.import_module("precision_frontier").sweep
    return trial, sweep


@pytest.mark.parametrize("seed", range(12))
def test_frontier_and_every_query_match_exhaustive_comparison(frontier, seed):
    trial, sweep = frontier
    random = Random(seed)
    rows = [
        trial(
            random.randrange(5) / 8,
            random.randrange(1, 10),
            random.randrange(10, 19),
            (("layer", str(i)),),
        )
        for i in range(100)
    ]
    limits = [(m, w) for m in range(11) for w in range(21)]
    random.shuffle(limits)
    limits += limits[:3]
    results = sweep(rows, limits, model_cap=10, file_cap=20)
    for pair, row in zip(limits, results["limits"], strict=True):
        m, w = pair
        eligible = [x for x in rows if x.tensor_bytes <= m and x.checkpoint_bytes <= w]
        assert row["scored_assignments"] == len(eligible)
        assert row["best_ranked"] == (min(eligible).report() if eligible else None)
    efficient = [
        row
        for row in rows
        if not any(
            other.tensor_bytes <= row.tensor_bytes
            and other.checkpoint_bytes <= row.checkpoint_bytes
            and other < row
            for other in rows
        )
    ]
    assert {row.allocation for row in efficient} == {
        tuple(item["allocation"].items()) for item in results["frontier"]
    }
    assert (
        sweep(reversed(rows), [], model_cap=10, file_cap=None)["frontier"]
        == results["frontier"]
    )


def test_reject_queries_outside_scored_limits(frontier):
    trial, sweep = frontier
    rows = [trial(0.5, 10, 20, (("layer", "first"),))]
    for limits in ([(10, 21)], [(11, 19)]):
        with pytest.raises(ValueError, match="exceeds"):
            sweep(rows, limits, model_cap=10, file_cap=20)
    uncapped = sweep(rows, [(10, 10000)], model_cap=10, file_cap=None)
    assert uncapped["limits"][0]["best_ranked"] == rows[0].report()
