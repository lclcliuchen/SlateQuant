"""Compare requests against individual counters and independent row scans."""

import json
import runpy
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from random import Random

import pytest

from quik import CheckpointBudget, LayerCalibrationOptions, inspect_stock_model

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "budget_grid.py"
query = runpy.run_path(str(SCRIPT))["query"]


def _report(prices):
    sizes = [wire for _, wire in prices]
    return {
        "eligible_assignments": str(Decimal(sum(prices.values()))),
        "prices": [
            {
                "tensor_bytes": m,
                "checkpoint_bytes": w,
                "assignments": str(Decimal(count)),
            }
            for (m, w), count in sorted(prices.items())
        ],
        "limits": {"max_model_bytes": None, "max_checkpoint_bytes": None},
        "minimum_checkpoint_bytes": min(sizes, default=None),
        "maximum_checkpoint_bytes": max(sizes, default=None),
    }


@pytest.mark.parametrize("size", [0, 1, 7, 40, 2000])
def test_many_thresholds_in_arbitrary_order(size):
    rng = Random(118)
    prices = {
        (rng.randrange(1, 120), rng.randrange(120, 250)): rng.randrange(1, 100)
        for _ in range(size)
    }
    pairs = [(rng.randrange(200), rng.randrange(300)) for _ in range(120)]
    for row, (m, w) in zip(query(_report(prices), pairs), pairs, strict=True):
        assert row["max_model_bytes"] == m and row["max_checkpoint_bytes"] == w
        affordable = sum(n for (a, b), n in prices.items() if a <= m)
        eligible = sum(n for (a, b), n in prices.items() if a <= m and b <= w)
        assert row["eligible_assignments"] == str(eligible)
        assert row["excluded_by_file_limit"] == str(affordable - eligible)


def test_preserve_exact_assignment_counts_beyond_integer_string_limits():
    count = 10**5000 + 5
    rows = query(_report({(4, 52): count, (5, 52): 1}), [(5, 52), (5, 51)])
    exact = str(Decimal(count + 1))
    assert rows[0]["eligible_assignments"] == rows[1]["excluded_by_file_limit"] == exact


def test_grid_cli_matches_independent_decoder_preflights(tmp_path, decoder):
    menu = {
        "fp": None,
        "w4": LayerCalibrationOptions(),
        "w8": LayerCalibrationOptions(bits=8),
    }
    layers = dict.fromkeys(
        ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.down_proj"], menu
    )
    data = inspect_stock_model(decoder, precision_plan=layers, checkpoint_prices=True)[
        "precision"
    ]
    path = tmp_path / "estimate.json"
    path.write_text(json.dumps(data))
    args = [sys.executable, str(SCRIPT), str(path)]
    expected = []
    for row in data["checkpoint_counts"]["prices"]:
        m, w = row["tensor_bytes"], row["checkpoint_bytes"]
        args += ["--limit", f"{m},{w}"]
        counts = inspect_stock_model(
            decoder, precision_plan=layers, checkpoint_budget=CheckpointBudget(m, w)
        )["precision"]["checkpoint_counts"]
        expected.append(counts["eligible_assignments"])
    report = json.loads(subprocess.check_output(args, cwd=tmp_path, timeout=10))
    assert [r["eligible_assignments"] for r in report["limits"]] == expected


@pytest.mark.parametrize(
    "invalid", [None, [], False, {}, {"prices": [], "eligible_assignments": True}]
)
def test_refuse_incomplete_counts(invalid):
    with pytest.raises(ValueError):
        query(invalid, [(1, 2)])


def test_no_extrapolation_past_a_filtered_price_table():
    counts = _report({(1, 5): 6})
    counts["limits"] = {"max_model_bytes": 2, "max_checkpoint_bytes": 6}
    for pair in [(3, 5), (1, 7)]:
        with pytest.raises(ValueError, match="original estimate"):
            query(counts, [pair])
    counts["prices"][0]["assignments"] = "7"
    with pytest.raises(ValueError, match="eligible set"):
        query(counts, [(2, 6)])
