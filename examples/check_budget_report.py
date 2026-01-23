"""Reconcile a complete checkpoint search against its verified price table."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from budget_grid import _bytes, _table, read_report


@dataclass(frozen=True, order=True)
class Trial:
    """The field order follows the selection rule in the CPU planner."""

    score: float
    tensor_bytes: int
    checkpoint_bytes: int
    allocation: tuple[tuple[str, str], ...]

    def report(self):
        return {
            "allocation": dict(self.allocation),
            "ranking_score": self.score,
            "tensor_bytes": self.tensor_bytes,
            "checkpoint_bytes": self.checkpoint_bytes,
        }


def _same_digest(key, source, selection):
    value = source[key]
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
        or value != selection[key]
    ):
        raise ValueError(f"Missing or inconsistent {key}")
    return value


def _prices(counts, selection):
    model = _bytes(selection["max_model_bytes"])
    file = selection["max_checkpoint_bytes"]
    if file is not None:
        file = _bytes(file)
    for name, target in (("max_model_bytes", model), ("max_checkpoint_bytes", file)):
        cap = counts["limits"][name]
        if cap is not None and (target is None or target > _bytes(cap)):
            raise ValueError(f"Search exceeds the verified {name} range")
    return Counter(
        {
            (size, wire): count
            for size, wire, count in _table(counts)
            if size <= model and (file is None or wire <= file)
        }
    )


def _candidates(estimate, selection):
    layers = estimate["layer_bytes"]
    candidates = selection["candidates"]
    if not layers or set(layers) != set(candidates):
        raise ValueError("Layer inventory changed between estimation and scoring")
    choices = {}
    for name, prices in layers.items():
        records = candidates[name]
        options = {item["option"]: item for item in records}
        if not prices or len(records) != len(options) or set(prices) != set(options):
            raise ValueError(f"Unexpected options for {name}")
        for label, price in prices.items():
            if _bytes(price) != _bytes(options[label]["tensor_bytes"]):
                raise ValueError(f"Price mismatch for {name} and {label}")
        choices[name] = options
    return choices


def _score(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative score")
    return value


def _trial(row, candidates, fixed, metric):
    allocation = row["allocation"]
    if not isinstance(allocation, dict) or allocation.keys() != candidates.keys():
        raise ValueError("Incomplete trial allocation")
    items = []
    for name, label in sorted(allocation.items()):
        if label not in candidates[name]:
            raise ValueError(f"Unknown option for {name}")
        items.append(candidates[name][label])
    if all(item["fit_mse"] is None for item in items):
        raise ValueError("An entirely dense model has no checkpoint")
    payload = fixed + sum(item["tensor_bytes"] for item in items)
    if payload != _bytes(row["estimated_tensor_bytes"]):
        raise ValueError("Trial price does not match selected layers")
    # The planner adds one prefix at a time in canonical layer order.
    additive = 0.0
    for item in items:
        additive += _score(item["isolated_ranking_mse"])
    if additive != _score(row["additive_ranking_mse"]):
        raise ValueError("Trial additive loss differs from its components")
    score = _score(row["ranking_score"])
    mse = _score(row["model_ranking_mse"])
    if metric == "mse" and score != mse:
        raise ValueError("Trial ranking score differs from its model MSE")
    return Trial(
        score,
        payload,
        _bytes(row["checkpoint_bytes"]),
        tuple(sorted(allocation.items())),
    )


def reconcile(estimate, selection):
    """Validate report consistency without running the model or using held-out errors."""
    if not isinstance(estimate, dict) or not isinstance(selection, dict):
        raise ValueError("Both inputs must be report objects")
    source = estimate["source"]
    if source["payload_verified"] is not True:
        raise ValueError("Include a verified source using --with-source")
    if (
        selection["search"] != "checkpoint"
        or selection["search_complete"] is not True
        or selection["status"] != "selected"
        or selection["require_checkpoint"] is not True
    ):
        raise ValueError("Expected a complete and accepted checkpoint search")
    counts = estimate["checkpoint_counts"]
    _same_digest("model_sha256", source, selection)
    _same_digest("menu_sha256", counts, selection)
    expected = _prices(counts, selection)
    rows = selection["trials"]
    if (
        not isinstance(rows, (list, tuple))
        or not rows
        or len(rows) != sum(expected.values())
        or len(rows) != _bytes(selection["allocations_considered"])
    ):
        raise ValueError("Search did not cover every priced assignment")
    fixed = _bytes(estimate["fixed_model_bytes"])
    if fixed != _bytes(selection["fixed_model_bytes"]):
        raise ValueError("Fixed model bytes changed")
    metric = selection["ranking_metric"]
    if metric not in ("logit_kl", "mse"):
        raise ValueError("Unsupported ranking metric")
    candidates = _candidates(estimate, selection)
    trials = [_trial(row, candidates, fixed, metric) for row in rows]
    if len({trial.allocation for trial in trials}) != len(trials):
        raise ValueError("Duplicate trial assignment")
    if (
        Counter((trial.tensor_bytes, trial.checkpoint_bytes) for trial in trials)
        != expected
    ):
        raise ValueError("Trial distribution differs from the verified estimate")
    winner = min(trials)
    report = selection["ranking_report"]
    score = (
        report["logits"]["mean_kl_divergence"]
        if metric == "logit_kl"
        else report["error"]["mean_squared_error"]
    )
    if (
        selection["allocation"] != dict(winner.allocation)
        or _bytes(selection["measured_model_bytes"]) != winner.tensor_bytes
        or _bytes(selection["measured_checkpoint_bytes"]) != winner.checkpoint_bytes
        or _score(score) != winner.score
    ):
        raise ValueError("Selected model does not match the best recorded trial")
    return trials


def load_pair(estimate_path, search_path):
    estimate, estimate_hash = read_report(estimate_path)
    search, search_hash = read_report(search_path)
    trials = reconcile(estimate, search)
    receipt = {
        "estimate_sha256": estimate_hash,
        "search_sha256": search_hash,
        "model_sha256": search["model_sha256"],
        "menu_sha256": search["menu_sha256"],
        "ranking_metric": search["ranking_metric"],
        "max_model_bytes": search["max_model_bytes"],
        "max_checkpoint_bytes": search["max_checkpoint_bytes"],
        "scored_assignments": len(trials),
        "winning_trial": min(trials).report(),
    }
    return receipt, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estimate", type=Path)
    parser.add_argument("search", type=Path)
    args = parser.parse_args()
    try:
        receipt, _ = load_pair(args.estimate, args.search)
    except (
        KeyError,
        ValueError,
        OSError,
        TypeError,
        OverflowError,
        RecursionError,
        AttributeError,
    ) as exc:
        parser.error(f"Inconsistent reports: {exc}")
    print(
        json.dumps(
            {"schema": "slatequant-checked-search/1", **receipt},
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
