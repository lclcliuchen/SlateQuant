"""Select measured decoder configurations for several tighter byte budgets."""

import argparse
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

from budget_grid import _bytes, _limit
from check_budget_report import load_pair


class _Ranking:
    """Index scored trials by file size as the tensor limit increases."""

    def __init__(self, trials):
        self.sizes = sorted({row.checkpoint_bytes for row in trials})
        self.best = [None] * (len(self.sizes) + 1)
        self.counts = [0] * len(self.best)

    def add(self, row):
        index = bisect_left(self.sizes, row.checkpoint_bytes) + 1
        while index < len(self.best):
            self.counts[index] += 1
            if self.best[index] is None or row < self.best[index]:
                self.best[index] = row
            index += index & -index

    def through(self, cap):
        """Count all eligible trials and return the best one at or below cap."""
        index = bisect_right(self.sizes, cap)
        winner = None
        count = 0
        while index:
            count += self.counts[index]
            candidate = self.best[index]
            if candidate is not None and (winner is None or candidate < winner):
                winner = candidate
            index -= index & -index
        return count, winner


def _storage_order(trial):
    return trial.tensor_bytes, trial.checkpoint_bytes, trial.score, trial.allocation


def sweep(trials, limits, *, model_cap, file_cap):
    """Visit trials in tensor order and keep the best label at each cost tie."""
    pairs = [(_bytes(model), _bytes(wire)) for model, wire in limits]
    for model, wire in pairs:
        if model > model_cap or (file_cap is not None and wire > file_cap):
            raise ValueError("A requested budget exceeds the original search")

    ordered = sorted(trials, key=_storage_order)
    index = _Ranking(ordered)
    cursor = 0
    frontier = []
    answers = [None] * len(pairs)

    def include(row):
        # Earlier trials have no larger payload. If one is also no larger
        # on disk and no worse on loss, the new row cannot win at any cap.
        _, prev = index.through(row.checkpoint_bytes)
        if prev is None or row.score < prev.score:
            frontier.append(row)
        index.add(row)

    for position in sorted(range(len(pairs)), key=pairs.__getitem__):
        model, wire = pairs[position]
        while cursor < len(ordered) and ordered[cursor].tensor_bytes <= model:
            include(ordered[cursor])
            cursor += 1
        count, winner = index.through(wire)
        answers[position] = {
            "max_model_bytes": model,
            "max_checkpoint_bytes": wire,
            "scored_assignments": count,
            "best_ranked": winner.report() if winner is not None else None,
        }
    for i in range(cursor, len(ordered)):
        include(ordered[i])
    return {"limits": answers, "frontier": [row.report() for row in frontier]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "estimate", type=Path, help="Verified price distribution from estimate-stock"
    )
    parser.add_argument(
        "search", type=Path, help="Complete budget-stock --search checkpoint report"
    )
    parser.add_argument(
        "--limit",
        type=_limit,
        action="append",
        default=[],
        metavar="MODEL_BYTES,FILE_BYTES",
    )
    args = parser.parse_args()
    try:
        receipt, trials = load_pair(args.estimate, args.search)
        results = sweep(
            trials,
            args.limit,
            model_cap=receipt["max_model_bytes"],
            file_cap=receipt["max_checkpoint_bytes"],
        )
    except (
        KeyError,
        ValueError,
        OSError,
        TypeError,
        OverflowError,
        RecursionError,
        AttributeError,
    ) as exc:
        parser.error(f"Cannot compute precision frontier: {exc}")
    report = {"schema": "slatequant-precision-frontier/1", "search": receipt, **results}
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
