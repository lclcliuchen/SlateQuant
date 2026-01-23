"""Query several model and file limits from one SlateQuant checkpoint price table."""

import argparse
import json
from bisect import bisect_left, bisect_right
from decimal import Decimal
from hashlib import sha256
from math import isfinite
from pathlib import Path

_REPORT_BYTES = 32 << 20


def _count(value):
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError("Expected an unsigned decimal assignment count")
    if len(value) > 32768:
        raise ValueError("Assignment count exceeds 32768 digits")
    # Decimal conversion avoids the interpreter's limit for int(text).
    return int(Decimal(value))


def _bytes(value):
    if type(value) is not int or value < 0:
        raise ValueError("Byte limits and prices must be nonnegative integers")
    return value


def _table(counts):
    if not isinstance(counts, dict):
        raise ValueError("Expected an object of checkpoint counts")
    rows = counts.get("prices")
    if not isinstance(rows, list):
        raise ValueError("Generate an estimate with --checkpoint-prices")
    prices = []
    for row in rows:
        model = _bytes(row["tensor_bytes"])
        checkpoint = _bytes(row["checkpoint_bytes"])
        multiplicity = _count(row["assignments"])
        if not multiplicity or model >= checkpoint:
            raise ValueError("Invalid checkpoint size or assignment count")
        if prices and prices[-1][:2] >= (model, checkpoint):
            raise ValueError("Repeated or unordered checkpoint price")
        prices.append((model, checkpoint, multiplicity))
    if sum(n for _, _, n in prices) != _count(counts["eligible_assignments"]):
        raise ValueError("The price distribution does not cover the eligible set")
    sizes = [s for _, s, _ in prices]
    if counts["minimum_checkpoint_bytes"] != min(sizes, default=None) or counts[
        "maximum_checkpoint_bytes"
    ] != max(sizes, default=None):
        raise ValueError("Checkpoint size bounds do not match the distribution")
    return prices


class _FileCounts:
    """Fenwick tree over the distinct sorted file sizes seen in the table."""

    def __init__(self, prices):
        self.sizes = sorted({wire for _, wire, _ in prices})
        self.tree = [0] * (len(self.sizes) + 1)

    def add(self, wire, count):
        index = bisect_left(self.sizes, wire) + 1
        while index < len(self.tree):
            self.tree[index] += count
            index += index & -index

    def at_most(self, ceiling):
        index = bisect_right(self.sizes, ceiling)
        total = 0
        while index:
            total += self.tree[index]
            index -= index & -index
        return total

    def minimum_limit(self, count):
        """Find the first size where the prefix sum reaches the target."""
        index = 0
        bit = 1 << (len(self.tree).bit_length() - 1)
        while bit:
            candidate = index + bit
            if candidate < len(self.tree) and self.tree[candidate] < count:
                index = candidate
                count -= self.tree[candidate]
            bit >>= 1
        return self.sizes[index] if index < len(self.sizes) else None


def query(counts, limits, *, target=None):
    """Count assignments for every inclusive cap pair, in request order."""
    if target is not None and (type(target) is not int or target <= 0):
        raise ValueError("The requested number of assignments must be positive")
    prices = _table(counts)
    checked = [(_bytes(model), _bytes(wire)) for model, wire in limits]
    for index, name in enumerate(("max_model_bytes", "max_checkpoint_bytes")):
        cap = counts["limits"][name]
        if cap is None:
            continue
        cap = _bytes(cap)
        if any(price[index] > cap for price in prices):
            raise ValueError(f"Price exceeds estimate {name}")
        if any(pair[index] > cap for pair in checked):
            raise ValueError(f"Requested {name} exceeds the original estimate")

    # Visit each distinct price once, adding its multiplicity as the model
    # budget increases. Query the cumulative count below each file limit.
    files = _FileCounts(prices)
    rows = [None] * len(checked)
    affordable = 0
    cursor = 0
    for index in sorted(range(len(checked)), key=checked.__getitem__):
        model, wire = checked[index]
        while cursor < len(prices) and prices[cursor][0] <= model:
            _, size, count = prices[cursor]
            files.add(size, count)
            affordable += count
            cursor += 1
        selected = files.at_most(wire)
        rows[index] = {
            "max_model_bytes": model,
            "max_checkpoint_bytes": wire,
            "eligible_assignments": str(Decimal(selected)),
            "excluded_by_file_limit": str(Decimal(affordable - selected)),
        }
        if target is not None:
            required = files.minimum_limit(target)
            rows[index].update(
                target_assignments=str(Decimal(target)),
                target_checkpoint_bytes=required,
                additional_checkpoint_bytes=(
                    None if required is None else max(0, required - wire)
                ),
            )
    return rows


def _limit(text):
    try:
        model, checkpoint = text.split(",")
        return _bytes(int(model)), _bytes(int(checkpoint))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use MODEL_BYTES,FILE_BYTES") from exc


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in the report")
    return obj


def _number(text):
    value = float(text)
    if not isfinite(value):
        raise ValueError("Nonfinite number in the report")
    return value


def read_report(path):
    """Hash exactly the bounded JSON bytes used for price calculations."""
    with path.open("rb") as source:
        raw = source.read(_REPORT_BYTES + 1)
    if len(raw) > _REPORT_BYTES:
        raise ValueError("Report exceeds 32 MiB")
    data = json.loads(
        raw, object_pairs_hook=_unique, parse_float=_number, parse_constant=_number
    )
    if not isinstance(data, dict):
        raise ValueError("Expected a report object")
    return data, sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "estimate",
        type=Path,
        help="JSON output from estimate-stock --checkpoint-prices",
    )
    parser.add_argument(
        "--limit",
        type=_limit,
        action="append",
        required=True,
        metavar="MODEL_BYTES,FILE_BYTES",
    )
    parser.add_argument(
        "--target",
        type=_count,
        help="Find the smallest file limit admitting this many labels at each model cap.",
    )
    args = parser.parse_args()
    try:
        data, digest = read_report(args.estimate)
        rows = query(data["checkpoint_counts"], args.limit, target=args.target)
    except (ValueError, OSError, TypeError, KeyError, RecursionError) as exc:
        parser.error(f"Cannot use estimate: {exc}")
    print(
        json.dumps(
            {
                "schema": "slatequant-budget-grid/1",
                "estimate_sha256": digest,
                "limits": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
