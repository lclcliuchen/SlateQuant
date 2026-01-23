"""Summarize paired loss changes with a circular block bootstrap over byte targets."""

import argparse
import json
import math
from pathlib import Path
from random import Random
from statistics import quantiles

from verify_byte_corpus import read_json

# Any target loss from a finite FP32 vocabulary head is at most its
# largest logit gap plus log(vocabulary size).
_MAX_BYTE_LOSS = 2 * float.fromhex("0x1.fffffep+127") + math.log(256)


def _deltas(trace):
    if not isinstance(trace, dict) or trace.get("schema") != "slatequant-byte-trace/1":
        raise ValueError("Unsupported byte trace")
    targets = trace.get("targets")
    if not isinstance(targets, list) or not 511 <= len(targets) <= 2047:
        raise ValueError("Expected losses for a 512-character UTF-8 suffix")
    changes = []
    for index, row in enumerate(targets, 1):
        if (
            not isinstance(row, dict)
            or type(row.get("position")) is not int
            or row["position"] != index
        ):
            raise ValueError("Target positions must be consecutive starting at one")
        expected = max(0, (index // 32 - 1) * 32)
        if type(row.get("window_start")) is not int or row["window_start"] != expected:
            raise ValueError("Window start does not match the scoring stride")
        for key in ("dense_nll", "packed_nll"):
            value = row.get(key)
            if type(value) not in (float, int) or not 0 <= value <= _MAX_BYTE_LOSS:
                raise ValueError("Expected a finite nonnegative loss")
        if any(
            type(row.get(k)) is not bool
            for k in ("dense_correct", "packed_correct", "agree")
        ):
            raise ValueError("Expected Boolean prediction flags")
        if row["agree"] and row["dense_correct"] != row["packed_correct"]:
            raise ValueError("Equal predictions cannot have different correctness")
        if not row["agree"] and row["dense_correct"] and row["packed_correct"]:
            raise ValueError("Different predictions cannot both be correct")
        changes.append(row["packed_nll"] - row["dense_nll"])
    return changes


def _circular_totals(values, width):
    """Cache all n start positions including the wraparound blocks."""
    doubled = values + values[: width - 1]
    return [math.fsum(doubled[i : i + width]) for i in range(len(values))]


def bootstrap(changes, *, block, draws, seed):
    count = len(changes)
    if type(block) is not int or not 1 <= block <= count:
        raise ValueError("Block length must fit the target sequence")
    if type(draws) is not int or not 100 <= draws <= 20000:
        raise ValueError("Use 100 to 20000 bootstrap draws")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Use a nonnegative 31-bit seed")
    rng = Random(seed)
    full, tail = divmod(count, block)
    blocks = _circular_totals(changes, block)
    ends = _circular_totals(changes, tail) if tail else None
    estimates = []
    for _ in range(draws):
        total = math.fsum(blocks[rng.randrange(count)] for _ in range(full))
        if ends is not None:
            total += ends[rng.randrange(count)]
        estimates.append(total / count)
    cuts = quantiles(estimates, n=40, method="inclusive")
    return {
        "block_targets": block,
        "draws": draws,
        "seed": seed,
        "percentile_2_5": cuts[0],
        "percentile_97_5": cuts[-1],
    }


def summarize(path, *, expected_sha256, block, draws, seed):
    if not expected_sha256:
        raise ValueError("Provide a trusted trace SHA-256")
    trace, digest = read_json(path, 2 << 20, expected_sha256=expected_sha256)
    changes = _deltas(trace)
    interval = bootstrap(changes, block=block, draws=draws, seed=seed)
    targets = trace["targets"]
    mean = math.fsum(changes) / len(changes)
    largest = max(range(len(changes)), key=lambda i: abs(changes[i]))
    return {
        "schema": "slatequant-byte-drift/1",
        "trace_sha256": digest,
        "targets": len(changes),
        "mean_nll_delta": mean,
        "mean_absolute_nll_delta": math.fsum(map(abs, changes)) / len(changes),
        "largest_change": {"position": largest + 1, "nll_delta": changes[largest]},
        "loss_decreased": sum(value < 0 for value in changes),
        "loss_increased": sum(value > 0 for value in changes),
        "agreement": sum(row["agree"] for row in targets),
        "newly_correct": sum(
            row["packed_correct"] and not row["dense_correct"] for row in targets
        ),
        "newly_incorrect": sum(
            row["dense_correct"] and not row["packed_correct"] for row in targets
        ),
        "paired_circular_bootstrap": interval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--expected-trace-sha256", required=True)
    parser.add_argument(
        "--block",
        type=int,
        default=32,
        help="Consecutive target positions per draw block",
    )
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=839)
    args = parser.parse_args()
    try:
        result = summarize(
            args.trace,
            expected_sha256=args.expected_trace_sha256,
            block=args.block,
            draws=args.draws,
            seed=args.seed,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
