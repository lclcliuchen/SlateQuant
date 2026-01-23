"""Independent checks of paired circular resampling and position diagnostics."""

import json
import math
import runpy
from hashlib import sha256
from random import Random

import pytest


@pytest.fixture
def summary(byte_examples):
    return runpy.run_path(str(byte_examples / "summarize_byte_loss.py"))


@pytest.mark.parametrize("block", [1, 2, 3, 7, 8, 11])
def test_cached_blocks_match_explicit_circular_sequences(summary, block):
    changes = [float(j - 6) / 8 for j in range(11)]
    draws = 121
    seed = 431
    observed = summary["bootstrap"](changes, block=block, draws=draws, seed=seed)
    generator = Random(seed)
    means = []
    for _ in range(draws):
        sequence = []
        while len(sequence) < len(changes):
            start = generator.randint(0, len(changes) - 1)
            sequence.extend(changes[(start + i) % len(changes)] for i in range(block))
        means.append(math.fsum(sequence[: len(changes)]) / len(changes))
    means.sort()
    assert observed["percentile_2_5"] == pytest.approx(means[3], abs=1e-15)
    assert observed["percentile_97_5"] == pytest.approx(means[-4], abs=1e-15)


@pytest.mark.parametrize("delta", [0.0, 0.125, -0.125])
def test_constant_paired_change_gives_exact_interval(summary, delta):
    observed = summary["bootstrap"]([delta] * 511, block=32, draws=100, seed=3)
    assert observed["percentile_2_5"] == observed["percentile_97_5"] == delta


def _rows():
    return [
        {
            "position": i,
            "window_start": max(0, i // 32 - 1) * 32,
            "dense_nll": 2.0,
            "packed_nll": 2.0 - (i == 68) * 0.25 + (i == 21) * 0.125,
            "dense_correct": i == 21,
            "packed_correct": i == 68,
            "agree": i not in (21, 68),
        }
        for i in range(1, 512)
    ]


def test_report_tracks_both_directions_without_loading_models(summary, tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(
        json.dumps({"schema": "slatequant-byte-trace/1", "targets": _rows()})
    )
    result = summary["summarize"](
        path,
        expected_sha256=sha256(path.read_bytes()).hexdigest(),
        block=11,
        draws=101,
        seed=4,
    )
    assert result["largest_change"] == {"position": 68, "nll_delta": -0.25}
    assert result["newly_correct"] == result["newly_incorrect"] == 1
    assert result["loss_increased"] == result["loss_decreased"] == 1
    assert result["agreement"] == 509
    assert result["mean_nll_delta"] == -0.125 / 511


@pytest.mark.parametrize(
    "edit",
    [
        {"position": 2},
        {"position": True},
        {"window_start": 32},
        {"dense_nll": False},
        {"dense_nll": -1.0},
        {"packed_nll": math.inf},
        {"agree": 1},
        {"dense_correct": True},
        {"agree": False, "packed_correct": True, "dense_correct": True},
    ],
)
def test_discontinuous_targets_or_impossible_predictions_fail(summary, edit):
    rows = _rows()
    rows[0].update(edit)
    with pytest.raises(ValueError):
        summary["_deltas"]({"schema": "slatequant-byte-trace/1", "targets": rows})
