"""Validate exact window coverage and a separate full-logit scoring path."""

import json
import runpy
from copy import deepcopy
from hashlib import sha256

import pytest


@pytest.mark.parametrize("size", [2, 33, 63, 64, 65, 96, 99, 128, 129, 512, 769, 2048])
def test_new_targets_are_disjoint_and_have_predecessors(byte_examples, size):
    trace = runpy.run_path(str(byte_examples / "trace_byte_loss.py"))
    spans = list(trace["windows"](size))
    expected = []
    for start, stop, first in spans:
        assert start < first < stop <= size
        assert stop - start <= 64
        assert first - start == (1 if start == 0 else 32)
        expected.extend(range(first, stop))
    assert expected == list(range(1, size))


def test_independent_trace_and_corrupted_aggregates(
    byte_examples, byte_ranking, tmp_path
):
    score = runpy.run_path(str(byte_examples / "score_byte_winner.py"))
    identity = sha256(byte_ranking[-1].read_bytes()).hexdigest()
    evaluation = score["evaluate"](*byte_ranking, expected_sha256=identity)
    path = tmp_path / "evaluation.json"
    pin = score["write_report"](path, evaluation)
    reference = runpy.run_path(str(byte_examples / "trace_byte_loss.py"))
    result = reference["trace"](*byte_ranking[:3], path, expected_sha256=pin)
    assert result["winner"] == evaluation["winner"]
    assert len(result["targets"]) == 511
    assert all("tokens" not in r for r in result["targets"])
    for variant in ("dense", "packed"):
        assert abs(result["summary"][variant]["mean_nll_difference"]) < 1e-6
    for group, field in (
        ("dense", "mean_negative_log_likelihood"),
        ("packed", "top1_correct"),
        ("comparison", "mean_abs_target_nll_delta"),
        ("comparison", "top1_agreement_count"),
    ):
        broken = deepcopy(evaluation["evaluation"])
        broken[group][field] += 1
        with pytest.raises(ValueError):
            reference["verify"](result["targets"], broken)
    altered = json.loads(path.read_bytes())
    altered["winner"] = "../external"
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        reference["trace"](*byte_ranking[:3], path, expected_sha256=pin)
    with pytest.raises(ValueError, match="Unknown winner"):
        reference["trace"](
            *byte_ranking[:3],
            path,
            expected_sha256=sha256(path.read_bytes()).hexdigest(),
        )
