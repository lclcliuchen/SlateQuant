"""Ranking a measured intervention must allow keeping the current deployment."""

from copy import deepcopy

import pytest

from slatequant._restoration_selection import _Selection


def _case():
    def row(mean, peak, tv, nll, size, length, layer=None):
        kind = "restored" if layer else "packed"
        return {
            "layers": [layer] if layer else [],
            kind: {"mean_negative_log_likelihood": nll},
            "distribution": {
                "dense_to_packed_kl": {"mean": mean, "maximum": peak},
                "total_variation": {"mean": tv},
            },
            "checkpoint": {
                "tensor_bytes": size,
                "checkpoint_bytes": length,
                "packed_projections": int(length is not None),
                "manifest_within_limit": length is not None,
            },
        }

    baseline = row(0.9, 2.0, 0.02, 3.0, 100, 200)
    trials = [
        row(0.5, 1.1, 0.05, 3.0, 105, 206, "b"),
        row(0.4, 1.8, 0.07, 3.8, 115, 205, "a"),
        row(0.5, 1.3, 0.07, 2.0, 120, 207, "c"),
        row(0.0, 0.0, 0.0, 1.5, 130, None, "d"),
    ]
    return {
        "baseline": baseline,
        "baseline_checkpoint": baseline.pop("checkpoint"),
        "trials": trials,
    }


@pytest.mark.parametrize(
    "objective,winner",
    [("mean_kl", 2), ("peak_kl", 1), ("mean_tv", 0), ("mean_nll", 3)],
)
def test_objective_selects_eligible_trial_or_unchanged_baseline(objective, winner):
    data = _case()
    before = deepcopy(data)
    result = _Selection(objective, None, None).choose(data)
    assert result["eligible"] == 4
    assert result["excluded"] == [{"trial": 4, "reason": "fully_dense"}]
    assert result["winner"]["trial"] == winner
    result["winner"]["layers"].append("changed")
    assert data == before


def test_inclusive_independent_caps_and_empty_eligible_set():
    report = _case()
    picked = _Selection("mean_kl", 105, 206).choose(report)
    assert picked["winner"] == {
        "trial": 1,
        "layers": ["b"],
        "score": 0.5,
        "tensor_bytes": 105,
        "checkpoint_bytes": 206,
    }
    assert _Selection("mean_kl", 115, 205).choose(report)["winner"]["trial"] == 2
    report["trials"][1]["checkpoint"]["manifest_within_limit"] = False
    blocked = _Selection("mean_kl", 119, 205).choose(report)
    assert blocked["winner"]["trial"] == 0
    assert [item["reason"] for item in blocked["excluded"]] == [
        "checkpoint_limit",
        "manifest_limit",
        "model_limit",
        "fully_dense",
    ]
    assert _Selection("mean_tv", 99, None).choose(report)["winner"] is None


@pytest.mark.parametrize(
    "args", [("bad", 1, 1), ("mean_kl", True, 1), ("peak_kl", None, 0)]
)
def test_invalid_limits_fail_at_policy_construction(args):
    with pytest.raises(ValueError):
        _Selection(*args)


def test_invalid_measurement_cannot_bias_the_objective():
    report = _case()
    report["trials"][2]["restored"]["mean_negative_log_likelihood"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _Selection("mean_nll", None, None).choose(report)


def test_equal_scores_break_ties_by_model_file_and_path_without_copying_state():
    result = _case()
    first, second, third, _ = result["trials"]
    for row in (first, second, third):
        row["distribution"]["dense_to_packed_kl"]["mean"] = 0.2
    select = _Selection("mean_kl", None, None).choose
    assert select(result)["winner"]["layers"] == ["b"]
    second["checkpoint"]["tensor_bytes"] = 105
    assert select(result)["winner"]["layers"] == ["a"]
    second["checkpoint"]["checkpoint_bytes"] = 206
    result["trials"].reverse()
    assert select(result)["winner"]["layers"] == ["a"]
    result["baseline_checkpoint"].update(tensor_bytes=105, checkpoint_bytes=206)
    result["baseline"]["distribution"]["dense_to_packed_kl"]["mean"] = 0.2
    assert select(result)["winner"]["trial"] == 0
