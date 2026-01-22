"""Check the standalone allocation audit against real scored decoder reports."""

import json
import runpy
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from slatequant import LayerCalibrationOptions, inspect_stock_model, plan_stock_budget

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCRIPT = EXAMPLES / "check_budget_report.py"


@pytest.fixture
def scored_pair(decoder, tmp_path):
    labels = {
        "fp": None,
        "eight": LayerCalibrationOptions(bits=8, group_size=8),
        "four": LayerCalibrationOptions(group_size=8, activation_bits=4),
    }
    layers = dict.fromkeys(
        ["model.layers.0.mlp.down_proj", "model.layers.0.mlp.gate_proj"], labels
    )
    data = inspect_stock_model(
        decoder, precision_plan=layers, checkpoint_prices=True, verify_weights=True
    )
    estimate = data.pop("precision")
    estimate["source"] = data
    fit = tmp_path / "fit.jsonl"
    rank = tmp_path / "rank.jsonl"
    fit.write_text("[1,3,4,5,11,31,22,1]\n")
    rank.write_text("[2,5,6,9,20,31,6,7]\n")
    run = dict(
        fit_documents=fit,
        ranking_documents=rank,
        layers=layers,
        context_size=4,
        stride=2,
        search="checkpoint",
        workload="offline search check",
        max_model_bytes=estimate["maximum_model_bytes"],
        max_checkpoint_bytes=estimate["checkpoint_counts"]["maximum_checkpoint_bytes"],
        max_trials=8,
        max_rows=8,
    )
    return decoder, run, estimate


def _serialized(tmp_path, estimate, search):
    inputs = []
    for name, data in (("estimate", estimate), ("search", search)):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(data, allow_nan=False))
        inputs.append(path)
    return inputs


@pytest.mark.parametrize("metric", ["mse", "logit_kl"])
def test_reconcile_all_scored_models(scored_pair, tmp_path, metric):
    decoder, run, estimate = scored_pair
    result = plan_stock_budget(decoder, **run, ranking_metric=metric)
    inputs = _serialized(tmp_path, estimate, result.report())
    receipt = json.loads(
        subprocess.check_output(
            [sys.executable, str(SCRIPT), *inputs], cwd=tmp_path, timeout=10
        )
    )
    assert receipt["scored_assignments"] == 8
    assert receipt["winning_trial"]["allocation"] == result.plan.allocation
    assert receipt["winning_trial"]["tensor_bytes"] == result.plan.measured_model_bytes
    assert (
        receipt["winning_trial"]["checkpoint_bytes"]
        == result.plan.measured_checkpoint_bytes
    )
    assert receipt["estimate_sha256"] == sha256(inputs[0].read_bytes()).hexdigest()
    assert receipt["search_sha256"] == sha256(inputs[1].read_bytes()).hexdigest()


def test_reject_conflicting_or_partial_reports(scored_pair, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    reconcile = runpy.run_path(str(SCRIPT))["reconcile"]
    decoder, run, estimate = scored_pair
    base = plan_stock_budget(decoder, **run).report()
    assert len(reconcile(estimate, base)) == 8
    for replacement, match in [
        ({"menu_sha256": "0" * 64}, "menu_sha256"),
        ({"model_sha256": "0" * 64}, "model_sha256"),
        ({"search_complete": False}, "complete"),
        ({"search": "pareto"}, "complete"),
        ({"status": "held_out_rejected"}, "accepted"),
        ({"trials": base["trials"][:-1]}, "every priced"),
        ({"allocations_considered": False}, "nonnegative"),
        ({"measured_checkpoint_bytes": 0}, "best recorded"),
        ({"allocation": {}}, "best recorded"),
    ]:
        with pytest.raises(ValueError, match=match):
            reconcile(estimate, {**base, **replacement})
    for field, value, match in [
        ("estimated_tensor_bytes", 0, "Trial price"),
        ("checkpoint_bytes", 1, "distribution"),
        ("allocation", {}, "Incomplete"),
        ("ranking_score", -1, "nonnegative"),
        ("additive_ranking_mse", 1e18, "components"),
    ]:
        changed = deepcopy(base)
        changed["trials"][0][field] = value
        with pytest.raises(ValueError, match=match):
            reconcile(estimate, changed)
    changed = deepcopy(base)
    changed["trials"] = [changed["trials"][1], *changed["trials"][1:]]
    with pytest.raises(ValueError, match="Duplicate trial"):
        reconcile(estimate, changed)
    estimate["source"]["payload_verified"] = False
    inputs = _serialized(tmp_path, estimate, base)
    failure = subprocess.run(
        [sys.executable, str(SCRIPT), *inputs],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert failure.returncode == 2 and not failure.stdout
    assert "verified source" in failure.stderr


@pytest.mark.parametrize("metric", ["mse", "logit_kl"])
def test_each_frontier_query_reproduces_a_fresh_decoder_fit(
    scored_pair, tmp_path, metric
):
    decoder, run, estimate = scored_pair
    run["ranking_metric"] = metric
    original = plan_stock_budget(decoder, **run).report()
    inputs = _serialized(tmp_path, estimate, original)
    command = [sys.executable, str(EXAMPLES / "precision_frontier.py"), *inputs]
    limits = [(0, 0)]
    for row in estimate["checkpoint_counts"]["prices"]:
        model, wire = row["tensor_bytes"], row["checkpoint_bytes"]
        limits.append((model, wire))
        limits.append((model, wire - 1))
    for m, w in limits:
        command += ["--limit", f"{m},{w}"]
    report = json.loads(subprocess.check_output(command, cwd=tmp_path, timeout=10))
    assert report["search"]["ranking_metric"] == metric
    for (m, w), answer in zip(limits, report["limits"], strict=True):
        settings = dict(run, max_model_bytes=m, max_checkpoint_bytes=w)
        rerun = plan_stock_budget(decoder, **settings).plan
        best = answer["best_ranked"]
        assert rerun.search_complete
        assert answer["scored_assignments"] == len(rerun.trials)
        if rerun.feasible:
            assert best["allocation"] == rerun.allocation
            assert best["tensor_bytes"] == rerun.measured_model_bytes
            assert best["checkpoint_bytes"] == rerun.measured_checkpoint_bytes
            assert best["ranking_score"] == min(t.ranking_score for t in rerun.trials)
        else:
            assert best is None
    failure = subprocess.run(
        [*command, "--limit", f"{run['max_model_bytes'] + 1},0"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=10,
    )
    assert not failure.stdout and failure.returncode == 2
    assert "exceeds the original search" in failure.stderr


def test_refit_each_recorded_assignment_in_one_pass(scored_pair):
    decoder, run, _ = scored_pair
    original = plan_stock_budget(decoder, **run)
    for trial in original.plan.trials:
        allocation = dict(trial.allocation)
        fixed = plan_stock_budget(
            decoder,
            **{**run, "search": "fixed", "fixed_allocation": allocation},
            expected_model_sha256=original.model_sha256,
            expected_menu_sha256=original.menu_sha256,
        )
        allocation.clear()
        assert fixed.plan.status == "selected" and fixed.plan.search == "fixed"
        assert fixed.plan.allocations_considered == 1
        assert fixed.plan.trials == (trial,)
        assert fixed.plan.allocation == fixed.fixed_allocation == trial.allocation
        assert fixed.report()["fixed_allocation"] == trial.allocation
        assert fixed.menu_sha256 == original.menu_sha256
        assert all(len(row) == 1 for row in fixed.plan.candidates.values())
        assert fixed.sample_capacity_bytes <= original.sample_capacity_bytes
        assert set(fixed.plan.projections) == {
            name for name, label in trial.allocation.items() if label != "fp"
        }
        if trial.allocation == original.plan.allocation:
            assert fixed.plan.ranking_report == original.plan.ranking_report


def test_fixed_assignment_requirements_precede_fitting(scored_pair):
    decoder, run, _ = scored_pair
    run["fit_documents"].unlink()
    with pytest.raises(ValueError, match="together"):
        plan_stock_budget(decoder, **run, fixed_allocation={})
    run["search"] = "fixed"
    for allocation, reason in [
        (None, "together"),
        ({}, "exactly one"),
        (dict.fromkeys(run["layers"], "fp"), "packed projection"),
        (dict.fromkeys(run["layers"], "other"), "Unknown precision"),
    ]:
        with pytest.raises(ValueError, match=reason):
            plan_stock_budget(decoder, **run, fixed_allocation=allocation)
    run.update(max_checkpoint_bytes=1)
    choice = dict.fromkeys(run["layers"], "four")
    result = plan_stock_budget(decoder, **run, fixed_allocation=choice)
    assert result.plan.status == "checkpoint_infeasible"
    assert result.report()["fixed_allocation"] == choice
    assert result.plan.search == "fixed" and not result.plan.trials
