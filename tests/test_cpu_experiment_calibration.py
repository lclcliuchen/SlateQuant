"""Verify the calibration experiment uses held-out rows and reports the selected solver."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import slatequant

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    ("sparsity", "feedback", "selection"),
    [("dense", "gptq", "magnitude"), ("2:4", "sparsegpt", "activation")],
)
def test_cpu_calibration_experiment_checks_fit_and_held_out_rows(
    tmp_path, sparsity, feedback, selection
):
    paths = [
        str(Path(slatequant.__file__).resolve().parents[1]),
        os.environ.get("PYTHONPATH"),
    ]
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES / "cpu_calibration.py"),
            "--sparsity",
            sparsity,
            "--sparsity-selection",
            selection,
            "--inputs",
            "17",
            "--outputs",
            "7",
            "--group-size",
            "8",
            "--fit-rows",
            "13",
            "--held-out-rows",
            "9",
            "--batch-rows",
            "5",
            "--repeats",
            "1",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        check=True,
        timeout=40,
    )
    report = json.loads(completed.stdout)
    assert report["schema"] == "slatequant-cpu-calibration-experiment/1"
    assert report["environment"]["device"] == "cpu"
    assert report["environment"]["num_threads"] == 1
    assert list(report["methods"]) == ["unclipped", "clip", feedback]
    datasets = report["datasets"]
    assert {name: value["rows"] for name, value in datasets.items()} == {
        "fit": 13,
        "held_out": 9,
        "shifted": 9,
    }
    assert len({value["sha256"] for value in datasets.values()}) == 3
    results = report["methods"]
    baseline = results["unclipped"]["errors"]["fit"]["mean_squared_error"]
    clipped = results["clip"]["errors"]["fit"]["mean_squared_error"]
    fitted = results[feedback]["errors"]["fit"]["mean_squared_error"]
    assert fitted <= clipped + 1e-8
    assert clipped <= baseline + 1e-8
    assert results[feedback]["solver"]["selected_fit_mse"] == pytest.approx(fitted)
    assert results[feedback]["selected_method"] in {feedback, "clip"}
    assert all(set(result["errors"]) == set(datasets) for result in results.values())
    assert all(
        result["storage"]["packed_payload_bytes"] > 0 for result in results.values()
    )
    assert all(len(rec["samples_ns"]) == 1 for rec in report["fit_timings"].values())
