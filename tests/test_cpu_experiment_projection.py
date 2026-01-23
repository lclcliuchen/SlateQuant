"""Run the CPU projection experiment against the installed package."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import slatequant

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_cpu_projection_experiment_reports_measured_cpu_paths(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES / "cpu_projection.py"),
            "--rows",
            "3",
            "--inputs",
            "33",
            "--outputs",
            "7",
            "--group-size",
            "16",
            "--activation-bits",
            "4",
            "--sparsity",
            "2:4",
            "--mode",
            "min-offset",
            "--activation-dtype",
            "bfloat16",
            "--warmup",
            "0",
            "--repeats",
            "2",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(slatequant.__file__).resolve().parents[1]),
        },
        capture_output=True,
        text=True,
        timeout=40,
        check=True,
    )
    report = json.loads(completed.stdout)
    assert report["schema"] == "slatequant-cpu-projection-experiment/1"
    assert report["environment"]["device"] == "cpu"
    assert report["environment"]["num_threads"] == 1
    assert report["rows"] == 3
    assert report["projection"]["activation_dtype"] == "bfloat16"
    assert report["bit_exact_backend_comparison"]["projection_elements"] == 21
    assert report["native_projection_calls"]["torch"] == {"direct": [], "prepared": []}
    if report["native_projection_calls"]["default"]["direct"]:
        assert report["native_projection_calls"]["default"] == {
            "direct": [{"rows": 3, "weight_bits": 4, "sparsity": "2:4"}],
            "prepared": [{"rows": 3, "weight_bits": 4, "sparsity": "2:4"}],
        }
    for backend in ("default", "torch"):
        assert set(report["timings"][backend]) == {"direct", "prepare", "prepared"}
    assert list(report["timings"]["dense"]) == ["direct"]
    for timings in report["timings"].values():
        for measurement in timings.values():
            assert len(measurement["samples_ns"]) == 2
            assert all(sample > 0 for sample in measurement["samples_ns"])
            assert measurement["p95_ns"] == max(measurement["samples_ns"])
    assert (
        report["storage"]["prepared_payload_bytes"]
        > report["storage"]["prepared_code_bytes"]
    )
    assert all(len(digest) == 64 for digest in report["identity"].values())
    assert report["error_against_dense_float64"]["mean_squared_error"] >= 0


def test_cpu_experiment_distinguishes_signed_zero_and_restores_backend_state():
    utilities = runpy.run_path(str(EXAMPLES / "cpu_experiment.py"))
    positive = torch.zeros(1)
    negative = -positive
    assert not utilities["bitwise_equal"](positive, negative)
    assert utilities["tensor_fingerprint"](positive) != utilities["tensor_fingerprint"](
        negative
    )

    from slatequant import _cpu

    original = _cpu._NATIVE_ROWS
    with pytest.raises(RuntimeError, match="test operation"):
        with utilities["torch_backend"]():
            assert _cpu._NATIVE_ROWS == {}
            raise RuntimeError("test operation")
    assert _cpu._NATIVE_ROWS is original
