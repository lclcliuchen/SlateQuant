"""Check actual CPU dispatch and parity through the standalone experiment."""

import json
import os
import subprocess
import sys
from pathlib import Path

import slatequant
from slatequant import _cpu

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _run(cwd, *options):
    command = [
        sys.executable,
        str(EXAMPLES / "cpu_dispatch.py"),
        "--warmup",
        "0",
        "--repeats",
        "1",
        *options,
    ]
    paths = [
        str(Path(slatequant.__file__).resolve().parents[1]),
        os.environ.get("PYTHONPATH"),
    ]
    completed = subprocess.run(
        command,
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        check=True,
        timeout=40,
    )
    return json.loads(completed.stdout)


def test_cpu_dispatch_experiment_exercises_native_and_portable_boundaries(tmp_path):
    report = _run(tmp_path)
    assert report["schema"] == "slatequant-cpu-dispatch-experiment/1"
    cases = {case["case"]: case for case in report["cases"]}
    assert len(cases) == 8
    assert (
        cases["at-raw-budget"]["padded_activation_elements"]
        == report["raw_activation_element_limit"]
    )
    assert (
        cases["above-raw-budget"]["padded_activation_elements"]
        > report["raw_activation_element_limit"]
    )
    limit = (
        _cpu._NATIVE_ROW_LIMIT
        if _cpu._NATIVE_ROWS and _cpu._numpy_buffers_available()
        else 0
    )
    calls_by_case = {
        "single-row": (1, 1),
        "narrow-at-16": (2, 2),
        "narrow-at-17": (0, 0),
        "mixed-at-17": (2, 2) if _cpu._NATIVE_SPARSE_ROWS.get(8) else (0, 0),
        "at-arm-cap": (1, 1),
        "above-arm-cap": (0, 0),
        "at-raw-budget": (1, 1),
        "above-raw-budget": (0, 1),
    }
    for name, case in cases.items():
        assert case["bit_exact_output_elements"] == case["rows"] * sum(
            layer["output_width"] for layer in case["layers"]
        )
        assert case["native_projection_calls"]["torch"] == {
            "direct": [],
            "prepared": [],
        }
        calls = case["native_projection_calls"]["default"]
        count = calls_by_case[name] if case["rows"] <= limit else (0, 0)
        assert (len(calls["direct"]), len(calls["prepared"])) == count
        for entries in calls.values():
            assert all(call["rows"] == case["rows"] for call in entries)
    selected = _run(tmp_path, "--case", "mixed-at-17")
    assert len(selected["cases"]) == 1
    assert (
        selected["cases"][0]["output_sha256"] == cases["mixed-at-17"]["output_sha256"]
    )
