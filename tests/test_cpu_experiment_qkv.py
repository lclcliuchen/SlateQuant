"""Verify shared quantization using the stock Llama attention geometry."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

import slatequant
from slatequant import _cpu

pytest.importorskip("transformers")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu_qkv.py"


@pytest.mark.parametrize(
    "activation_bits,value_columns,shared",
    [(4, None, [["q", "k", "v"]]), (8, (5, 23), [["q", "k"], ["v"]])],
)
def test_cpu_qkv_experiment_observes_compatible_activation_reuse(
    tmp_path, activation_bits, value_columns, shared
):
    paths = [
        str(Path(slatequant.__file__).resolve().parents[1]),
        os.environ.get("PYTHONPATH"),
    ]
    rows, width, group_size = 17, 128, 64
    options = (
        []
        if value_columns is None
        else ["--value-residual-columns", *map(str, value_columns)]
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--rows",
            str(rows),
            "--hidden-width",
            str(width),
            "--activation-bits",
            str(activation_bits),
            "--warmup",
            "0",
            "--repeats",
            "1",
            *options,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    report = json.loads(completed.stdout)
    assert report["schema"] == "slatequant-cpu-qkv-experiment/1"
    assert report["environment"]["device"] == "cpu"
    assert report["environment"]["num_threads"] == 1
    fixture = report["fixture"]
    assert fixture["input_shape"] == [1, rows, width]
    assert (
        fixture["attention_heads"],
        fixture["kv_heads"],
        fixture["decoder_layer"],
    ) == (8, 2, 1)
    assert len(fixture["tokens_sha256"]) == len(fixture["activations_sha256"]) == 64
    assert report["activation_layout"]["bits"] == activation_bits
    assert report["activation_layout"]["group_size"] == group_size
    assert [
        bucket["projections"] for bucket in report["shared_activation_groups"]
    ] == shared
    for bucket in report["shared_activation_groups"]:
        assert bucket["prepared_code_bytes"] == rows * width * activation_bits // 8
        assert bucket["prepared_payload_bytes"] > bucket["prepared_code_bytes"]
    has_native = (
        {4, 8} <= _cpu._NATIVE_ROWS.keys()
        and _cpu._NATIVE_ROW_LIMIT >= rows
        and _cpu._numpy_buffers_available()
    )
    row_groups = rows * width // group_size
    for name, bits, outputs in (
        ("q", 4, width),
        ("k", 8, width // 4),
        ("v", 8, width // 4),
    ):
        metrics = report["projections"][name]
        assert metrics["weight_bits"] == bits
        assert metrics["output_shape"] == [1, rows, outputs]
        assert metrics["residual_columns"] == list(
            value_columns if name == "v" and value_columns is not None else (2, 17)
        )
        assert metrics["exact_output_elements"] == rows * outputs
        assert math.isfinite(metrics["error_against_dense"]["rmse"])
    for backend, routes in report["observed_routes"].items():
        for route, expected in (
            ("separate", 3 * row_groups),
            ("grouped", len(shared) * row_groups),
            ("prepare", len(shared) * row_groups),
            ("grouped_prepared", 0),
        ):
            observation = routes[route]
            work = observation["quantization"]
            assert work["native_row_groups"] + work["torch_row_groups"] == expected
            calls = observation["native_projection_calls"]
            if backend == "torch" or route == "prepare" or not has_native:
                assert not calls
            else:
                assert [call["weight_bits"] for call in calls] == [4, 8, 8]
            assert len(report["timings"][backend][route]["samples_ns"]) == 1
