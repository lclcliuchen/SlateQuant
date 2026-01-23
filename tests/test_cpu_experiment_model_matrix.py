"""Check the installed CPU model matrix against each real decoder layout."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import slatequant
from slatequant import _cpu

pytest.importorskip("transformers")

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cpu_model_matrix.py"


def _run(directory, *options, check=True):
    paths = [
        str(Path(slatequant.__file__).resolve().parents[1]),
        os.environ.get("PYTHONPATH"),
    ]
    return subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--prompt-length",
            "17",
            "--continuation-length",
            "3",
            "--prefill-chunk-size",
            "17",
            *options,
        ],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        check=check,
        timeout=60,
    )


def _check_native_calls(result, projection_count, num_bits, sparsity):
    operators = _cpu._NATIVE_ROWS if sparsity == "dense" else _cpu._NATIVE_SPARSE_ROWS
    has_native = num_bits in operators and _cpu._numpy_buffers_available()
    expected = []
    if has_native:
        expected.append(
            {
                "rows": 1,
                "weight_bits": num_bits,
                "sparsity": sparsity,
                "calls": 2 * projection_count,
            }
        )
        if _cpu._NATIVE_ROW_LIMIT >= 17:
            expected.append(
                {
                    "rows": 17,
                    "weight_bits": num_bits,
                    "sparsity": sparsity,
                    "calls": projection_count,
                }
            )
    assert result["native_projection_calls"] == {"default": expected, "torch": []}


def test_cpu_model_matrix_checks_five_stock_families(tmp_path):
    report = json.loads(_run(tmp_path).stdout)
    assert report["schema"] == "slatequant-cpu-stock-matrix/1"
    assert report["environment"]["num_threads"] == 1
    assert report["environment"]["device"] == "cpu"
    assert report["precision"] == {
        "bits": 4,
        "mode": "min-offset",
        "activation_dtype": "float16",
        "group_size": 32,
        "sparsity": "dense",
    }
    families = report["families"]
    projection_counts = {"gpt2": 4, "llama": 7, "opt": 6, "falcon": 4, "mistral": 7}
    assert list(families) == list(projection_counts)
    assert len({result["token_sha256"] for result in families.values()}) == 1
    assert len({result["dense_tensors_sha256"] for result in families.values()}) == 5
    assert len({result["packed_tensors_sha256"] for result in families.values()}) == 5
    for family, result in families.items():
        count = projection_counts[family]
        assert len(result["packed_projections"]) == count
        assert result["exact_backend_scores"] == 3
        assert [score["position"] for score in result["packed_scores"]] == [17, 18, 19]
        assert 0 <= result["dense_comparison"]["top1_agreement_count"] <= 3
        _check_native_calls(result, count, 4, "dense")
        assert result["sliding_window"] == (16 if family == "mistral" else None)
        peak = 15 if family == "mistral" else 19
        paths = result["paths"]
        assert (
            paths["default"]["model_tensor_bytes"]
            < paths["dense"]["model_tensor_bytes"]
        )
        assert (
            paths["default"]["mean_negative_log_likelihood"]
            == paths["torch"]["mean_negative_log_likelihood"]
        )
        for path in paths.values():
            assert path["peak_cached_tokens"] == peak
            assert path["peak_cache_bytes"] == paths["dense"]["peak_cache_bytes"]
            assert path["peak_cache_bytes"] > 0
            assert all(
                len(phase["samples_ns"]) == 1 for phase in path["timings"].values()
            )


def test_cpu_model_matrix_accepts_sparse_int8_and_family_selection(tmp_path):
    report = json.loads(
        _run(
            tmp_path,
            "--family",
            "mistral",
            "--family",
            "opt",
            "--bits",
            "8",
            "--sparsity",
            "2:4",
        ).stdout
    )
    assert list(report["families"]) == ["opt", "mistral"]
    assert report["precision"]["bits"] == 8
    assert report["precision"]["sparsity"] == "2:4"
    for family, index, count in (("opt", 2, 6), ("mistral", 4, 7)):
        result = report["families"][family]
        assert result["fixture_seed"] == (report["seed"] ^ index)
        assert result["exact_backend_scores"] == 3
        _check_native_calls(result, count, 8, "2:4")


def test_cpu_model_matrix_rejects_oversized_context(tmp_path):
    failed = _run(tmp_path, "--prompt-length", "127", check=False)
    assert failed.returncode == 2
    assert "fixtures fit at most 128 tokens" in failed.stderr
    assert failed.stdout == ""
