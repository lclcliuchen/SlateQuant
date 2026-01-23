"""Exercise seeded and local GPT-2 CPU experiments on the installed package."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import slatequant
from slatequant import _cpu

pytest.importorskip("transformers")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _run(directory, *options):
    paths = [
        str(Path(slatequant.__file__).resolve().parents[1]),
        os.environ.get("PYTHONPATH"),
    ]
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES / "cpu_decoder.py"),
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--continuation-length",
            "3",
            *options,
        ],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(completed.stdout)


def _check_report(report, prompt_length):
    assert report["schema"] == "slatequant-cpu-decoder-experiment/1"
    assert report["environment"]["device"] == "cpu"
    assert report["environment"]["num_threads"] == 1
    assert report["exact_backend_scores"] == 3
    assert report["tokens"]["prompt_length"] == prompt_length
    assert report["tokens"]["continuation_length"] == 3
    assert len(report["packed_score_sha256"]) == 64
    assert [score["position"] for score in report["packed_scores"]] == list(
        range(prompt_length, prompt_length + 3)
    )
    assert all(
        score["negative_log_likelihood"] >= 0 for score in report["packed_scores"]
    )
    assert len(report["model"]["packed_projections"]) == 8
    assert report["native_projection_calls"]["torch"] == []
    for route in ("default", "dense", "torch"):
        result = report["paths"][route]
        assert result["peak_cached_tokens"] == prompt_length + 2
        assert result["peak_cache_bytes"] > 0
        for phase in ("first_score", "following_scores", "complete"):
            assert len(result["timings"][phase]["samples_ns"]) == 1
            assert result["timings"][phase]["median_ns"] > 0
    assert (
        report["paths"]["default"]["mean_negative_log_likelihood"]
        == (report["paths"]["torch"]["mean_negative_log_likelihood"])
    )
    assert (
        report["paths"]["default"]["model_tensor_bytes"]
        < (report["paths"]["dense"]["model_tensor_bytes"])
    )


def test_seeded_cpu_decoder_experiment_observes_actual_prefill(tmp_path):
    report = _run(tmp_path, "--prompt-length", "17", "--prefill-chunk-size", "17")
    _check_report(report, 17)
    assert report["model"]["kind"] == "seeded"
    assert report["model"]["hidden_width"] == 129
    native = _cpu._NATIVE_ROWS.get(4) and _cpu._numpy_buffers_available()
    prefill = {
        call["rows"]: call["calls"]
        for call in report["native_projection_calls"]["default"]
    }
    assert prefill.get(17, 0) == (8 if native and _cpu._NATIVE_ROW_LIMIT >= 17 else 0)


def test_cpu_decoder_experiment_loads_local_trained_safetensors(tmp_path):
    prepare = runpy.run_path(str(EXAMPLES / "train_byte_model.py"))["prepare"]
    directory = tmp_path / "local-model"
    with torch.random.fork_rng(devices=[]):
        prepare(EXAMPLES / "byte-corpus.txt", directory, steps=1, seed=446)
    report = _run(
        tmp_path,
        "--model",
        str(directory / "dense"),
        "--tokens",
        str(directory / "heldout.jsonl"),
        "--prompt-length",
        "16",
        "--prefill-chunk-size",
        "16",
    )
    _check_report(report, 16)
    assert report["model"]["kind"] == "local-safetensors"
    assert report["model"]["hidden_width"] == 32
    assert len(report["model"]["source_sha256"]) == 64
    assert report["tokens"]["source"] == "local-json"
