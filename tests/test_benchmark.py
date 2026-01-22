"""Projection benchmark invariants that do not depend on machine speed."""

import json
from statistics import median

import pytest
import torch

from slatequant import PackedProjection, benchmark_projection, evaluate_projection
from slatequant.benchmark import _measure, _summary


def _inputs(kind="dense", mode="symmetric"):
    gen = torch.Generator().manual_seed(347)
    weight = torch.randn(49, 67, generator=gen)
    bias = torch.randn(49, generator=gen)
    data = torch.randn(3, 6, 67, generator=gen)
    projection = PackedProjection.from_weight(
        weight,
        bias=bias,
        group_size=32,
        residual_columns=(3, 4, 52),
        activation_mode=mode,
        activation_bits=4,
        sparsity=kind,
    )
    return projection, weight, data


@pytest.mark.parametrize("kind", ["dense", "2:4"])
@pytest.mark.parametrize("mode", ["symmetric", "affine", "min-offset"])
def test_benchmark_measures_verified_outputs_and_payload(kind, mode):
    projection, weight, data = _inputs(kind, mode)
    expected = evaluate_projection(projection, weight, data, workload="layer")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = benchmark_projection(
            projection, weight, data, workload="layer", warmup=0, repeats=3
        )
        assert (data.reshape(-1, 67) @ weight.T).dtype == torch.bfloat16
    assert result["input_rows"] == expected["input_rows"] == 18
    assert result["requested_cuda_options"] == {}
    assert result["environment"]["device"] == "cpu"
    for key, value in result["error"].items():
        assert expected["error"][key] == pytest.approx(value)
    assert result["storage"] == {
        **expected["storage"],
        "prepared_payload_bytes": projection.prepare_activations(data).payload_bytes,
    }
    assert set(result["timings"]) == {"direct", "prepare", "prepared", "dense"}
    for summary in result["timings"].values():
        assert summary["first_call_ns"] > 0
        samples = summary["samples_ns"]
        assert len(samples) == 3
        assert min(samples) > 0
        assert summary["median_ns"] == median(samples)
        assert summary["p95_ns"] == max(samples)
        assert summary["rows_per_second"] == 18e9 / median(samples)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_measure_rotates_work_and_uses_a_barrier_around_every_call():
    trace = []
    operations = {c: lambda key=c: trace.append(key) for c in "abc"}
    samples = _measure(operations, lambda: trace.append("-"), warmup=1, repeats=3)
    assert all(len(values) == 3 for values in samples.values())
    assert "".join(trace) == "".join(f"-{c}-" for c in "cab" + "abc" + "bca" + "cab")


def test_even_median_and_nearest_rank_percentile():
    summary = _summary(899, list(range(20, 0, -1)), rows=3)
    assert summary["median_ns"] == 10.5
    assert summary["p95_ns"] == 19


@pytest.mark.parametrize(
    "counts",
    [
        {"warmup": -1},
        {"repeats": 0},
        {"warmup": True},
        {"repeats": 2.0},
        {"cuda_mma": True},
        {"fuse_cuda_epilogue": True},
    ],
)
def test_rejects_bad_protocol_before_timings(counts):
    projection, weight, data = _inputs()
    with pytest.raises(ValueError):
        benchmark_projection(projection, weight, data, workload="invalid", **counts)


def test_does_not_report_latency_for_mismatched_prepared_results():
    projection, weight, data = _inputs()

    def change_prepared(module, args, output):
        if not isinstance(args[0], torch.Tensor):
            return output + 1

    hook = projection.register_forward_hook(change_prepared)
    try:
        with pytest.raises(ValueError, match="outputs differ"):
            benchmark_projection(projection, weight, data, workload="bad")
    finally:
        hook.remove()


def test_explicit_zero_reference_has_no_relative_error_denominator():
    projection, weight, data = _inputs()
    result = benchmark_projection(
        projection,
        torch.zeros_like(weight),
        data[0, 0],
        bias=torch.zeros(49),
        workload="zeros",
        repeats=1,
        warmup=0,
    )
    assert result["input_rows"] == 1
    assert result["error"]["relative_l2_error"] is None
    assert result["error"]["mean_squared_error"] > 0
    assert result["storage"]["dense_float32_payload_bytes"] == 4 * (49 * 67 + 49)
