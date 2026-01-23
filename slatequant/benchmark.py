"""Measure projection latency and fidelity with interleaved, synchronized calls."""

import platform
import statistics
from dataclasses import asdict
from math import ceil, sqrt
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from .evaluation import _kernel_options, _reference_inputs, _storage_report
from .projection import _integer


def _counts(warmup, repeats):
    warmup = _integer(warmup, "Warmup count")
    repeats = _integer(repeats, "Repetition count")
    if warmup < 0 or repeats < 1:
        raise ValueError("Use a nonnegative warmup count and at least one repetition")
    return warmup, repeats


def _barrier(device):
    if device.type == "cuda":
        # Only wait for the stream used by the operations under test.
        return torch.cuda.current_stream(device).synchronize
    return None


def _time(operation, barrier):
    if barrier is not None:
        barrier()
    start = perf_counter_ns()
    value = operation()
    if barrier is not None:
        barrier()
    elapsed = perf_counter_ns() - start
    if elapsed <= 0:
        raise RuntimeError("Timing resolution was insufficient for this workload")
    return elapsed, value


def _measure(operations, barrier, warmup, repeats):
    """Rotate the first operation each round, retaining measured invocations only."""
    order = tuple(operations)
    samples = {key: [] for key in order}
    for i in range(-warmup, repeats):
        offset = i % len(order)
        for key in order[offset:] + order[:offset]:
            elapsed, value = _time(operations[key], barrier)
            del value
            if i >= 0:
                samples[key].append(elapsed)
    return samples


def _summary(first, samples, rows):
    middle = statistics.median(samples)
    return {
        "first_call_ns": first,
        "samples_ns": samples,
        "median_ns": middle,
        "p95_ns": sorted(samples)[ceil(0.95 * len(samples)) - 1],
        "rows_per_second": rows * 1e9 / middle,
    }


def _environment(device):
    return {
        "torch": str(torch.__version__),
        "processor_architecture": platform.machine(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "num_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _errors(actual, weight, rows, bias):
    weight = weight.double()
    bias = None if bias is None else bias.double()
    squared = reference = maximum = 0.0
    # Bound comparison workspace even when the measured call spans many rows.
    for start in range(0, len(rows), 256):
        batch = slice(start, start + 256)
        expected = F.linear(rows[batch].double(), weight, bias)
        error = actual[batch].double() - expected
        squared += error.square().sum().item()
        reference += expected.square().sum().item()
        maximum = max(maximum, error.abs().amax().item())
    return {
        "mean_squared_error": squared / actual.numel(),
        "max_absolute_error": maximum,
        "relative_l2_error": sqrt(squared / reference) if reference else None,
    }


@torch.no_grad()
def benchmark_projection(
    projection,
    weight,
    inputs,
    *,
    workload,
    bias=None,
    warmup=2,
    repeats=9,
    fuse_cuda_epilogue=False,
    cuda_tiled=False,
    cuda_mma=False,
    cuda_quantize=False,
):
    """Compare one packed projection, its reusable inputs and a dense FP32 layer.

    Pass CPU tensors for the reference and workload. Move the projection to
    the device under test. Device transfers and numerical checks stay outside
    the timed region. Direct and prepared results must match exactly.
    """
    warmup, repeats = _counts(warmup, repeats)
    weight, rows, bias = _reference_inputs(projection, weight, inputs, workload, bias)
    device = projection.codes.device
    options = _kernel_options(
        device,
        fuse_cuda_epilogue=fuse_cuda_epilogue,
        cuda_tiled=cuda_tiled,
        cuda_mma=cuda_mma,
        cuda_quantize=cuda_quantize,
    )
    barrier = _barrier(device)
    data = rows.to(device)
    dense_weight = weight.to(device)
    dense_bias = bias.to(device) if bias is not None else None
    prepared_options = {
        key: flag for key, flag in options.items() if key != "cuda_quantize"
    }
    calls = {
        "direct": lambda: projection(data, **options),
        "prepare": lambda: projection.prepare_activations(
            data, cuda_quantize=cuda_quantize
        ),
        "prepared": lambda: projection(snapshot, **prepared_options),
        "dense": lambda: F.linear(data, dense_weight, dense_bias),
    }
    first = {}
    with torch.autocast(device_type=device.type, enabled=False):
        first["direct"], direct = _time(calls["direct"], barrier)
        if not torch.isfinite(direct).all():
            raise ValueError("Packed projection produced non-finite output")
        first["prepare"], snapshot = _time(calls["prepare"], barrier)
        first["prepared"], reused = _time(calls["prepared"], barrier)
        if not torch.equal(direct, reused):
            raise ValueError("Prepared and direct projection outputs differ")
        del reused
        actual = direct.cpu()
        del direct
        first["dense"], baseline = _time(calls["dense"], barrier)
        if not torch.isfinite(baseline).all():
            raise ValueError("Dense FP32 projection produced non-finite output")
        del baseline
        samples = _measure(calls, barrier, warmup, repeats)
        error = _errors(actual, weight, rows, bias)

    return {
        "schema": "slatequant-projection-benchmark/1",
        "workload": workload,
        "environment": _environment(device),
        "input_rows": len(rows),
        "projection": asdict(projection.shape),
        "requested_cuda_options": options,
        "warmup": warmup,
        "repeats": repeats,
        "timings": {
            key: _summary(first[key], values, len(rows))
            for key, values in samples.items()
        },
        "storage": {
            **_storage_report(projection, weight, bias),
            "prepared_payload_bytes": snapshot.payload_bytes,
        },
        "error": error,
    }
