"""Shared measurement helpers for the standalone CPU examples."""

import json
import platform
from contextlib import contextmanager
from hashlib import sha256

import numpy as np
import torch

from slatequant import __version__, _cpu
from slatequant.benchmark import _counts, _environment, _summary, _time


@contextmanager
def torch_backend():
    """Select the Torch CPU implementation for the duration of one operation."""
    overrides = {
        "_NATIVE_ROWS": {},
        "_NATIVE_SPARSE_ROWS": {},
        "_NATIVE_QUANTIZE": None,
        "_NATIVE_MIN_OFFSET": None,
        "_NATIVE_FINITE_FLOAT32": None,
        "_NATIVE_RAW_ROWS": None,
        "_NATIVE_RAW_AFFINE_ROWS": None,
        "_NATIVE_RAW_ROWS4": None,
        "_NATIVE_RAW_AFFINE_ROWS4": None,
        "_NATIVE_RAW_BANK": None,
        "_NATIVE_RAW_AFFINE_BANK": None,
        "_NATIVE_RAW_BANK4": None,
        "_NATIVE_RAW_AFFINE_BANK4": None,
        "_NATIVE_RAW_SPARSE_ROWS": None,
        "_NATIVE_RAW_SPARSE_AFFINE_ROWS": None,
        "_NATIVE_RAW_SPARSE_ROWS4": None,
        "_NATIVE_RAW_SPARSE_AFFINE_ROWS4": None,
        "_NATIVE_RAW_SPARSE_BANK": None,
        "_NATIVE_RAW_SPARSE_AFFINE_BANK": None,
        "_NATIVE_RAW_SPARSE_BANK4": None,
        "_NATIVE_RAW_SPARSE_AFFINE_BANK4": None,
        "_NATIVE_RAW_MIN_OFFSET": None,
        "_NATIVE_RAW_MIN_OFFSET_BANK": None,
    }
    originals = {name: getattr(_cpu, name) for name in overrides}
    try:
        for name, value in overrides.items():
            setattr(_cpu, name, value)
        yield
    finally:
        for name, value in originals.items():
            setattr(_cpu, name, value)


@contextmanager
def observe_projections():
    """Capture successful native calls outside the timed samples."""
    calls = []
    dense, sparse = _cpu._NATIVE_ROWS, _cpu._NATIVE_SPARSE_ROWS
    raw_names = (
        ("_NATIVE_RAW_ROWS", "dense"),
        ("_NATIVE_RAW_AFFINE_ROWS", "dense"),
        ("_NATIVE_RAW_ROWS4", "dense"),
        ("_NATIVE_RAW_AFFINE_ROWS4", "dense"),
        ("_NATIVE_RAW_BANK", "dense"),
        ("_NATIVE_RAW_AFFINE_BANK", "dense"),
        ("_NATIVE_RAW_BANK4", "dense"),
        ("_NATIVE_RAW_AFFINE_BANK4", "dense"),
        ("_NATIVE_RAW_SPARSE_ROWS", "2:4"),
        ("_NATIVE_RAW_SPARSE_AFFINE_ROWS", "2:4"),
        ("_NATIVE_RAW_SPARSE_ROWS4", "2:4"),
        ("_NATIVE_RAW_SPARSE_AFFINE_ROWS4", "2:4"),
        ("_NATIVE_RAW_SPARSE_BANK", "2:4"),
        ("_NATIVE_RAW_SPARSE_AFFINE_BANK", "2:4"),
        ("_NATIVE_RAW_SPARSE_BANK4", "2:4"),
        ("_NATIVE_RAW_SPARSE_AFFINE_BANK4", "2:4"),
        ("_NATIVE_RAW_MIN_OFFSET", "min-offset"),
        ("_NATIVE_RAW_MIN_OFFSET_BANK", "min-offset-bank"),
    )
    raw_originals = {name: getattr(_cpu, name) for name, _ in raw_names}

    def record(operator, bits, sparsity):
        def project(*arguments):
            result = operator(*arguments)
            calls.append(
                {
                    "rows": arguments[0].shape[0],
                    "weight_bits": bits,
                    "sparsity": sparsity,
                }
            )
            return result

        return project

    def record_raw(operator, sparsity):
        def project(*arguments):
            result = operator(*arguments)
            base = 11 + (sparsity == "2:4")
            if len(arguments) == base + 1:
                rows, bits = arguments[-3], arguments[-4]
            else:
                rows, bits = arguments[-2], arguments[-3]
            calls.append(
                {
                    "rows": rows,
                    "weight_bits": bits,
                    "sparsity": sparsity,
                }
            )
            return result

        return project

    def record_bank(operator, sparsity):
        def project(*arguments):
            result = operator(*arguments)
            base = 11 + (sparsity == "2:4")
            if len(arguments) == base + 1:
                rows, bits = arguments[-4], arguments[-3]
            else:
                rows, bits = arguments[-3], arguments[-2]
            for _ in arguments[1]:
                calls.append(
                    {"rows": rows, "weight_bits": bits, "sparsity": sparsity}
                )
            return result

        return project

    def record_min_offset_row(operator):
        def project(*arguments):
            result = operator(*arguments)
            if result is not False:
                calls.append(
                    {
                        "rows": arguments[-2],
                        "weight_bits": arguments[-4],
                        "sparsity": "2:4" if arguments[2] is not None else "dense",
                    }
                )
            return result

        return project

    def record_min_offset_bank(operator):
        def project(*arguments):
            result = operator(*arguments)
            if result is not False:
                rows, bits = arguments[-4], arguments[-3]
                for mask in arguments[2]:
                    calls.append(
                        {
                            "rows": rows,
                            "weight_bits": bits,
                            "sparsity": ("2:4" if mask is not None else "dense"),
                        }
                    )
            return result

        return project

    try:
        _cpu._NATIVE_ROWS = {
            bits: record(operator, bits, "dense") for bits, operator in dense.items()
        }
        _cpu._NATIVE_SPARSE_ROWS = {
            bits: record(operator, bits, "2:4") for bits, operator in sparse.items()
        }
        for name, sparsity in raw_names:
            original = raw_originals[name]
            if original is not None:
                if name == "_NATIVE_RAW_MIN_OFFSET":
                    wrapper = record_min_offset_row(original)
                elif name == "_NATIVE_RAW_MIN_OFFSET_BANK":
                    wrapper = record_min_offset_bank(original)
                elif "BANK" in name:
                    wrapper = record_bank(original, sparsity)
                else:
                    wrapper = record_raw(original, sparsity)
                setattr(_cpu, name, wrapper)
        yield calls
    finally:
        _cpu._NATIVE_ROWS, _cpu._NATIVE_SPARSE_ROWS = dense, sparse
        for name, _ in raw_names:
            setattr(_cpu, name, raw_originals[name])


def environment():
    extension = getattr(_cpu, "_native_cpu", None)
    return {
        **_environment(torch.device("cpu")),
        "platform": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "slatequant": __version__,
        "native_extension": extension is not None,
        "arm_dot_product": bool(getattr(extension, "ARM_DOTPROD", False)),
        "configured_native_row_limit": _cpu._NATIVE_ROW_LIMIT,
    }


def bitwise_equal(left, right):
    if left is None or right is None:
        return left is right
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and torch.equal(_byte_view(left), _byte_view(right))
    )


def _byte_view(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def tensor_fingerprint(*tensors):
    digest = sha256()
    for tensor in tensors:
        if tensor is None:
            digest.update(b"null\n")
            continue
        header = json.dumps(
            [str(tensor.dtype), list(tensor.shape)], separators=(",", ":")
        )
        digest.update(header.encode("ascii") + b"\n")
        digest.update(np.from_dlpack(_byte_view(tensor)))
    return digest.hexdigest()


def measure(calls, *, warmup, repeats, rows):
    """Rotate the operation order and keep backend switching outside the timer."""
    warmup, repeats = _counts(warmup, repeats)
    order = tuple(calls)
    samples = {name: [] for name in order}
    for step in range(-warmup, repeats):
        offset = step % len(order)
        for name in order[offset:] + order[:offset]:
            context, operation = calls[name]
            with context():
                elapsed, output = _time(operation, None)
            del output
            if step >= 0:
                samples[name].append(elapsed)
    result = {}
    for name, values in samples.items():
        summary = _summary(values[0], values, rows)
        del summary["first_call_ns"]
        result[name] = summary
    return result
