"""Compare packed CPU projection paths on the same deterministic inputs."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict

import torch
from cpu_experiment import (
    bitwise_equal,
    environment,
    measure,
    observe_projections,
    tensor_fingerprint,
    torch_backend,
)
from torch.nn import functional as F

from slatequant import PackedProjection
from slatequant.benchmark import _counts, _errors
from slatequant.evaluation import _storage_report


def _fixture(rows, inputs, outputs, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def tensor(shape, limit, step):
        return (
            torch.randint(
                -limit,
                limit,
                shape,
                generator=generator,
                device="cpu",
                dtype=torch.int32,
            ).float()
            * step
        )

    weight = tensor((outputs, inputs), 512, 2**-9)
    bias = tensor((outputs,), 128, 2**-10)
    values = tensor((rows, inputs), 2048, 2**-8) + 0.625
    return weight, bias, values


def _verify(layer, values, context):
    with context():
        snapshot = layer.prepare_activations(values)
        with observe_projections() as direct_calls:
            direct = layer(values)
        with observe_projections() as prepared_calls:
            reused = layer(snapshot)
    if not bitwise_equal(direct, reused):
        raise ValueError("Direct and prepared outputs differ in the selected backend")
    return snapshot, direct, {"direct": direct_calls, "prepared": prepared_calls}


@torch.inference_mode()
def run(args):
    warmup, repeats = _counts(args.warmup, args.repeats)
    if min(args.rows, args.inputs, args.outputs) < 1:
        raise ValueError("Rows, inputs and outputs must be positive")
    if not 0 <= args.seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit seed")
    weight, bias, values = _fixture(args.rows, args.inputs, args.outputs, args.seed)
    layer = PackedProjection.from_weight(
        weight,
        bias=bias,
        bits=args.weight_bits,
        activation_bits=args.weight_bits
        if args.activation_bits is None
        else args.activation_bits,
        activation_mode=args.mode,
        activation_dtype=args.activation_dtype,
        group_size=args.group_size,
        sparsity=args.sparsity,
        residual_columns=(2,) if args.inputs > 3 else (),
    )
    with torch.autocast("cpu", enabled=False):
        snapshot, output, default_calls = _verify(layer, values, nullcontext)
        portable, portable_output, torch_calls = _verify(layer, values, torch_backend)
        default_buffers = (*snapshot._groups, snapshot._residual)
        portable_buffers = (*portable._groups, portable._residual)
        if not bitwise_equal(output, portable_output) or not all(
            bitwise_equal(first, second)
            for first, second in zip(default_buffers, portable_buffers, strict=True)
        ):
            raise ValueError("CPU backends produced different packed values")
        if not torch.isfinite(output).all():
            raise ValueError("The projection produced nonfinite values")

        operations = {
            ("default", "direct"): (nullcontext, lambda: layer(values)),
            ("torch", "direct"): (torch_backend, lambda: layer(values)),
            ("default", "prepare"): (
                nullcontext,
                lambda: layer.prepare_activations(values),
            ),
            ("torch", "prepare"): (
                torch_backend,
                lambda: layer.prepare_activations(values),
            ),
            ("default", "prepared"): (nullcontext, lambda: layer(snapshot)),
            ("torch", "prepared"): (torch_backend, lambda: layer(snapshot)),
            ("dense", "direct"): (nullcontext, lambda: F.linear(values, weight, bias)),
        }
        timings = measure(operations, warmup=warmup, repeats=repeats, rows=args.rows)
        error = _errors(output, weight, values, bias)

    return {
        "schema": "slatequant-cpu-projection-experiment/1",
        "environment": environment(),
        "seed": args.seed,
        "rows": args.rows,
        "projection": asdict(layer.shape),
        "warmup": warmup,
        "repeats": repeats,
        "identity": {
            "activations_sha256": tensor_fingerprint(values),
            "dense_parameters_sha256": tensor_fingerprint(weight, bias),
            "packed_parameters_sha256": tensor_fingerprint(
                *layer.state_dict().values()
            ),
            "prepared_sha256": tensor_fingerprint(*default_buffers),
            "output_sha256": tensor_fingerprint(output),
        },
        "bit_exact_backend_comparison": {
            "projection_elements": output.numel(),
            "prepared_elements": sum(
                tensor.numel() for tensor in default_buffers if tensor is not None
            ),
        },
        "native_projection_calls": {"default": default_calls, "torch": torch_calls},
        "timings": {
            backend: {
                name: result
                for (route, name), result in timings.items()
                if route == backend
            }
            for backend in ("default", "torch", "dense")
        },
        "storage": {
            **_storage_report(layer, weight, bias),
            "prepared_code_bytes": snapshot.code_bytes,
            "prepared_payload_bytes": snapshot.payload_bytes,
        },
        "error_against_dense_float64": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--inputs", type=int, default=513)
    parser.add_argument("--outputs", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--weight-bits", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--activation-bits",
        type=int,
        choices=(4, 8),
        help="Defaults to weight precision.",
    )
    parser.add_argument(
        "--mode", choices=("symmetric", "affine", "min-offset"), default="symmetric"
    )
    parser.add_argument("--activation-dtype", choices=("float16", "bfloat16"))
    parser.add_argument("--sparsity", choices=("dense", "2:4"), default="dense")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=78451)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        result = run(args)
    except (ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
