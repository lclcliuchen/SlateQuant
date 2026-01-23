"""Compare CPU weight fitting on separate correlated and shifted activation rows."""

import argparse
import json
from contextlib import nullcontext

import torch
from cpu_experiment import environment, measure, tensor_fingerprint

from slatequant import PackedProjection, calibrate_projection, evaluate_projection
from slatequant.benchmark import _counts


def _generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _correlated_rows(rows, inputs, seed):
    generator = _generator(seed)
    shared = torch.randn(
        rows, (inputs + 3) // 4, generator=generator, device="cpu", dtype=torch.float32
    )
    noise = torch.randn(
        rows, inputs, generator=generator, device="cpu", dtype=torch.float32
    )
    channels = torch.arange(inputs, device="cpu").remainder(8).float() / 8 + 0.5
    return (
        shared.repeat_interleave(4, dim=1)[:, :inputs] * 0.875 + noise * 0.125
    ) * channels


def _fixture(args):
    generator = _generator(args.seed)
    weight = torch.randn(
        args.outputs,
        args.inputs,
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    )
    weight[:, ::11] *= 4
    bias = (
        torch.randn(
            args.outputs, generator=generator, device="cpu", dtype=torch.float32
        )
        * 0.125
    )
    fit = _correlated_rows(args.fit_rows, args.inputs, args.seed ^ 0x51A6)
    held_out = _correlated_rows(args.held_out_rows, args.inputs, args.seed ^ 0x2EC1)
    shifted = held_out.clone()
    shifted[:, 1::2] *= -2
    return weight, bias, {"fit": fit, "held_out": held_out, "shifted": shifted}


def _evaluate(name, fitted, weight, data, batch_rows):
    if isinstance(fitted, PackedProjection):
        layer = fitted
        selected = "unclipped"
        clip = 1.0
        feedback = None
    else:
        layer = fitted.projection
        selected = fitted.weight_method
        clip = fitted.weight_clip
        feedback = {
            "unclipped_fit_mse": fitted.baseline_mean_squared_error,
            "clipping_fit_mse": fitted.clip_mean_squared_error,
            "selected_fit_mse": fitted.mean_squared_error,
            "feedback_fit_mse": fitted.gptq_mean_squared_error
            if name == "gptq"
            else fitted.sparsegpt_mean_squared_error,
        }
    evaluations = {
        split: evaluate_projection(
            layer, weight, rows, batch_rows=batch_rows, workload=f"{name} {split}"
        )
        for split, rows in data.items()
    }
    return {
        "selected_method": selected,
        "weight_clip": clip,
        "solver": feedback,
        "packed_parameters_sha256": tensor_fingerprint(*layer.state_dict().values()),
        "errors": {split: report["error"] for split, report in evaluations.items()},
        "storage": evaluations["fit"]["storage"],
    }


@torch.no_grad()
def run(args):
    warmup, repeats = _counts(args.warmup, args.repeats)
    if (
        min(
            args.inputs,
            args.outputs,
            args.fit_rows,
            args.held_out_rows,
            args.batch_rows,
        )
        < 1
    ):
        raise ValueError("Inputs, outputs, row counts and batch size must be positive")
    if not 0 <= args.seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit seed")
    weight, bias, data = _fixture(args)
    fit = data["fit"]
    options = {
        "bits": args.bits,
        "activation_bits": args.activation_bits,
        "group_size": args.group_size,
        "sparsity": args.sparsity,
        "sparsity_selection": args.sparsity_selection,
        "bias": bias,
        "residual_columns": (2,) if args.inputs > 3 else (),
    }
    feedback = "gptq" if args.sparsity == "dense" else "sparsegpt"
    operations = {
        "unclipped": lambda: PackedProjection.from_weight(
            weight,
            calibration=fit if args.sparsity_selection == "activation" else None,
            **options,
        ),
        "clip": lambda: calibrate_projection(
            weight, fit, batch_rows=args.batch_rows, **options
        ),
        feedback: lambda: calibrate_projection(
            weight, fit, batch_rows=args.batch_rows, weight_method=feedback, **options
        ),
    }
    with torch.autocast("cpu", enabled=False):
        fitted = {name: operation() for name, operation in operations.items()}
        evaluations = {
            name: _evaluate(name, result, weight, data, args.batch_rows)
            for name, result in fitted.items()
        }
        timings = measure(
            {name: (nullcontext, operation) for name, operation in operations.items()},
            warmup=warmup,
            repeats=repeats,
            rows=args.fit_rows,
        )
        for measurement in timings.values():
            del measurement["rows_per_second"]

    return {
        "schema": "slatequant-cpu-calibration-experiment/1",
        "environment": environment(),
        "seed": args.seed,
        "inputs": args.inputs,
        "outputs": args.outputs,
        "weight_bits": args.bits,
        "activation_bits": args.activation_bits,
        "group_size": args.group_size,
        "sparsity": args.sparsity,
        "sparsity_selection": args.sparsity_selection,
        "residual_columns": options["residual_columns"],
        "batch_rows": args.batch_rows,
        "dense_parameters_sha256": tensor_fingerprint(weight, bias),
        "datasets": {
            name: {"rows": len(rows), "sha256": tensor_fingerprint(rows)}
            for name, rows in data.items()
        },
        "warmup": warmup,
        "repeats": repeats,
        "fit_timings": timings,
        "methods": evaluations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparsity", choices=("dense", "2:4"), default="dense")
    parser.add_argument(
        "--sparsity-selection", choices=("magnitude", "activation"), default="magnitude"
    )
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--activation-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--inputs", type=int, default=129)
    parser.add_argument("--outputs", type=int, default=48)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--fit-rows", type=int, default=96)
    parser.add_argument("--held-out-rows", type=int, default=64)
    parser.add_argument("--batch-rows", type=int, default=32)
    parser.add_argument("--seed", type=int, default=48195)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        report = run(args)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
