"""Check packed CPU routing at row, geometry and activation-buffer boundaries."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from cpu_experiment import (
    bitwise_equal,
    environment,
    measure,
    observe_projections,
    tensor_fingerprint,
    torch_backend,
)

from slatequant import PackedProjection, run_projections
from slatequant.benchmark import _counts
from slatequant.projection import _CPU_ACTIVATION_TILE_ELEMENTS


@dataclass(frozen=True)
class Case:
    rows: int
    inputs: int
    group_size: int
    layers: tuple[tuple[int, int, str], ...]


CASES = {
    "single-row": Case(1, 33, 32, ((32, 4, "dense"),)),
    "narrow-at-16": Case(16, 8, 8, ((32, 4, "dense"), (32, 4, "dense"))),
    "narrow-at-17": Case(17, 8, 8, ((32, 4, "dense"), (32, 4, "dense"))),
    "mixed-at-17": Case(17, 8, 8, ((64, 4, "dense"), (16, 8, "2:4"))),
    "at-arm-cap": Case(128, 33, 32, ((32, 4, "dense"),)),
    "above-arm-cap": Case(129, 33, 32, ((32, 4, "dense"),)),
    "at-raw-budget": Case(128, 2048, 128, ((16, 4, "dense"),)),
    "above-raw-budget": Case(128, 2049, 128, ((16, 4, "dense"),)),
}


def _measure_case(name, case, seed, warmup, repeats):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.randn(case.rows, case.inputs, generator=generator, device="cpu")
    layers = {
        f"layer_{index}": PackedProjection.from_weight(
            torch.randn(outputs, case.inputs, generator=generator, device="cpu"),
            bits=bits,
            group_size=case.group_size,
            bias=torch.randn(outputs, generator=generator, device="cpu"),
            sparsity=sparsity,
            activation_bits=4,
            activation_mode="affine",
            residual_columns=(2,),
        )
        for index, (outputs, bits, sparsity) in enumerate(case.layers)
    }
    first = layers["layer_0"]
    prepared = first.prepare_activations(data)
    arguments = {"direct": data, "prepared": prepared}
    observed = {}
    operations = {}
    with torch_backend():
        expected = run_projections(layers, prepared)
    if not all(torch.isfinite(value).all() for value in expected.values()):
        raise ValueError(f"{name} produced nonfinite projection output")
    for backend, context in (("default", nullcontext), ("torch", torch_backend)):
        observed[backend] = {}
        for phase, argument in arguments.items():
            with context(), observe_projections() as calls:
                actual = run_projections(layers, argument)
            if tuple(actual) != tuple(expected) or not all(
                bitwise_equal(value, expected[key]) for key, value in actual.items()
            ):
                raise ValueError(f"{name} changed output values or bank order")
            observed[backend][phase] = calls
            operations[f"{backend}_{phase}"] = (
                context,
                lambda argument=argument: run_projections(layers, argument),
            )

    return {
        "case": name,
        "seed": seed,
        "rows": case.rows,
        "inputs": case.inputs,
        "group_size": case.group_size,
        "padded_activation_elements": (
            case.rows * first.shape.groups * first.shape.stored_width
        ),
        "prepared_payload_bytes": prepared.payload_bytes,
        "layers": [
            {"output_width": width, "weight_bits": bits, "sparsity": sparsity}
            for width, bits, sparsity in case.layers
        ],
        "activations_sha256": tensor_fingerprint(data),
        "output_sha256": tensor_fingerprint(*expected.values()),
        "bit_exact_output_elements": sum(value.numel() for value in expected.values()),
        "native_projection_calls": observed,
        "timings": measure(operations, warmup=warmup, repeats=repeats, rows=case.rows),
    }


@torch.inference_mode()
def run(args):
    warmup, repeats = _counts(args.warmup, args.repeats)
    if not 0 <= args.seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit seed")
    selected = set(args.case or CASES)
    with torch.autocast("cpu", enabled=False):
        cases = [
            _measure_case(name, case, args.seed ^ index, warmup, repeats)
            for index, (name, case) in enumerate(CASES.items())
            if name in selected
        ]
    return {
        "schema": "slatequant-cpu-dispatch-experiment/1",
        "environment": environment(),
        "seed": args.seed,
        "warmup": warmup,
        "repeats": repeats,
        "raw_activation_element_limit": _CPU_ACTIVATION_TILE_ELEMENTS,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=tuple(CASES),
        action="append",
        help="Run only this case. Repeat to select several.",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=58724)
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
