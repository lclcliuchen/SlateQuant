"""Measure shared quantization of actual Llama query, key and value inputs on CPU."""

import argparse
import json
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from math import prod

import torch
from cpu_experiment import (
    bitwise_equal,
    environment,
    measure,
    observe_projections,
    tensor_fingerprint,
    torch_backend,
)

import slatequant.projection as projection
from slatequant import PackedProjection, run_projections
from slatequant.benchmark import _counts
from slatequant.evaluation import _storage_report

NAMES = ("q", "k", "v")
CONTEXT = 128


def _fixture(transformers, args):
    config = transformers.LlamaConfig(
        vocab_size=257,
        hidden_size=args.hidden_width,
        intermediate_size=2 * args.hidden_width,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=CONTEXT,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(args.seed)
        model = transformers.LlamaForCausalLM(config).eval()

    attention = model.model.layers[1].self_attn
    sources = {name: getattr(attention, f"{name}_proj") for name in NAMES}
    captured = {}

    def capture(name):
        def save(_module, inputs, output):
            captured[name] = inputs[0], output

        return save

    generator = torch.Generator(device="cpu").manual_seed(args.seed ^ 1245)
    tokens = torch.randint(
        3, config.vocab_size, (1, args.rows), generator=generator, device="cpu"
    )
    with ExitStack() as hooks:
        for name, module in sources.items():
            hooks.enter_context(module.register_forward_hook(capture(name)))
        model(input_ids=tokens, use_cache=False)
    values = captured["q"][0]
    if any(source is not values for source, _ in captured.values()):
        raise ValueError(
            "Llama did not pass one shared input tensor to its projections"
        )
    outputs = {name: captured[name][1] for name in NAMES}
    return tokens, values, sources, outputs


def _pack(sources, args):
    residual = {
        name: args.residual_columns
        if name != "v" or args.value_residual_columns is None
        else args.value_residual_columns
        for name in NAMES
    }
    layers, banks = {}, {}
    for name, bits in zip(NAMES, args.weight_bits, strict=True):
        layer = PackedProjection.from_linear(
            sources[name],
            bits=bits,
            activation_bits=args.activation_bits,
            activation_mode=args.mode,
            group_size=args.group_size,
            residual_columns=tuple(residual[name]),
        )
        columns = tuple(layer.residual_columns.tolist())
        layers[name] = layer
        banks.setdefault(columns, {})[name] = layer
    return layers, tuple(banks.values())


def _prepare(banks, values):
    return tuple(
        next(iter(bank.values())).prepare_activations(values) for bank in banks
    )


def _grouped(banks, inputs):
    outputs = {}
    for bank, values in zip(banks, inputs, strict=True):
        if len(bank) == 1:
            ((name, layer),) = bank.items()
            outputs[name] = layer(values)
        else:
            outputs.update(run_projections(bank, values))
    return outputs


@contextmanager
def _observe_activation_work():
    work = {
        "native_calls": 0,
        "native_row_groups": 0,
        "torch_calls": 0,
        "torch_row_groups": 0,
    }
    torch_quantize = projection._activation_parameters
    native_quantize = projection.native_activation_groups

    def trace_torch(values, geometry, included):
        result = torch_quantize(values, geometry, included)
        work["torch_calls"] += 1
        work["torch_row_groups"] += prod(values.shape[:-1])
        return result

    def trace_native(rows, geometry, included=None, *, packed=True):
        result = native_quantize(rows, geometry, included, packed=packed)
        if result is not None:
            work["native_calls"] += 1
            work["native_row_groups"] += rows.shape[0] * geometry.groups
        return result

    try:
        projection._activation_parameters = trace_torch
        projection.native_activation_groups = trace_native
        yield work
    finally:
        projection._activation_parameters = torch_quantize
        projection.native_activation_groups = native_quantize


def _observe(operation):
    with _observe_activation_work() as quantization, observe_projections() as calls:
        result = operation()
    return result, {"quantization": quantization, "native_projection_calls": calls}


def _output_paths(layers, banks, values, snapshots):
    return {
        "separate": lambda: {name: layer(values) for name, layer in layers.items()},
        "grouped": lambda: _grouped(banks, (values,) * len(banks)),
        "grouped_prepared": lambda: _grouped(banks, snapshots),
    }


def _observe_paths(layers, banks, values, prepare):
    snapshots, preparation = _observe(prepare)
    reports = {"prepare": preparation}
    outputs = {}
    for route, operation in _output_paths(layers, banks, values, snapshots).items():
        outputs[route], reports[route] = _observe(operation)
    return snapshots, outputs, reports


def _verify(layers, banks, values, prepare):
    snapshots, default, default_reports = _observe_paths(layers, banks, values, prepare)
    with torch_backend():
        portable, torch_only, torch_reports = _observe_paths(
            layers, banks, values, prepare
        )
    reference = default["separate"]
    if any(not torch.isfinite(value).all() for value in reference.values()):
        raise ValueError("The packed outputs were nonfinite")
    for backend, paths in (("default", default), ("torch", torch_only)):
        for route, outputs in paths.items():
            if any(not bitwise_equal(reference[name], outputs[name]) for name in NAMES):
                raise ValueError(f"The {backend} {route} outputs differed")
    if any(
        not bitwise_equal(a, b)
        for left, right in zip(snapshots, portable, strict=True)
        for a, b in zip(
            (*left._groups, left._residual),
            (*right._groups, right._residual),
            strict=True,
        )
    ):
        raise ValueError("The default and Torch-only snapshots differed")
    return snapshots, reference, {"default": default_reports, "torch": torch_reports}


def _error(candidate, reference):
    delta = candidate.double() - reference.double()
    return {
        "max_abs": float(delta.abs().max()),
        "rmse": float(delta.square().mean().sqrt()),
    }


@torch.inference_mode()
def run(args):
    warmup, repeats = _counts(args.warmup, args.repeats)
    if not 1 <= args.rows <= CONTEXT:
        raise ValueError(f"Use 1 to {CONTEXT} input tokens")
    if not 0 <= args.seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit seed")

    import transformers

    with torch.autocast("cpu", enabled=False):
        tokens, values, sources, dense_outputs = _fixture(transformers, args)
        layers, banks = _pack(sources, args)
        prepare = partial(_prepare, banks, values)
        snapshots, outputs, route_checks = _verify(layers, banks, values, prepare)
        operations = {
            **_output_paths(layers, banks, values, snapshots),
            "prepare": prepare,
        }
        timed = {
            (backend, route): (context, operation)
            for backend, context in (("default", nullcontext), ("torch", torch_backend))
            for route, operation in operations.items()
        }
        timed[("dense", "separate")] = (
            nullcontext,
            lambda: {name: module(values) for name, module in sources.items()},
        )
        timing = measure(timed, warmup=warmup, repeats=repeats, rows=args.rows)

    return {
        "schema": "slatequant-cpu-qkv-experiment/1",
        "environment": {**environment(), "transformers": transformers.__version__},
        "fixture": {
            "seed": args.seed,
            "decoder_layer": 1,
            "input_shape": list(values.shape),
            "attention_heads": 8,
            "kv_heads": 2,
            "tokens_sha256": tensor_fingerprint(tokens),
            "activations_sha256": tensor_fingerprint(values),
        },
        "activation_layout": {
            "bits": args.activation_bits,
            "mode": args.mode,
            "dtype": layers["q"].shape.activation_dtype,
            "group_size": args.group_size,
        },
        "projections": {
            name: {
                "weight_bits": layers[name].shape.bits,
                "output_shape": list(outputs[name].shape),
                "residual_columns": layers[name].residual_columns.tolist(),
                "exact_output_elements": outputs[name].numel(),
                "output_sha256": tensor_fingerprint(outputs[name]),
                "packed_parameters_sha256": tensor_fingerprint(
                    *layers[name].state_dict().values()
                ),
                "error_against_dense": _error(outputs[name], dense_outputs[name]),
                "storage": _storage_report(
                    layers[name], sources[name].weight, sources[name].bias
                ),
            }
            for name in NAMES
        },
        "shared_activation_groups": [
            {
                "projections": list(bank),
                "prepared_code_bytes": snapshot.code_bytes,
                "prepared_payload_bytes": snapshot.payload_bytes,
            }
            for bank, snapshot in zip(banks, snapshots, strict=True)
        ],
        "observed_routes": route_checks,
        "warmup": warmup,
        "repeats": repeats,
        "timings": {
            backend: {
                route: result
                for (path, route), result in timing.items()
                if path == backend
            }
            for backend in ("default", "torch", "dense")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument(
        "--hidden-width", type=int, choices=(128, 256, 512), default=256
    )
    parser.add_argument(
        "--weight-bits",
        type=int,
        nargs=3,
        choices=(4, 8),
        default=(4, 8, 8),
        help="Weight bit widths in query, key, value order.",
    )
    parser.add_argument("--activation-bits", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--mode", choices=("symmetric", "affine", "min-offset"), default="affine"
    )
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--residual-columns", type=int, nargs="*", default=(2, 17))
    parser.add_argument(
        "--value-residual-columns",
        type=int,
        nargs="*",
        help="Override the value projection's residual columns.",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=4909)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        report = run(args)
    except (ValueError, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
