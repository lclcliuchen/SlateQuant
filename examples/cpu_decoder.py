"""Benchmark a packed GPT-2 and its dense reference on a fixed CPU continuation."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from pathlib import Path

import torch
from cpu_experiment import (
    environment,
    observe_projections,
    tensor_fingerprint,
    torch_backend,
)

from slatequant import (
    PackedProjection,
    StockBlockPlan,
    benchmark_cached_continuation,
    iter_cached_scores,
    load_verified_stock_model,
    plan_projection_bindings,
)
from slatequant._model_copy import _copy_model
from slatequant.benchmark import _counts
from slatequant.transformers_cli import _PROMPT_LIMIT, _json_file

FIXTURE_CONTEXT = 256


def _load_decoder(args, context):
    if args.model is not None:
        dense, digest = load_verified_stock_model(
            args.model,
            max_template_bytes=args.max_model_bytes,
            max_tensor_bytes=args.max_model_bytes,
        )
        if dense.config.model_type != "gpt2":
            raise ValueError("This experiment requires a local GPT-2 checkpoint")
        return dense, {"kind": "local-safetensors", "source_sha256": digest}

    if context > FIXTURE_CONTEXT:
        raise ValueError(f"The seeded GPT-2 fits at most {FIXTURE_CONTEXT} tokens")
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(
        vocab_size=257,
        n_positions=FIXTURE_CONTEXT,
        n_embd=129,
        n_head=3,
        n_layer=2,
        n_inner=513,
        pad_token_id=0,
        attn_pdrop=0.0,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(args.seed)
        dense = GPT2LMHeadModel(config).eval()
    return dense, {"kind": "seeded", "seed": args.seed}


def _pack_decoder(dense, args):
    packed = _copy_model(dense, operation="CPU decoder comparison")
    names = [name for group in StockBlockPlan().groups(dense.config) for name in group]
    layers = {}
    for name in names:
        source = packed.get_submodule(name)
        inputs = (
            source.in_features
            if isinstance(source, torch.nn.Linear)
            else source.weight.shape[0]
        )
        layers[name] = PackedProjection.from_linear(
            source,
            bits=args.bits,
            activation_bits=args.bits,
            activation_mode=args.mode,
            activation_dtype=args.activation_dtype,
            group_size=args.group_size,
            sparsity=args.sparsity,
            residual_columns=tuple(i for i in (2, 17) if i < inputs),
        )
    plan_projection_bindings(packed, layers).apply()
    return packed, names


def _tokens(args, count, vocabulary):
    if args.tokens is None:
        generator = torch.Generator(device="cpu").manual_seed(args.seed ^ 1245)
        tokens = torch.randint(
            vocabulary, (count,), generator=generator, device="cpu"
        ).tolist()
        source = "seeded"
    else:
        tokens = _json_file(args.tokens, _PROMPT_LIMIT, "benchmark token")
        if not isinstance(tokens, list) or len(tokens) < count:
            raise ValueError(
                "Token JSON must contain at least the requested prompt and continuation"
            )
        tokens = tokens[:count]
        if any(
            type(token) is not int or not 0 <= token < vocabulary for token in tokens
        ):
            raise ValueError(
                "Prompt and continuation tokens must be integers in the model vocabulary"
            )
        source = "local-json"
    return tokens[: args.prompt_length], tokens[args.prompt_length :], source


def _native_histogram(calls):
    counts = Counter(
        (call["rows"], call["weight_bits"], call["sparsity"]) for call in calls
    )
    return [
        {"rows": rows, "weight_bits": bits, "sparsity": sparsity, "calls": count}
        for (rows, bits, sparsity), count in sorted(counts.items())
    ]


def _compare_paths(
    packed,
    dense,
    prompt,
    continuation,
    *,
    workload,
    prefill_chunk_size,
    warmup,
    repeats,
):
    settings = {
        "context_size": len(prompt) + len(continuation),
        "prefill_chunk_size": prefill_chunk_size,
    }
    with torch.autocast("cpu", enabled=False):
        with observe_projections() as default_calls:
            scores = list(iter_cached_scores(packed, prompt, continuation, **settings))
        with torch_backend(), observe_projections() as torch_calls:
            portable = list(
                iter_cached_scores(packed, prompt, continuation, **settings)
            )
        if scores != portable or not all(
            isfinite(score.negative_log_likelihood) for score in scores
        ):
            raise ValueError(
                "The packed CPU backends produced different or nonfinite continuation scores"
            )
        options = {
            "workload": workload,
            "warmup": warmup,
            "repeats": repeats,
            **settings,
        }
        default = benchmark_cached_continuation(
            packed, prompt, continuation, reference=dense, **options
        )
        with torch_backend():
            torch_only = benchmark_cached_continuation(
                packed, prompt, continuation, **options
            )
    score_records = [asdict(score) for score in scores]
    score_bytes = json.dumps(
        score_records,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return {
        "token_sha256": default["token_sha256"],
        "exact_backend_scores": len(scores),
        "packed_score_sha256": sha256(score_bytes).hexdigest(),
        "packed_scores": score_records,
        "dense_comparison": default["comparison"],
        "native_projection_calls": {
            "default": _native_histogram(default_calls),
            "torch": _native_histogram(torch_calls),
        },
        "paths": {
            "default": default["candidate"],
            "dense": default["reference"],
            "torch": torch_only["candidate"],
        },
    }


@torch.no_grad()
def run(args):
    warmup, repeats = _counts(args.warmup, args.repeats)
    if min(args.prompt_length, args.continuation_length, args.prefill_chunk_size) < 1:
        raise ValueError(
            "Prompt, continuation and prefill chunk sizes must be positive"
        )
    if not 0 <= args.seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit seed")
    context = args.prompt_length + args.continuation_length
    dense, provenance = _load_decoder(args, context)
    if context > dense.config.n_positions:
        raise ValueError("The token workload exceeds the GPT-2 context")
    prompt, continuation, token_source = _tokens(args, context, dense.config.vocab_size)
    packed, names = _pack_decoder(dense, args)
    comparison = _compare_paths(
        packed,
        dense,
        prompt,
        continuation,
        workload="Fixed local GPT-2 continuation",
        prefill_chunk_size=args.prefill_chunk_size,
        warmup=warmup,
        repeats=repeats,
    )
    token_sha256 = comparison.pop("token_sha256")
    return {
        "schema": "slatequant-cpu-decoder-experiment/1",
        "environment": environment(),
        "model": {
            **provenance,
            "type": dense.config.model_type,
            "hidden_width": dense.config.n_embd,
            "dense_tensors_sha256": tensor_fingerprint(*dense.state_dict().values()),
            "packed_tensors_sha256": tensor_fingerprint(*packed.state_dict().values()),
            "packed_projections": names,
        },
        "precision": {
            "bits": args.bits,
            "mode": args.mode,
            "activation_dtype": packed.get_submodule(names[0]).shape.activation_dtype,
            "group_size": args.group_size,
            "sparsity": args.sparsity,
        },
        "tokens": {
            "source": token_source,
            "sha256": token_sha256,
            "prompt_length": len(prompt),
            "continuation_length": len(continuation),
            "prefill_chunk_size": args.prefill_chunk_size,
        },
        "warmup": warmup,
        "repeats": repeats,
        **comparison,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local GPT-2 Safetensors directory.")
    parser.add_argument("--tokens", type=Path, help="Local JSON array of token IDs.")
    parser.add_argument("--max-model-bytes", type=int, default=256 << 20)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--continuation-length", type=int, default=12)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--bits", type=int, default=4, choices=(4, 8))
    parser.add_argument(
        "--mode", default="min-offset", choices=("symmetric", "affine", "min-offset")
    )
    parser.add_argument("--activation-dtype", choices=("float16", "bfloat16"))
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--sparsity", choices=("dense", "2:4"), default="dense")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=12943)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        report = run(args)
    except (ValueError, ImportError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
