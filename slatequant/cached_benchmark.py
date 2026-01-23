"""Paired, fixed-continuation latency measurements for CPU decoders."""

from contextlib import closing
from hashlib import sha256
from itertools import islice
from json import dumps
from math import fsum, isfinite
from pathlib import Path
from time import perf_counter_ns

import torch

from .benchmark import _counts, _environment, _summary
from .causal import _registered_payload
from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .generation import (
    _DEFAULT_CACHE_BYTES,
    _configuration,
    _token_id,
    iter_cached_scores,
)
from .model_calibration import _positive_integer
from .stock_evaluation import _check_reference, _comparison_arguments, _load_score_pair
from .transformers_cli import _PROMPT_LIMIT, _TEMPLATE_LIMIT, _json_file


def _measure_scores(model, prompt, continuation, settings):
    # Stop the first interval as soon as the first score is available.
    # Stopping the second interval before generator cleanup excludes disposal.
    start = perf_counter_ns()
    with closing(iter_cached_scores(model, prompt, continuation, **settings)) as scores:
        first = next(scores)
        prefill = perf_counter_ns()
        measured = [first]
        for _ in range(1, len(continuation)):
            measured.append(next(scores))
        stop = perf_counter_ns() if len(continuation) > 1 else prefill
    if prefill <= start or (len(continuation) > 1 and stop <= prefill):
        raise RuntimeError("Timing resolution was insufficient for cached scoring")
    return measured, (prefill - start, stop - prefill, stop - start)


def _record(model, scores, elapsed):
    names = ("first_score", "following_scores", "complete")
    timings = {}
    for index, name in enumerate(names):
        if index == 1 and len(scores) == 1:
            timings[name] = None
            continue
        tokens = (1, len(scores) - 1, len(scores))[index]
        summary = _summary(
            elapsed[0][index], [row[index] for row in elapsed[1:]], tokens
        )
        summary["scores_per_second"] = summary.pop("rows_per_second")
        timings[name] = summary
    return {
        "timings": timings,
        "peak_cache_bytes": max(item.cache_bytes for item in scores),
        "peak_cached_tokens": max(item.cached_tokens for item in scores),
        "model_tensor_bytes": _registered_payload(model)["logical_tensor_bytes"],
        "mean_negative_log_likelihood": fsum(
            item.negative_log_likelihood for item in scores
        )
        / len(scores),
        "top1_correct": sum(item.token_id == item.predicted_id for item in scores),
    }


def _bounded_tokens(tokens, limit, vocabulary, name):
    ids = tuple(
        _token_id(token, vocabulary, name) for token in islice(tokens, limit + 1)
    )
    if not ids or len(ids) > limit:
        raise ValueError(f"{name} sequence must be nonempty and fit the context")
    return ids


@torch.no_grad()
def benchmark_cached_continuation(
    model,
    prompt_tokens,
    continuation_tokens,
    *,
    workload,
    reference=None,
    context_size=None,
    prefill_chunk_size=128,
    max_cache_bytes=_DEFAULT_CACHE_BYTES,
    warmup=1,
    repeats=5,
):
    """Measure startup, subsequent scores and total time on identical prefixes.

    The optional reference sees the same prompt and all observed targets. Model
    loading is excluded. Each invocation builds a fresh KV cache and includes
    request validation, prompt prefill and the first target's log probability
    in its first-score interval. Alternating rounds balance execution order.
    """
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    warmup, repeats = _counts(warmup, repeats)
    geometry = _configuration(getattr(model, "config", None), 4)
    context = (
        geometry.context
        if context_size is None
        else _positive_integer(context_size, "Context size")
    )
    if context < 2 or context > geometry.context:
        raise ValueError(
            "Context size must fit both prompt and continuation within the model limit"
        )
    prompt = _bounded_tokens(
        prompt_tokens, context - 1, geometry.vocabulary, "Prompt token ID"
    )
    targets = _bounded_tokens(
        continuation_tokens,
        context - len(prompt),
        geometry.vocabulary,
        "Continuation token ID",
    )
    settings = {
        "context_size": context,
        "prefill_chunk_size": _positive_integer(
            prefill_chunk_size, "Prefill chunk size"
        ),
        "max_cache_bytes": _positive_integer(max_cache_bytes, "KV cache byte limit"),
    }
    models = {"candidate": model}
    if reference is not None:
        _check_reference(reference, model, context)
        models["reference"] = reference
    observed = {}
    samples = {key: [] for key in models}
    with torch.autocast(device_type="cpu", enabled=False):
        for step in range(1 + warmup + repeats):
            order = list(models)
            if step > warmup and (step - warmup) % 2 == 0:
                order.reverse()
            for name in order:
                scores, durations = _measure_scores(
                    models[name], prompt, targets, settings
                )
                if step == 0:
                    if not all(isfinite(s.negative_log_likelihood) for s in scores):
                        raise ValueError(f"Non-finite scores for {name}")
                    observed[name] = scores
                elif scores != observed[name]:
                    raise ValueError(
                        f"{name} predictions or cache usage changed between trials"
                    )
                if not step or step > warmup:
                    samples[name].append(durations)
    identity = dumps([prompt, targets], separators=(",", ":")).encode("ascii")
    report = {
        "schema": "slatequant-cached-continuation/1",
        "environment": _environment(torch.device("cpu")),
        "workload": workload,
        "model_type": model.config.model_type,
        "attention_implementation": getattr(model.config, "_attn_implementation", None),
        "token_sha256": sha256(identity).hexdigest(),
        "prompt_tokens": len(prompt),
        "scored_tokens": len(targets),
        **settings,
        "warmup": warmup,
        "repeats": repeats,
        **{
            key: _record(value, observed[key], samples[key])
            for key, value in models.items()
        },
    }
    if reference is not None:
        pairs = list(zip(observed["candidate"], observed["reference"], strict=True))
        report["comparison"] = {
            "top1_agreement_count": sum(
                left.predicted_id == right.predicted_id for left, right in pairs
            ),
            "mean_nll_delta": fsum(
                left.negative_log_likelihood - right.negative_log_likelihood
                for left, right in pairs
            )
            / len(targets),
            "max_abs_target_nll_delta": max(
                abs(left.negative_log_likelihood - right.negative_log_likelihood)
                for left, right in pairs
            ),
        }
    return report


def _run_cached_benchmark(args):
    _counts(args.warmup, args.repeats)
    if not args.workload.strip():
        raise ValueError("Workload must be a nonempty name")
    width = _positive_integer(args.prompt_length, "Prompt length")
    limit = _positive_integer(args.max_token_bytes, "Token JSON byte limit")
    tokens = _json_file(args.tokens, limit, "benchmark token")
    if not isinstance(tokens, list) or len(tokens) <= width:
        raise ValueError("Expected one token array including a prompt and continuation")
    count = len(tokens) - width
    if args.max_targets is not None:
        count = min(count, _positive_integer(args.max_targets, "Target limit"))
    context = width + count
    packed, reference, geometry, identities = _load_score_pair(
        args.checkpoint,
        args.config,
        args.reference,
        context,
        expected_checkpoint_sha256=args.expect_checkpoint_sha256,
        expected_reference_sha256=args.expect_reference_sha256,
        max_template_bytes=args.max_template_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
        max_shard_bytes=args.max_shard_bytes,
    )
    for token in tokens:
        _token_id(token, geometry.vocabulary, "Benchmark token ID")
    report = benchmark_cached_continuation(
        packed,
        tokens[:width],
        tokens[width:context],
        workload=args.workload,
        reference=reference,
        context_size=context,
        prefill_chunk_size=args.prefill_chunk_size,
        max_cache_bytes=args.max_cache_bytes,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    report.update(identities)
    print(dumps(report, indent=2, allow_nan=False))


def add_cached_benchmark_command(commands):
    parser = commands.add_parser(
        "benchmark-stock", help="Time fixed-token scoring with fresh CPU KV caches."
    )
    parser.add_argument("checkpoint", type=Path, help="Packed file or shard directory.")
    parser.add_argument("config", type=Path, help="Matching local config.json.")
    parser.add_argument("tokens", type=Path, help="One JSON array of token IDs.")
    parser.add_argument(
        "--workload", required=True, help="Name of the request profile."
    )
    _comparison_arguments(parser)
    parser.add_argument(
        "--prompt-length",
        required=True,
        type=int,
        help="Number of initial input tokens.",
    )
    parser.add_argument(
        "--max-targets", type=int, help="Score at most this many IDs after the prompt."
    )
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--max-cache-bytes", type=int, default=_DEFAULT_CACHE_BYTES)
    parser.add_argument("--max-token-bytes", type=int, default=_PROMPT_LIMIT)
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    parser.add_argument("--max-shard-bytes", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.set_defaults(handler=_run_cached_benchmark)
