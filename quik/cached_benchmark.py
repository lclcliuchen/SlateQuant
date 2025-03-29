"""Paired, fixed-continuation latency measurements for CPU decoders."""

from contextlib import closing
from hashlib import sha256
from itertools import islice
from json import dumps
from math import fsum, isfinite
from time import perf_counter_ns

import torch

from .benchmark import _counts, _environment, _summary
from .causal import _registered_payload
from .generation import (
    _DEFAULT_CACHE_BYTES,
    _configuration,
    _token_id,
    iter_cached_scores,
)
from .model_calibration import _positive_integer
from .stock_evaluation import _check_reference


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
        "schema": "quik-cached-continuation/1",
        "environment": _environment(torch.device("cpu")),
        "workload": workload,
        "model_type": model.config.model_type,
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
