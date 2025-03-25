"""Bounded generation and continuation scoring with a stock causal KV cache."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice

import torch
from torch import nn

from .causal import _registered_payload, _scalar
from .model_calibration import _positive_integer
from .projection import _integer

_DEFAULT_CACHE_BYTES = 512 << 20
_STOCK_MODELS = ("gpt2", "llama", "opt", "falcon", "mistral")
_STOCK_LABELS = "GPT-2, Llama, OPT, Falcon, or Mistral"


@dataclass(frozen=True)
class GreedyToken:
    """One generated token and the validated cache state that predicted it."""

    token_id: int
    position: int
    cached_tokens: int
    cache_bytes: int
    logits: torch.Tensor | None = None


@dataclass(frozen=True)
class ScoredToken:
    """One observed continuation token, its prediction and the causal cache size."""

    token_id: int
    predicted_id: int
    position: int
    cached_tokens: int
    cache_bytes: int
    negative_log_likelihood: float


@dataclass(frozen=True)
class _DecodeGeometry:
    context: int
    vocabulary: int
    layers: int
    key_heads: int
    head_width: int
    element_size: int
    sliding_window: int | None = None

    @property
    def step_bytes(self):
        return 2 * self.layers * self.key_heads * self.head_width * self.element_size

    def retained_tokens(self, seen):
        if self.sliding_window is None:
            return seen
        return min(seen, self.sliding_window - 1)


def _configuration(config, element_size):
    model_type = getattr(config, "model_type", None)
    if model_type not in _STOCK_MODELS:
        raise ValueError(
            f"Cached decoding requires a stock {_STOCK_LABELS} configuration"
        )
    context = _positive_integer(config.max_position_embeddings, "Model context limit")
    vocabulary = _positive_integer(config.vocab_size, "Model vocabulary size")
    layers = _positive_integer(config.num_hidden_layers, "Model layer count")
    width = _positive_integer(config.hidden_size, "Model hidden width")
    heads = _positive_integer(config.num_attention_heads, "Model attention head count")
    head_width = getattr(config, "head_dim", None)
    if head_width is None:
        if width % heads:
            raise ValueError("Model hidden width must divide into its attention heads")
        head_width = width // heads
    head_width = _positive_integer(head_width, "Model attention head width")
    if model_type == "falcon":
        if config.new_decoder_architecture:
            projection_heads = _positive_integer(
                config.num_kv_heads, "Falcon projection key/value heads"
            )
            if heads % projection_heads:
                raise ValueError(
                    "Falcon query heads must divide into projection key/value groups"
                )
            # The stock new decoder expands grouped keys and values before caching.
            key_heads = heads
        elif config.multi_query:
            key_heads = 1
        else:
            if config.num_kv_heads != heads:
                raise ValueError(
                    "Legacy multi-head Falcon requires one key/value head per query head"
                )
            key_heads = heads
    else:
        key_heads = _positive_integer(
            getattr(config, "num_key_value_heads", heads),
            "Model key/value head count",
        )
    if heads % key_heads:
        raise ValueError("Attention heads must divide into key/value head groups")
    window = (
        getattr(config, "sliding_window", None) if model_type == "mistral" else None
    )
    if window is not None:
        window = _positive_integer(window, "Mistral sliding window")
        if window < 2:
            raise ValueError("Mistral sliding window must be at least two tokens")
    if model_type == "mistral":
        layer_types = getattr(config, "layer_types", None)
        attention = "full_attention" if window is None else "sliding_attention"
        if (
            (
                layer_types is not None
                and (
                    not isinstance(layer_types, (list, tuple))
                    or len(layer_types) != layers
                    or any(layer != attention for layer in layer_types)
                )
            )
            or getattr(config, "attention_chunk_size", None) is not None
            or hasattr(config, "num_kv_shared_layers")
        ):
            raise ValueError(
                "Stock Mistral requires a uniform full or sliding KV cache"
            )
    return _DecodeGeometry(
        context, vocabulary, layers, key_heads, head_width, element_size, window
    )


def _token_id(value, vocabulary, label):
    token = _integer(_scalar(value, label), label)
    if not 0 <= token < vocabulary:
        raise ValueError(f"{label} must be inside the model vocabulary")
    return token


def _validate_rope_cache(config, first_forward, last_forward):
    scaling = getattr(config, "rope_scaling", None)
    if not isinstance(scaling, Mapping):
        return
    if scaling.get("rope_type", scaling.get("type")) != "longrope":
        return
    # Stock LongRoPE switches frequencies only after the original context is exceeded.
    boundary = _positive_integer(
        getattr(
            config, "original_max_position_embeddings", config.max_position_embeddings
        ),
        "LongRoPE original context length",
    )
    if first_forward <= boundary < last_forward:
        raise ValueError(
            f"Cached decoding would cross the LongRoPE scale boundary at {boundary} "
            "input tokens after caching short-scale keys. Keep all model inputs within "
            "the original context, or start with a prompt and prefill chunk larger than "
            f"{boundary} tokens."
        )


def _validate_cache(cache, geometry, seen):
    layers = getattr(cache, "layers", None)
    sliding = geometry.sliding_window is not None
    if sliding and (layers is None or len(layers) != geometry.layers):
        raise ValueError("Mistral requires a native sliding KV cache for every layer")
    if layers is not None:
        pairs = [
            (getattr(layer, "keys", None), getattr(layer, "values", None))
            for layer in layers
        ]
    elif isinstance(cache, (tuple, list)):
        pairs = cache
    else:
        keys = getattr(cache, "key_cache", ())
        values = getattr(cache, "value_cache", ())
        pairs = tuple(zip(keys, values, strict=True))
    if len(pairs) != geometry.layers:
        raise ValueError("Returned KV cache does not match the model layer count")

    retained = geometry.retained_tokens(seen)
    shape = (1, geometry.key_heads, retained, geometry.head_width)
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Returned KV cache layer must contain a key and a value")
        for tensor in pair:
            if (
                not torch.is_tensor(tensor)
                or tensor.device.type != "cpu"
                or tensor.layout != torch.strided
                or not tensor.is_floating_point()
                or tensor.element_size() != geometry.element_size
                or tensor.shape != shape
            ):
                raise ValueError(
                    f"Returned KV cache must contain CPU tensors of shape {shape} and the expected precision"
                )
        if sliding:
            layer = layers[index]
            length = getattr(layer, "get_seq_length", None)
            if (
                not getattr(layer, "is_sliding", False)
                or getattr(layer, "sliding_window", None) != geometry.sliding_window
                or not callable(length)
                or length() != seen
            ):
                raise ValueError(
                    "Mistral KV cache lost its window or absolute position"
                )
    if sliding:
        for layer in layers:
            for name in ("keys", "values"):
                tensor = getattr(layer, name)
                if (
                    tensor.untyped_storage().nbytes()
                    != tensor.numel() * tensor.element_size()
                ):
                    # A sliced cache may still own the complete prefill allocation.
                    setattr(
                        layer, name, tensor.clone(memory_format=torch.contiguous_format)
                    )
    return retained, retained * geometry.step_bytes


@torch.no_grad()
def _forward_chunk(model, tokens, cache, position, geometry):
    inputs = torch.tensor([tokens], dtype=torch.long, device="cpu")
    positions = {}
    attention_mask = None
    if geometry.sliding_window is not None:
        absolute = torch.arange(
            position, position + len(tokens), dtype=torch.long, device="cpu"
        )
        # The unpadded native sliding mask uses absolute positions and cache offsets.
        positions = {"cache_position": absolute, "position_ids": absolute.unsqueeze(0)}
    else:
        attention_mask = torch.ones(
            (1, position + len(tokens)), dtype=torch.long, device="cpu"
        )
    try:
        result = model(
            input_ids=inputs,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
            **positions,
        )
    except Exception as error:
        raise RuntimeError(
            f"Cached model forward failed at input position {position}"
        ) from error
    logits = (
        result.get("logits")
        if isinstance(result, Mapping)
        else getattr(result, "logits", None)
    )
    expected_shape = (1, len(tokens), geometry.vocabulary)
    if (
        not torch.is_tensor(logits)
        or logits.device.type != "cpu"
        or logits.layout != torch.strided
        or not logits.is_floating_point()
        or logits.shape != expected_shape
        or not torch.isfinite(logits[0, -1]).all()
    ):
        raise ValueError(
            f"Cached model must return finite CPU logits of shape {expected_shape}"
        )
    new_cache = (
        result.get("past_key_values")
        if isinstance(result, Mapping)
        else getattr(result, "past_key_values", None)
    )
    retained, used = _validate_cache(new_cache, geometry, position + len(tokens))
    return new_cache, logits[0, -1].detach().clone(), retained, used


def iter_cached_greedy(
    model,
    prompt_tokens,
    *,
    max_new_tokens,
    context_size=None,
    prefill_chunk_size=128,
    max_cache_bytes=_DEFAULT_CACHE_BYTES,
    eos_token_ids=(),
    return_logits=False,
):
    """Generate greedy tokens for one unpadded CPU prompt using an isolated KV cache.

    Validate the prompt, context reservation and worst-case logical KV bytes
    before calling the model. The caller supplies a model in evaluation mode.
    Sliding Mistral reports the retained KV length separately from position.
    LongRoPE requests that would change scale after caching keys are rejected.
    """
    yield from _iter_cached(
        model,
        prompt_tokens,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        prefill_chunk_size=prefill_chunk_size,
        max_cache_bytes=max_cache_bytes,
        eos_token_ids=eos_token_ids,
        return_logits=return_logits,
        continuation=None,
    )


def iter_cached_scores(
    model,
    prompt_tokens,
    continuation_tokens,
    *,
    context_size=None,
    prefill_chunk_size=128,
    max_cache_bytes=_DEFAULT_CACHE_BYTES,
):
    """Score every token of a fixed continuation after a nonempty prompt.

    Each step forwards the observed token so that different models see the
    same prefixes. Targets may include EOS. The final target is scored but
    never forwarded. Log probabilities use float64 arithmetic.
    """
    yield from _iter_cached(
        model,
        prompt_tokens,
        max_new_tokens=None,
        context_size=context_size,
        prefill_chunk_size=prefill_chunk_size,
        max_cache_bytes=max_cache_bytes,
        eos_token_ids=(),
        return_logits=False,
        continuation=iter(continuation_tokens),
    )


def _iter_cached(
    model,
    prompt_tokens,
    *,
    max_new_tokens,
    context_size,
    prefill_chunk_size,
    max_cache_bytes,
    eos_token_ids,
    return_logits,
    continuation,
):
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    if any(module.training for module in model.modules()):
        raise ValueError("Set the model to evaluation mode before cached decoding")
    if not isinstance(return_logits, bool):
        raise TypeError("return_logits must be a Boolean")
    chunk_size = _positive_integer(prefill_chunk_size, "Prefill chunk size")
    cache_limit = _positive_integer(max_cache_bytes, "KV cache byte limit")
    if _registered_payload(model)["uninitialized_tensors"]:
        raise ValueError("Cached decoding requires materialized CPU model tensors")
    config = getattr(model, "config", None)
    geometry = _configuration(config, 4)
    dtype = model.get_input_embeddings().weight.dtype
    if dtype != torch.float32:
        raise ValueError("Cached decoding requires FP32 model embeddings and caches")
    context = (
        geometry.context
        if context_size is None
        else _positive_integer(context_size, "Context size")
    )
    if context > geometry.context:
        raise ValueError("Context size exceeds the model context limit")
    if continuation is not None:
        targets = tuple(
            _token_id(token, geometry.vocabulary, "Continuation token ID")
            for token in islice(continuation, context)
        )
        if not targets or len(targets) >= context:
            raise ValueError(
                "Continuation must be nonempty and leave room for a prompt"
            )
        new_tokens = len(targets)
    else:
        targets = None
        new_tokens = _positive_integer(max_new_tokens, "Maximum new tokens")
    allowed_prompt = context - new_tokens
    if allowed_prompt < 1:
        raise ValueError(
            "Context size must allow a prompt and the requested new tokens"
        )
    prompt = tuple(
        _token_id(token, geometry.vocabulary, "Prompt token ID")
        for token in islice(prompt_tokens, allowed_prompt + 1)
    )
    if not prompt or len(prompt) > allowed_prompt:
        raise ValueError("Prompt must be nonempty and fit the reserved context")
    eos = frozenset(
        _token_id(token, geometry.vocabulary, "EOS token ID") for token in eos_token_ids
    )
    # The final sampled token is returned without forwarding it through the model.
    last_forward = len(prompt) + new_tokens - 1
    _validate_rope_cache(config, min(len(prompt), chunk_size), last_forward)
    peak_retained = geometry.retained_tokens(last_forward)
    if peak_retained * geometry.step_bytes > cache_limit:
        raise ValueError(
            "Requested generation exceeds the configured KV cache byte limit"
        )

    cache = None
    for start in range(0, len(prompt), chunk_size):
        cache, logits, retained, used = _forward_chunk(
            model,
            prompt[start : start + chunk_size],
            cache,
            start,
            geometry,
        )
    for position in range(len(prompt), len(prompt) + new_tokens):
        prediction = logits.argmax().item()
        if targets is None:
            token = prediction
            yield GreedyToken(
                token, position, retained, used, logits if return_logits else None
            )
        else:
            token = targets[position - len(prompt)]
            loss = -logits.double().log_softmax(-1)[token].item()
            yield ScoredToken(token, prediction, position, retained, used, loss)
        if token in eos or position + 1 == len(prompt) + new_tokens:
            return
        cache, logits, retained, used = _forward_chunk(
            model, (token,), cache, position, geometry
        )
