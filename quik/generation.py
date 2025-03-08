"""Bounded greedy decoding with the stock Transformers causal KV cache."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice

import torch
from torch import nn

from .causal import _registered_payload, _scalar
from .model_calibration import _positive_integer
from .projection import _integer

_DEFAULT_CACHE_BYTES = 512 << 20
_STOCK_MODELS = ("gpt2", "llama", "opt", "falcon")
_STOCK_LABELS = "GPT-2, Llama, OPT, or Falcon"


@dataclass(frozen=True)
class GreedyToken:
    """One generated token and the validated cache state that predicted it."""

    token_id: int
    position: int
    cached_tokens: int
    cache_bytes: int
    logits: torch.Tensor | None = None


@dataclass(frozen=True)
class _DecodeGeometry:
    context: int
    vocabulary: int
    layers: int
    key_heads: int
    head_width: int
    element_size: int

    @property
    def step_bytes(self):
        return 2 * self.layers * self.key_heads * self.head_width * self.element_size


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
    return _DecodeGeometry(
        context, vocabulary, layers, key_heads, head_width, element_size
    )


def _token_id(value, vocabulary, label):
    token = _integer(_scalar(value, label), label)
    if not 0 <= token < vocabulary:
        raise ValueError(f"{label} must be inside the model vocabulary")
    return token


def _cache_bytes(cache, geometry, expected_tokens):
    if isinstance(cache, (tuple, list)):
        pairs = cache
    else:
        layers = getattr(cache, "layers", None)
        if layers is not None:
            pairs = [
                (getattr(layer, "keys", None), getattr(layer, "values", None))
                for layer in layers
            ]
        else:
            keys = getattr(cache, "key_cache", ())
            values = getattr(cache, "value_cache", ())
            pairs = tuple(zip(keys, values, strict=True))
    if len(pairs) != geometry.layers:
        raise ValueError("Returned KV cache does not match the model layer count")

    shape = (1, geometry.key_heads, expected_tokens, geometry.head_width)
    for pair in pairs:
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
    return expected_tokens * geometry.step_bytes


@torch.no_grad()
def _forward_chunk(model, tokens, cache, position, geometry):
    inputs = torch.tensor([tokens], dtype=torch.long, device="cpu")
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
    used = _cache_bytes(new_cache, geometry, position + len(tokens))
    return new_cache, logits[0, -1].detach().clone(), used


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
    The model and cache must use stock GPT-2, Llama, OPT, or Falcon geometry.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    if any(module.training for module in model.modules()):
        raise ValueError("Set the model to evaluation mode before cached decoding")
    if not isinstance(return_logits, bool):
        raise TypeError("return_logits must be a Boolean")
    new_tokens = _positive_integer(max_new_tokens, "Maximum new tokens")
    chunk_size = _positive_integer(prefill_chunk_size, "Prefill chunk size")
    cache_limit = _positive_integer(max_cache_bytes, "KV cache byte limit")
    if _registered_payload(model)["uninitialized_tensors"]:
        raise ValueError("Cached decoding requires materialized CPU model tensors")
    geometry = _configuration(getattr(model, "config", None), 4)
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
    if (len(prompt) + new_tokens - 1) * geometry.step_bytes > cache_limit:
        raise ValueError(
            "Requested generation exceeds the configured KV cache byte limit"
        )

    cache = None
    for start in range(0, len(prompt), chunk_size):
        cache, logits, used = _forward_chunk(
            model,
            prompt[start : start + chunk_size],
            cache,
            start,
            geometry,
        )
    for position in range(len(prompt), len(prompt) + new_tokens):
        token = logits.argmax().item()
        yield GreedyToken(
            token, position, position, used, logits if return_logits else None
        )
        if token in eos or position + 1 == len(prompt) + new_tokens:
            return
        cache, logits, used = _forward_chunk(model, (token,), cache, position, geometry)
