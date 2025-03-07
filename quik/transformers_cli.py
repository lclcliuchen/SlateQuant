"""Offline command-line loading for stock causal model checkpoints."""

import json
import os
from dataclasses import asdict
from itertools import chain
from pathlib import Path

import torch

from .archive import _unique_object
from .checkpoint import (
    _CHECKSUM_SIZE,
    _DEFAULT_TENSOR_LIMIT,
    _read_manifest,
    load_model_checkpoint,
)
from .generation import _DEFAULT_CACHE_BYTES, _configuration, iter_cached_greedy
from .model_calibration import _positive_integer

_CONFIG_LIMIT = 1 << 20
_PROMPT_LIMIT = 16 << 20
_TEMPLATE_LIMIT = 4 << 30


def _bad_constant(value):
    raise ValueError(f"Unexpected JSON constant {value}")


def _json_file(path, limit, label):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{label} exceeds its JSON byte limit")
    try:
        return json.loads(
            data, object_pairs_hook=_unique_object, parse_constant=_bad_constant
        )
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Invalid {label} JSON") from error


def _stock_config(data):
    if not isinstance(data, dict) or data.get("model_type") not in ("gpt2", "llama"):
        raise ValueError("Local config must describe a stock GPT-2 or Llama model")
    try:
        if data["model_type"] == "gpt2":
            from transformers import GPT2Config, GPT2LMHeadModel

            return GPT2LMHeadModel, GPT2Config.from_dict(data)
        from transformers import LlamaConfig, LlamaForCausalLM

        return LlamaForCausalLM, LlamaConfig.from_dict(data)
    except ImportError as error:
        raise ValueError(
            "Install Transformers to decode a stock model checkpoint"
        ) from error


def _build_template(constructor, config, limit):
    geometry = _configuration(config, 4)
    # Reject oversized dimensions before constructing the module hierarchy.
    embedding = 4 * geometry.vocabulary * config.hidden_size
    minimum_attention = 4 * geometry.layers * config.hidden_size * geometry.head_width
    if embedding + minimum_attention > limit:
        raise ValueError("Stock architecture exceeds the template tensor byte limit")
    with torch.device("meta"):
        meta = constructor(config)
    payload = sum(
        value.numel() * value.element_size()
        for value in chain(meta.parameters(), meta.buffers())
    )
    del meta
    if payload > limit:
        raise ValueError("Stock architecture exceeds the template tensor byte limit")
    with torch.device("cpu"):
        return constructor(config).eval()


def _decode(args):
    template_limit = _positive_integer(
        args.max_template_bytes, "Template tensor byte limit"
    )
    archive_limit = _positive_integer(
        args.max_tensor_bytes, "Checkpoint tensor byte limit"
    )
    with args.checkpoint.open("rb") as stream:
        _read_manifest(stream)
        payload = os.fstat(stream.fileno()).st_size - stream.tell() - _CHECKSUM_SIZE
        if not 0 < payload <= archive_limit:
            raise ValueError(
                "Checkpoint payload size exceeds its tensor byte limit or is truncated"
            )
    config_data = _json_file(args.config, _CONFIG_LIMIT, "model configuration")
    prompt = _json_file(args.tokens, _PROMPT_LIMIT, "prompt token")
    if not isinstance(prompt, list):
        raise ValueError("Prompt token JSON must contain an array")
    model_class, config = _stock_config(config_data)
    template = _build_template(model_class, config, template_limit)
    model = load_model_checkpoint(
        args.checkpoint, template, max_tensor_bytes=archive_limit
    )
    del template
    for token in iter_cached_greedy(
        model,
        prompt,
        max_new_tokens=args.max_new_tokens,
        prefill_chunk_size=args.prefill_chunk_size,
        context_size=args.context_size,
        max_cache_bytes=args.max_cache_bytes,
        eos_token_ids=args.eos_token_id,
    ):
        entry = asdict(token)
        del entry["logits"]
        print(json.dumps(entry), flush=True)


def add_decode_command(commands):
    parser = commands.add_parser(
        "decode",
        help="Stream cached greedy tokens from a local GPT-2 or Llama checkpoint.",
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path, help="Local Transformers config JSON.")
    parser.add_argument("tokens", type=Path, help="JSON array of prompt token IDs.")
    parser.add_argument("--max-new-tokens", required=True, type=int)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--max-cache-bytes", type=int, default=_DEFAULT_CACHE_BYTES)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--eos-token-id", type=int, action="append", default=[])
    parser.set_defaults(handler=_decode)
