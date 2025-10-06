"""Offline command-line loading for stock causal model checkpoints."""

import json
from dataclasses import asdict
from itertools import chain
from pathlib import Path

import torch

from .archive import _unique_object
from .checkpoint import (
    _DEFAULT_TENSOR_LIMIT,
    _check_checkpoint_pin,
    _load_owned_model_checkpoint,
)
from .generation import (
    _DEFAULT_CACHE_BYTES,
    _STOCK_LABELS,
    _configuration,
    iter_cached_greedy,
)
from .model_calibration import _positive_integer

_CONFIG_LIMIT = 1 << 20
_PROMPT_LIMIT = 16 << 20
_TEMPLATE_LIMIT = 4 << 30
_STOCK_TYPES = {
    "gpt2": ("GPT2Config", "GPT2LMHeadModel"),
    "llama": ("LlamaConfig", "LlamaForCausalLM"),
    "opt": ("OPTConfig", "OPTForCausalLM"),
    "falcon": ("FalconConfig", "FalconForCausalLM"),
    "mistral": ("MistralConfig", "MistralForCausalLM"),
}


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
    model_type = data.get("model_type") if isinstance(data, dict) else None
    if not isinstance(model_type, str) or model_type not in _STOCK_TYPES:
        raise ValueError(f"Local config must describe a stock {_STOCK_LABELS} model")
    attention = data.get("attn_implementation")
    if attention not in (None, "eager", "sdpa"):
        raise ValueError("Local decode supports only eager or SDPA attention")
    try:
        import transformers

        config_name, model_name = _STOCK_TYPES[model_type]
        config_type = getattr(transformers, config_name)
        constructor = getattr(transformers, model_name)
    except ImportError as error:
        raise ValueError(
            "Install Transformers to decode a stock model checkpoint"
        ) from error
    local = {
        key: value
        for key, value in data.items()
        if key
        not in {
            "auto_map",
            "trust_remote_code",
            "_attn_implementation",
            "_attn_implementation_internal",
        }
    }
    try:
        config = config_type.from_dict(local, attn_implementation=attention)
    except (AttributeError, IndexError, KeyError) as error:
        raise ValueError(f"Invalid stock model configuration ({error})") from error
    return constructor, config


def _template_bytes(model):
    """Charge each registered parameter and buffer once, including transient buffers."""
    return sum(
        value.numel() * value.element_size()
        for value in chain(model.parameters(), model.buffers())
    )


def _meta_template(constructor, config, limit):
    geometry = _configuration(config, 4)
    # Reject oversized dimensions before constructing the module hierarchy.
    embedding_width = _positive_integer(
        getattr(config, "word_embed_proj_dim", config.hidden_size),
        "Model embedding width",
    )
    embedding = 4 * geometry.vocabulary * embedding_width
    minimum_attention = 4 * geometry.layers * config.hidden_size * geometry.head_width
    if embedding + minimum_attention > limit:
        raise ValueError("Stock architecture exceeds the template tensor byte limit")
    try:
        with torch.device("meta"):
            meta = constructor(config)
        if _template_bytes(meta) > limit:
            raise ValueError(
                "Stock architecture exceeds the template tensor byte limit"
            )
        return meta.eval()
    except (AttributeError, IndexError, KeyError) as error:
        raise ValueError(f"Invalid stock model configuration ({error})") from error


def _build_template(constructor, config, limit):
    _meta_template(constructor, config, limit)
    try:
        with torch.device("cpu"):
            return constructor(config).eval()
    except (AttributeError, IndexError, KeyError) as error:
        raise ValueError(f"Invalid stock model configuration ({error})") from error


def _decode(args):
    _check_checkpoint_pin(args.expect_checkpoint_sha256)
    template_limit = _positive_integer(
        args.max_template_bytes, "Template tensor byte limit"
    )
    archive_limit = _positive_integer(
        args.max_tensor_bytes, "Checkpoint tensor byte limit"
    )
    config_data = _json_file(args.config, _CONFIG_LIMIT, "model configuration")
    prompt = _json_file(args.tokens, _PROMPT_LIMIT, "prompt token")
    if not isinstance(prompt, list):
        raise ValueError("Prompt token JSON must contain an array")
    model_class, config = _stock_config(config_data)
    model, _ = _load_owned_model_checkpoint(
        args.checkpoint,
        lambda: _build_template(model_class, config, template_limit),
        expected_checkpoint_sha256=args.expect_checkpoint_sha256,
        max_tensor_bytes=archive_limit,
        max_shard_bytes=args.max_shard_bytes,
    )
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


def _checkpoint_digest_argument(parser):
    parser.add_argument(
        "--expect-checkpoint-sha256",
        help="Require the SHA-256 of the complete checkpoint, including its checksum.",
    )


def add_decode_command(commands):
    parser = commands.add_parser(
        "decode",
        help=f"Stream cached greedy tokens from a local {_STOCK_LABELS} checkpoint.",
    )
    parser.add_argument("checkpoint", type=Path)
    _checkpoint_digest_argument(parser)
    parser.add_argument("config", type=Path, help="Local Transformers config JSON.")
    parser.add_argument("tokens", type=Path, help="JSON array of prompt token IDs.")
    parser.add_argument("--max-new-tokens", required=True, type=int)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--max-cache-bytes", type=int, default=_DEFAULT_CACHE_BYTES)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    parser.add_argument("--max-shard-bytes", type=int)
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--eos-token-id", type=int, action="append", default=[])
    parser.set_defaults(handler=_decode)
