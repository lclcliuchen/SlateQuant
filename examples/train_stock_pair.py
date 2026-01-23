"""Train compatible GPT-2 and Llama byte decoders with local hlb-gpt."""

import argparse
import json
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

import torch

from slatequant import load_verified_stock_model

_MAX_BYTES = 1 << 20
_CONTEXT = 64


def _regions(path):
    """Use whole characters at role boundaries and unsigned bytes for all IDs."""
    with path.open("rb") as source:
        raw = source.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("Input exceeds 1 MiB")
    text = raw.decode("utf-8")
    if len(text) < 2048:
        raise ValueError("Provide at least 2048 characters of UTF-8 text")
    regions = {
        "train": text[:-1280],
        "validation": text[-1280:-1024],
        "fit": text[-1024:-768],
        "ranking": text[-768:-512],
        "heldout": text[-512:],
    }
    return {role: part.encode("utf-8") for role, part in regions.items()}


def _write_json(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, allow_nan=False, sort_keys=True)
        out.write("\n")


def _prepare(parts, destination):
    from hlb_gpt.token_pack import pack_token_shards
    from hlb_gpt.token_shards import TokenCorpus
    from hlb_gpt.tokenizer import LocalTokenizer

    ranks = destination / "bytes.tiktoken"
    ranks.write_bytes(
        b"".join(
            b64encode(bytes([value])) + f" {value}\n".encode("ascii")
            for value in range(256)
        )
    )
    tokenizer = LocalTokenizer.open(ranks)
    corpora = {}
    for role, data in parts.items():
        ids = tokenizer.encode(data.decode("utf-8"))
        if bytes(ids) != data:
            raise RuntimeError("Byte vocabulary changed the input")
        if role in ("train", "validation"):
            path = destination / f"{role}.jsonl"
            _write_json(path, {"text": data.decode("utf-8")})
            manifest = pack_token_shards(
                [path], tokenizer, destination / f"{role}-tokens"
            )
            corpora[role] = TokenCorpus.open(manifest)
        else:
            _write_json(destination / f"{role}.jsonl", list(ids))
    return tokenizer, corpora


def _architecture(family, tokenizer):
    from hlb_gpt.model import ModelConfig

    common = dict(
        vocab_size=tokenizer.vocab_size,
        tokenizer_sha256=tokenizer.sha256,
        context=_CONTEXT,
        width=32,
        layers=2,
        heads=4,
        tie_embeddings=True,
    )
    if family == "gpt2":
        return ModelConfig(**common, projection_bias=True, feed_forward_width=128)
    if family == "llama":
        return ModelConfig(
            **common,
            kv_heads=2,
            position_encoding="rotary",
            rotary_layout="interleaved",
            normalization="rmsnorm",
            norm_bias=False,
            projection_bias=False,
            mlp_activation="swiglu",
            feed_forward_width=96,
        )
    raise ValueError("Choose gpt2 or llama")


@torch.inference_mode()
def _check(source, decoder, probe):
    from transformers import AutoModelForCausalLM

    stock = AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    imported, identity = load_verified_stock_model(source)
    ids = torch.tensor([list(probe[:_CONTEXT])], dtype=torch.long)
    expected = decoder(ids)
    direct = stock(input_ids=ids, use_cache=False).logits
    loaded = imported(input_ids=ids, use_cache=False).logits
    for model in stock, imported:
        if (
            model.get_output_embeddings().weight
            is not model.get_input_embeddings().weight
        ):
            raise RuntimeError("Lost the shared word embedding")
    torch.testing.assert_close(direct, expected, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(loaded, direct, rtol=1e-5, atol=2e-6)
    return {
        "model_sha256": identity,
        "probe_logits": direct.numel(),
        "native_to_transformers_max_abs": (direct - expected).abs().max().item(),
        "transformers_to_slatequant_max_abs": (direct - loaded).abs().max().item(),
    }


def _train(family, destination, tokenizer, corpora, probe, *, steps, seed):
    from hlb_gpt.checkpoint import read_decoder_archive, restore_model
    from hlb_gpt.stock_gpt2_export import export_gpt2
    from hlb_gpt.stock_llama_export import export_llama
    from hlb_gpt.training import TrainConfig, fit_result

    device = torch.device("cpu")
    config = _architecture(family, tokenizer)
    settings = TrainConfig(
        batch_size=4,
        learning_rate=0.003,
        seed=seed,
        validation_tokens=128,
        validation_stride=32,
    )
    checkpoint = destination / f"{family}.pt"
    result = fit_result(
        corpora["train"],
        corpora["validation"],
        checkpoint,
        steps=steps,
        device=device,
        model_config=config,
        train_config=settings,
    )
    if result.step != steps:
        raise RuntimeError(f"Training stopped at update {result.step}")
    model = restore_model(read_decoder_archive(checkpoint), device)
    source = destination / family
    export = export_gpt2 if family == "gpt2" else export_llama
    export(checkpoint, tokenizer, source, max_shard_bytes=32768)
    return {
        "updates": result.step,
        "validation_targets": result.metrics.tokens,
        "validation_nll": result.metrics.loss,
        "parameters": sum(p.numel() for p in model.parameters()),
        "shards": len(list(source.glob("*.safetensors"))),
        **_check(source, model, probe),
    }


def run(corpus, destination, *, steps, seed, families):
    if (
        type(steps) is not int
        or type(seed) is not int
        or not 1 <= steps <= 10000
        or not 0 <= seed < 2**31
    ):
        raise ValueError("Use 1 to 10000 updates and a nonnegative 31-bit seed")
    families = tuple(families)
    if (
        not families
        or any(f not in ("gpt2", "llama") for f in families)
        or len(set(families)) != len(families)
    ):
        raise ValueError("Select gpt2 or llama at most once each")
    parts = _regions(corpus)
    destination.mkdir()
    tokenizer, corpora = _prepare(parts, destination)
    models = {
        name: _train(
            name,
            destination,
            tokenizer,
            corpora,
            parts["validation"],
            steps=steps,
            seed=seed,
        )
        for name in families
    }
    report = {
        "schema": "slatequant-byte-decoders/1",
        "seed": seed,
        "context": _CONTEXT,
        "tokenizer_sha256": tokenizer.sha256,
        "corpus_sha256": sha256(b"".join(parts.values())).hexdigest(),
        "regions": {
            role: {"tokens": len(data), "sha256": sha256(data).hexdigest()}
            for role, data in parts.items()
        },
        "decoders": models,
    }
    _write_json(destination / "training.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("destination", type=Path, help="New output folder")
    parser.add_argument("--family", choices=["gpt2", "llama", "both"], default="both")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    families = ("gpt2", "llama") if args.family == "both" else (args.family,)
    try:
        result = run(
            args.corpus,
            args.destination,
            steps=args.steps,
            seed=args.seed,
            families=families,
        )
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
