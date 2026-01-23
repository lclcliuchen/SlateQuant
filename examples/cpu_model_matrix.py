"""Compare packed CPU continuations across supported stock decoder families."""

import argparse
import json
from types import SimpleNamespace

import torch
from cpu_decoder import _compare_paths, _pack_decoder
from cpu_experiment import environment, tensor_fingerprint

from slatequant.benchmark import _counts

FAMILIES = ("gpt2", "llama", "opt", "falcon", "mistral")
CONTEXT = 128
VOCABULARY = 257


def _fixture(transformers, family, seed):
    common = {
        "vocab_size": VOCABULARY,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "tie_word_embeddings": True,
    }
    decoder = {
        **common,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "max_position_embeddings": CONTEXT,
    }
    gated = {**decoder, "intermediate_size": 128, "num_key_value_heads": 2}
    if family == "gpt2":
        model = transformers.GPT2LMHeadModel
        config = transformers.GPT2Config(
            n_embd=64, n_layer=1, n_head=4, n_inner=128, n_positions=CONTEXT, **common
        )
    elif family == "llama":
        model = transformers.LlamaForCausalLM
        config = transformers.LlamaConfig(**gated)
    elif family == "opt":
        model = transformers.OPTForCausalLM
        config = transformers.OPTConfig(ffn_dim=128, word_embed_proj_dim=48, **decoder)
    elif family == "falcon":
        model = transformers.FalconForCausalLM
        config = transformers.FalconConfig(multi_query=True, num_kv_heads=1, **decoder)
    else:
        model = transformers.MistralForCausalLM
        config = transformers.MistralConfig(sliding_window=16, **gated)

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return model(config).eval()


@torch.no_grad()
def run(args):
    warmup, repeats = _counts(args.warmup, args.repeats)
    context = args.prompt_length + args.continuation_length
    if min(args.prompt_length, args.continuation_length, args.prefill_chunk_size) < 1:
        raise ValueError(
            "Prompt, continuation and prefill chunk sizes must be positive"
        )
    if context > CONTEXT:
        raise ValueError(f"The stock fixtures fit at most {CONTEXT} tokens")
    if not 0 <= args.seed < 2**63:
        raise ValueError("Use a nonnegative 63-bit seed")

    import transformers

    generator = torch.Generator(device="cpu").manual_seed(args.seed ^ 1245)
    ids = torch.randint(
        3, VOCABULARY, (context,), generator=generator, device="cpu"
    ).tolist()
    prompt, continuation = ids[: args.prompt_length], ids[args.prompt_length :]
    selected = args.family or FAMILIES
    precision = SimpleNamespace(
        bits=args.bits,
        mode="min-offset",
        activation_dtype="float16",
        group_size=32,
        sparsity=args.sparsity,
    )
    results = {}
    for index, family in enumerate(FAMILIES):
        if family not in selected:
            continue
        seed = args.seed ^ index
        dense = _fixture(transformers, family, seed)
        packed, names = _pack_decoder(dense, precision)
        comparison = _compare_paths(
            packed,
            dense,
            prompt,
            continuation,
            workload=f"Fixed seeded {family} continuation",
            prefill_chunk_size=args.prefill_chunk_size,
            warmup=warmup,
            repeats=repeats,
        )
        results[family] = {
            "fixture_seed": seed,
            "hidden_width": dense.config.hidden_size,
            "sliding_window": getattr(dense.config, "sliding_window", None),
            "attention_implementation": dense.config._attn_implementation,
            "dense_tensors_sha256": tensor_fingerprint(*dense.state_dict().values()),
            "packed_tensors_sha256": tensor_fingerprint(*packed.state_dict().values()),
            "packed_projections": names,
            **comparison,
        }
        del dense, packed
    return {
        "schema": "slatequant-cpu-stock-matrix/1",
        "environment": {**environment(), "transformers": transformers.__version__},
        "precision": vars(precision),
        "seed": args.seed,
        "prompt_length": len(prompt),
        "continuation_length": len(continuation),
        "prefill_chunk_size": args.prefill_chunk_size,
        "warmup": warmup,
        "repeats": repeats,
        "families": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=FAMILIES, action="append", help="Repeat to select families."
    )
    parser.add_argument("--prompt-length", type=int, default=32)
    parser.add_argument("--continuation-length", type=int, default=8)
    parser.add_argument("--prefill-chunk-size", type=int, default=32)
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--sparsity", choices=("dense", "2:4"), default="dense")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=391)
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
