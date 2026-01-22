"""Train a small GPT-2 on local bytes and export disjoint SlateQuant input files."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

CONTEXT = 64
MAX_BYTES = 1 << 20
BATCH = 4


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, allow_nan=False, sort_keys=True)
        output.write("\n")


def _train(train_ids, steps, seed):
    from transformers import GPT2Config, GPT2LMHeadModel

    # Token IDs are unsigned bytes. GPT-2's default special token IDs lie
    # outside this vocabulary, so the decoder has no special tokens.
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=256,
            n_positions=CONTEXT,
            n_embd=32,
            n_layer=2,
            n_head=4,
            bos_token_id=None,
            eos_token_id=None,
            attn_pdrop=0.0,
            embd_pdrop=0.0,
            resid_pdrop=0.0,
            use_cache=False,
        )
    ).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    tokens = torch.tensor(list(train_ids), dtype=torch.long)
    position = torch.arange(CONTEXT + 1)
    losses = []
    for _ in range(steps):
        starts = torch.randint(len(tokens) - CONTEXT, (BATCH, 1), generator=generator)
        sample = tokens[starts + position]
        optimizer.zero_grad(set_to_none=True)
        logits = model(sample[:, :-1]).logits
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), sample[:, 1:].reshape(-1)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    return model.eval(), losses


def prepare(
    corpus: Path, output: Path, *, steps: int, seed: int, split_ranking: bool = False
):
    if not isinstance(split_ranking, bool):
        raise TypeError("split_ranking must be a boolean")
    if not 1 <= steps <= 10000 or not 0 <= seed < 2**63:
        raise ValueError("Use 1 to 10,000 steps and a nonnegative 63-bit seed")
    with corpus.open("rb") as stream:
        text = stream.read(MAX_BYTES + 1)
    if not 4 * CONTEXT <= len(text) <= MAX_BYTES:
        raise ValueError(f"Use a corpus of {4 * CONTEXT} to {MAX_BYTES} bytes")
    # The last two regions are disjoint and bounded even on a longer file.
    size = min(len(text) // 4, 8 * CONTEXT)
    train, fit, heldout = text[: -2 * size], text[-2 * size : -size], text[-size:]
    if split_ranking:
        # Keep the training queries, weights and evaluation suffix identical.
        fit, ranking = fit[: size // 2], fit[size // 2 :]
    output.mkdir()
    model, losses = _train(train, steps, seed)
    model.save_pretrained(output / "dense", safe_serialization=True)
    _write_json(output / "fit.jsonl", list(fit))
    if split_ranking:
        _write_json(output / "ranking.jsonl", list(ranking))
    _write_json(output / "heldout.jsonl", list(heldout))
    _write_json(output / "prompt.json", list(train[:16]))
    summary = {
        "corpus_sha256": hashlib.sha256(text).hexdigest(),
        "seed": seed,
        "steps": steps,
        "train_bytes": len(train),
        "fit_bytes": len(fit),
        "heldout_bytes": len(heldout),
        "training_targets": BATCH * CONTEXT * steps,
        "first_batch_loss": losses[0],
        "last_batch_loss": losses[-1],
    }
    if split_ranking:
        summary["ranking_bytes"] = len(ranking)
    _write_json(output / "training.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="Local text, read as raw bytes.")
    parser.add_argument(
        "output", type=Path, help="New directory in an existing parent."
    )
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1294)
    parser.add_argument(
        "--split-ranking",
        action="store_true",
        help="Reserve the second half of the fit region for precision ranking.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        summary = prepare(
            args.corpus,
            args.output,
            steps=args.steps,
            seed=args.seed,
            split_ranking=args.split_ranking,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
