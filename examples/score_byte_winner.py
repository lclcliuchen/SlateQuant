"""Replay a pinned byte ranking and evaluate just the chosen model on held-out text."""

import argparse
import json
from pathlib import Path

import torch
from fit_byte_candidates import write_report
from rank_byte_candidates import rank, score
from verify_byte_corpus import load_receipt, read_json, region_bytes


def replay(training, source, candidates, selection, *, expected_sha256):
    if not expected_sha256:
        raise ValueError("Provide the selection SHA-256 from the ranking run")
    chosen, digest = read_json(selection, 1 << 20, expected_sha256=expected_sha256)
    if (
        not isinstance(chosen, dict)
        or chosen.get("schema") != "slatequant-byte-selection/1"
    ):
        raise ValueError("Unsupported byte selection")
    limits = chosen.get("limits")
    if not isinstance(limits, dict) or set(limits) != {
        "registered_bytes",
        "directory_bytes",
    }:
        raise ValueError("Missing ranking limits")
    reference = rank(
        training,
        source,
        candidates,
        training_sha256=chosen.get("training_sha256"),
        candidates_sha256=chosen.get("candidates_sha256"),
        max_registered_bytes=limits["registered_bytes"],
        max_directory_bytes=limits["directory_bytes"],
    )
    if json.dumps(chosen, sort_keys=True) != json.dumps(reference, sort_keys=True):
        raise ValueError("Selection does not match an exact ranking replay")
    return reference, digest


def evaluate(training, source, candidates, selection, *, expected_sha256):
    chosen, digest = replay(
        training, source, candidates, selection, expected_sha256=expected_sha256
    )
    receipt, _ = load_receipt(training, expected_sha256=chosen["training_sha256"])
    name = chosen["winner"]
    tokens = region_bytes(training, receipt, "heldout")
    outcome = score(
        source,
        candidates / name,
        tokens,
        role="heldout",
        reference=chosen["reference_sha256"],
        checkpoint=chosen["checkpoint_sha256"],
    )
    return {
        "schema": "slatequant-byte-evaluation/1",
        "family": chosen["family"],
        "selection_sha256": digest,
        "training_sha256": chosen["training_sha256"],
        "candidates_sha256": chosen["candidates_sha256"],
        "winner": name,
        "limits": chosen["limits"],
        "ranking_mean_nll": chosen["scores"][name]["packed"][
            "mean_negative_log_likelihood"
        ],
        "heldout": receipt["regions"]["heldout"],
        "evaluation": outcome,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path, help="New JSON evaluation report")
    parser.add_argument("--expected-selection-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        report = evaluate(
            args.training,
            args.source,
            args.candidates,
            args.selection,
            expected_sha256=args.expected_selection_sha256,
        )
        digest = write_report(args.output, report)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    result = report["evaluation"]
    print(
        json.dumps(
            {
                "evaluation_sha256": digest,
                "winner": report["winner"],
                "scored_tokens": result["scored_tokens"],
                "dense_perplexity": result["dense"]["perplexity"],
                "packed_perplexity": result["packed"]["perplexity"],
                "comparison": result["comparison"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
