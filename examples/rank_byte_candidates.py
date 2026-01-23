"""Select a packed byte decoder under memory and directory budgets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from check_byte_candidates import check
from fit_byte_candidates import MODEL_LIMIT, SHARD_BYTES, write_report
from verify_byte_corpus import load_receipt, region_bytes

from slatequant import score_stock_checkpoint


def prepare(training, candidates, *, training_sha256=None, candidates_sha256=None):
    report, digest = check(candidates, expected_sha256=candidates_sha256)
    receipt, pin = load_receipt(training, expected_sha256=training_sha256)
    if pin != report["training_sha256"] or receipt["regions"]["fit"] != report["fit"]:
        raise ValueError("Candidate set uses a different training receipt")
    decoder = receipt["decoders"].get(report["family"])
    if decoder is None or decoder["model_sha256"] != report["reference_sha256"]:
        raise ValueError("Candidate model disagrees with the training receipt")
    return receipt, report, digest


def score(source, folder, tokens, *, role, reference, checkpoint):
    # Use an immutable copy of the exact verified document for each invocation.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "tokens.jsonl"
        write_report(path, list(tokens))
        report = score_stock_checkpoint(
            folder / "weights",
            source / "config.json",
            path,
            workload=f"byte-{role}",
            context_size=64,
            stride=32,
            reference=source,
            expected_reference_sha256=reference,
            expected_checkpoint_sha256=checkpoint,
            max_logit_bytes=24576,
            max_tensor_bytes=MODEL_LIMIT,
            max_template_bytes=MODEL_LIMIT,
            max_shard_bytes=SHARD_BYTES,
        )
    if report["scored_tokens"] != len(tokens) - 1 or report["input_tokens"] != len(
        tokens
    ):
        raise ValueError("The score did not cover every next-byte target exactly once")
    return report


def eligible(entries, limits):
    if any(
        type(value) is not int or value <= 0
        for value in limits.values()
        if value is not None
    ):
        raise ValueError("Storage limits must be positive integers")
    selected = [
        name
        for name, item in sorted(entries.items())
        if all(cap is None or item[key] <= cap for key, cap in limits.items())
    ]
    if not selected:
        raise ValueError("No candidate fits both storage limits")
    return selected


def choose(scores, entries):
    return min(
        scores,
        key=lambda name: (
            scores[name]["packed"]["mean_negative_log_likelihood"],
            entries[name]["directory_bytes"],
            entries[name]["registered_bytes"],
            name,
        ),
    )


def rank(
    training,
    source,
    candidates,
    *,
    max_registered_bytes=None,
    max_directory_bytes=None,
    training_sha256=None,
    candidates_sha256=None,
):
    receipt, report, digest = prepare(
        training,
        candidates,
        training_sha256=training_sha256,
        candidates_sha256=candidates_sha256,
    )
    limits = {
        "registered_bytes": max_registered_bytes,
        "directory_bytes": max_directory_bytes,
    }
    entries = report["candidates"]
    names = eligible(entries, limits)
    tokens = region_bytes(training, receipt, "ranking")
    scores = {}
    baseline = None
    for name in names:
        row = score(
            source,
            candidates / name,
            tokens,
            role="ranking",
            reference=report["reference_sha256"],
            checkpoint=entries[name]["checkpoint_sha256"],
        )
        if baseline is not None and row["dense"] != baseline:
            raise ValueError("Candidates did not use an identical dense reference")
        baseline = row["dense"]
        scores[name] = row
    winner = choose(scores, entries)
    return {
        "schema": "slatequant-byte-selection/1",
        "training_sha256": report["training_sha256"],
        "candidates_sha256": digest,
        "family": report["family"],
        "reference_sha256": report["reference_sha256"],
        "ranking": receipt["regions"]["ranking"],
        "limits": limits,
        "scores": scores,
        "excluded": sorted(set(entries) - scores.keys()),
        "winner": winner,
        "checkpoint_sha256": entries[winner]["checkpoint_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("selection", type=Path, help="New JSON report file")
    parser.add_argument("--expected-candidates-sha256")
    parser.add_argument("--expected-training-sha256")
    parser.add_argument("--max-registered-bytes", type=int)
    parser.add_argument("--max-directory-bytes", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        if args.selection.exists() or args.selection.is_symlink():
            raise FileExistsError(args.selection)
        result = rank(
            args.training,
            args.source,
            args.candidates,
            max_registered_bytes=args.max_registered_bytes,
            max_directory_bytes=args.max_directory_bytes,
            candidates_sha256=args.expected_candidates_sha256,
            training_sha256=args.expected_training_sha256,
        )
        digest = write_report(args.selection, result)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "selection_sha256": digest,
                "winner": result["winner"],
                "ranking_mean_nll": {
                    name: row["packed"]["mean_negative_log_likelihood"]
                    for name, row in result["scores"].items()
                },
                "excluded": result["excluded"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
