"""Reopen a local decoder exchange and verify its artifacts without training."""

import argparse
import json
from pathlib import Path

from check_byte_candidates import _same, check
from fit_byte_candidates import MODEL_LIMIT
from summarize_byte_loss import summarize
from trace_byte_loss import verify
from transfer_stock_weights import _digest
from verify_byte_corpus import audit, load_receipt, read_json

from slatequant import inspect_stock_model


def _pinned(path, pin):
    if not pin:
        raise ValueError(f"Missing SHA-256 for {path.name}")
    report, _ = read_json(path, 2 << 20, expected_sha256=pin)
    if not isinstance(report, dict):
        raise ValueError(f"Invalid report in {path.name}")
    return report


def _models(root, family, entry):
    transfer = root / family / "transfer"
    provenance = _pinned(transfer / "transfer.json", entry["transfer_sha256"])
    _same(provenance["model_sha256"], entry["model_sha256"], "model identity")
    _same(provenance["model_type"], family, "family")
    archive = transfer / "weights.tensors"
    _same(archive.stat().st_size, entry["archive_bytes"], "archive size")
    _same(_digest(archive), provenance["archive_sha256"], "archive digest")
    for role, folder in (
        ("source", root / "training" / family),
        ("restored", transfer / "restored"),
    ):
        _same(
            _digest(folder / "config.json"),
            provenance["config_file_sha256"],
            "decoder configuration",
        )
        index = folder / "model.safetensors.index.json"
        _same(_digest(index), provenance[f"{role}_index_sha256"], "weight index")
        inventory = inspect_stock_model(
            folder,
            expected_model_sha256=entry["model_sha256"],
            max_tensor_bytes=MODEL_LIMIT,
            max_template_bytes=MODEL_LIMIT,
        )
        _same(
            inventory["safetensors"]["tensor_count"], entry["tensors"], "weight count"
        )
        _same(
            inventory["safetensors"]["shards"], entry[f"{role}_shards"], "shard count"
        )
        _same(inventory["template"]["aliases"], provenance["aliases"], "shared weights")


def _scores(folder, entry, settings):
    selection = _pinned(folder / "selection.json", entry["selection_sha256"])
    outcome = _pinned(folder / "evaluation.json", entry["evaluation_sha256"])
    direct = _pinned(folder / "trace.json", entry["trace_sha256"])
    for record in (selection, outcome, direct):
        _same(record["winner"], entry["winner"], "winner")
    _same(selection["excluded"], entry["excluded"], "excluded policies")
    _same(
        len(selection["scores"]), entry["scored_policies"], "number of ranked policies"
    )
    _same(outcome["limits"], selection["limits"], "evaluation budgets")
    _same(outcome["candidates_sha256"], entry["candidates_sha256"], "scored candidates")
    _same(
        selection["candidates_sha256"],
        entry["candidates_sha256"],
        "candidate reference",
    )
    _same(outcome["selection_sha256"], entry["selection_sha256"], "ranking reference")
    _same(
        direct["evaluation_sha256"], entry["evaluation_sha256"], "evaluation reference"
    )
    evaluation = outcome["evaluation"]
    for record in (selection, evaluation, direct):
        _same(
            record["checkpoint_sha256"],
            entry["checkpoint_sha256"],
            "winning checkpoint",
        )
    _same(evaluation["reference_sha256"], entry["model_sha256"], "dense reference")
    _same(
        verify(direct["targets"], evaluation), direct["summary"], "direct score summary"
    )
    changed = summarize(
        folder / "trace.json",
        expected_sha256=entry["trace_sha256"],
        block=settings["block"],
        draws=settings["draws"],
        seed=settings["bootstrap_seed"],
    )
    _same(
        _pinned(folder / "drift.json", entry["drift_sha256"]), changed, "loss changes"
    )
    _same(changed["targets"], entry["scored_targets"], "target count")
    _same(changed["agreement"], entry["top1_agreement_count"], "agreement")
    _same(changed["mean_nll_delta"], entry["mean_nll_delta"], "paired loss")
    _same(
        changed["paired_circular_bootstrap"],
        entry["paired_circular_bootstrap"],
        "resampling interval",
    )
    _same(
        evaluation["packed"]["top1_correct"],
        entry["top1_correct"],
        "correct predictions",
    )
    for variant in ("packed", "dense"):
        _same(
            evaluation[variant]["perplexity"],
            entry[f"{variant}_perplexity"],
            "perplexity",
        )


def validate(root, *, expected_sha256):
    report = _pinned(root / "exchange.json", expected_sha256)
    if report.get("schema") != "slatequant-decoder-exchange/1":
        raise ValueError("Unsupported decoder exchange")
    settings = report["settings"]
    families = report["decoders"]
    if (
        not isinstance(families, dict)
        or not families
        or not families.keys() <= {"gpt2", "llama"}
    ):
        raise ValueError("Unknown exchange family")
    _same(sorted(families), settings["families"], "family list")
    training = root / "training"
    data, pin = load_receipt(training, expected_sha256=report["training_sha256"])
    _same(sorted(data["decoders"]), sorted(families), "trained models")
    corpus = audit(training, expected_sha256=pin)
    _same(
        corpus,
        _pinned(root / "corpus.json", report["corpus_report_sha256"]),
        "corpus boundaries",
    )
    _same(corpus["corpus_sha256"], report["corpus_sha256"], "corpus identity")
    checked = {}
    for family, entry in families.items():
        _same(
            data["decoders"][family]["model_sha256"],
            entry["model_sha256"],
            "trained weights",
        )
        _models(root, family, entry)
        folder = root / family
        items, _ = check(
            folder / "candidates", expected_sha256=entry["candidates_sha256"]
        )
        _same(items["training_sha256"], pin, "candidate training identity")
        _same(items["reference_sha256"], entry["model_sha256"], "candidate reference")
        chosen = items["candidates"][entry["winner"]]
        for key in ("checkpoint_sha256", "registered_bytes", "directory_bytes"):
            _same(chosen[key], entry[key], f"winner {key}")
        if chosen["directory_bytes"] > settings["max_directory_bytes"][family]:
            raise ValueError("Winner exceeds its directory budget")
        _scores(folder, entry, settings)
        checked[family] = {
            "model_sha256": entry["model_sha256"],
            "checkpoints": len(items["candidates"]),
            "projections": sum(item["layers"] for item in items["candidates"].values()),
            "winner": entry["winner"],
            "targets": entry["scored_targets"],
        }
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected-exchange-sha256", required=True)
    args = parser.parse_args()
    try:
        result = validate(args.directory, expected_sha256=args.expected_exchange_sha256)
    except (KeyError, TypeError, ImportError, OSError, ValueError) as exc:
        parser.error(f"Decoder exchange verification failed, {exc}")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
