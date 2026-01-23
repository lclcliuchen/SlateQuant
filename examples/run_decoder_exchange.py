"""Train two byte decoders, exchange their shards and compare packed checkpoints."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch
from check_byte_candidates import check
from fit_byte_candidates import PLANS, pack, write_report
from rank_byte_candidates import rank
from score_byte_winner import evaluate
from summarize_byte_loss import summarize
from trace_byte_loss import trace
from train_stock_pair import run as train
from transfer_stock_weights import transfer
from verify_byte_corpus import audit


def _settings(budgets, steps, seed):
    if not budgets or not budgets.keys() <= {"gpt2", "llama"}:
        raise ValueError("Choose GPT-2, Llama or both")
    if any(type(value) is not int or value < 1 for value in budgets.values()):
        raise ValueError("Use positive directory budgets in bytes")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("Choose between 1 and 10000 training updates")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Choose a nonnegative 31-bit training seed")
    return {
        "families": sorted(budgets),
        "max_directory_bytes": budgets,
        "training_steps": steps,
        "training_seed": seed,
        "calibration_seed": 441,
        "bootstrap_seed": 839,
        "block": 32,
        "draws": 2000,
    }


def _prepare(directory, training, pin, identity, family, settings):
    directory.mkdir()
    exchange = directory / "transfer"
    transferred = transfer(
        training / family,
        exchange,
        expected_model_sha256=identity,
        budget=49152,
        compression="zlib",
    )
    source = exchange / "restored"
    candidates = directory / "candidates"
    pack(
        training,
        family,
        source,
        candidates,
        names=PLANS,
        seed=settings["calibration_seed"],
        progressive=True,
        training_sha256=pin,
    )
    verified, candidates_pin = check(candidates)
    choice = rank(
        training,
        source,
        candidates,
        training_sha256=pin,
        candidates_sha256=candidates_pin,
        max_directory_bytes=settings["max_directory_bytes"][family],
    )
    selection_pin = write_report(directory / "selection.json", choice)
    winner = choice["winner"]
    selected = verified["candidates"][winner]
    return {
        "model_sha256": identity,
        "transfer_sha256": sha256(
            (exchange / "transfer.json").read_bytes()
        ).hexdigest(),
        "source_shards": transferred["source_shards"],
        "restored_shards": transferred["restored_shards"],
        "tensors": transferred["tensors"],
        "archive_bytes": transferred["archive_bytes"],
        "candidates_sha256": candidates_pin,
        "selection_sha256": selection_pin,
        "winner": winner,
        "checkpoint_sha256": selected["checkpoint_sha256"],
        "directory_bytes": selected["directory_bytes"],
        "registered_bytes": selected["registered_bytes"],
        "dense_registered_bytes": verified["dense_registered_bytes"],
        "scored_policies": len(choice["scores"]),
        "excluded": choice["excluded"],
    }


def _evaluate(directory, training, selected, settings):
    base = (training, directory / "transfer/restored", directory / "candidates")
    result = evaluate(
        *base,
        directory / "selection.json",
        expected_sha256=selected["selection_sha256"],
    )
    evaluation = directory / "evaluation.json"
    evaluation_pin = write_report(evaluation, result)
    direct = trace(*base, evaluation, expected_sha256=evaluation_pin)
    target_file = directory / "trace.json"
    trace_pin = write_report(target_file, direct)
    changes = summarize(
        target_file,
        expected_sha256=trace_pin,
        block=settings["block"],
        draws=settings["draws"],
        seed=settings["bootstrap_seed"],
    )
    drift_pin = write_report(directory / "drift.json", changes)
    score = result["evaluation"]
    return {
        **selected,
        "evaluation_sha256": evaluation_pin,
        "trace_sha256": trace_pin,
        "drift_sha256": drift_pin,
        "scored_targets": score["scored_tokens"],
        "dense_perplexity": score["dense"]["perplexity"],
        "packed_perplexity": score["packed"]["perplexity"],
        "mean_nll_delta": changes["mean_nll_delta"],
        "paired_circular_bootstrap": changes["paired_circular_bootstrap"],
        "top1_agreement_count": changes["agreement"],
        "top1_correct": score["packed"]["top1_correct"],
    }


def run(corpus, directory, *, budgets, steps, seed):
    settings = _settings(budgets, steps, seed)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    packages = {
        name: version(name)
        for name in (
            "hlb-gpt",
            "torcharchive",
            "slatequant",
            "torch",
            "transformers",
            "safetensors",
            "tiktoken",
        )
    }
    directory.mkdir()
    training = directory / "training"
    trained = train(
        corpus, training, steps=steps, seed=seed, families=settings["families"]
    )
    pin = sha256((training / "training.json").read_bytes()).hexdigest()

    # Finish every selection before the first held-out score.
    pending = {
        family: _prepare(
            directory / family, training, pin, record["model_sha256"], family, settings
        )
        for family, record in trained["decoders"].items()
    }
    outcomes = {
        family: _evaluate(directory / family, training, selection, settings)
        for family, selection in pending.items()
    }
    regions = audit(training, expected_sha256=pin)
    audit_pin = write_report(directory / "corpus.json", regions)
    report = {
        "schema": "slatequant-decoder-exchange/1",
        "settings": settings,
        "packages": packages,
        "corpus_sha256": regions["corpus_sha256"],
        "corpus_report_sha256": audit_pin,
        "training_sha256": pin,
        "decoders": outcomes,
    }
    write_report(directory / "exchange.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument(
        "destination", type=Path, help="Fresh directory for all artifacts"
    )
    parser.add_argument("--family", choices=("gpt2", "llama", "both"), default="both")
    parser.add_argument("--gpt2-bytes", type=int, default=80000)
    parser.add_argument("--llama-bytes", type=int, default=62000)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    budgets = {"gpt2": args.gpt2_bytes, "llama": args.llama_bytes}
    if args.family != "both":
        budgets = {args.family: budgets[args.family]}
    try:
        report = run(
            args.corpus,
            args.destination,
            budgets=budgets,
            steps=args.steps,
            seed=args.seed,
        )
    except (ImportError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
