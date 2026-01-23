"""Cross-check tiled byte scores using full decoder logits and FP64 losses."""

import argparse
import json
import math
from pathlib import Path

import torch
from fit_byte_candidates import MODEL_LIMIT, PLANS, SHARD_BYTES, write_report
from verify_byte_corpus import load_receipt, read_json, region_bytes

from slatequant import load_model_checkpoint, load_verified_stock_model


def windows(length):
    """Predict all targets once using fresh positions in overlapping contexts."""
    if type(length) is not int or length < 2:
        raise ValueError("Provide at least two byte IDs")
    first = 1
    start = 0
    while first < length:
        stop = min(start + 64, length)
        yield start, stop, first
        first = stop
        start += 32


def _full(model, inputs, first):
    logits = model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        use_cache=False,
        return_dict=True,
    ).logits
    rows = logits[0, first - 1 : -1].double()
    targets = inputs[0, first:]
    losses = torch.nn.functional.cross_entropy(rows, targets, reduction="none")
    if not bool(torch.isfinite(losses).all()):
        raise ValueError("Non-finite direct loss")
    return losses.tolist(), rows.argmax(dim=-1).tolist()


@torch.inference_mode()
def paired(dense, packed, data):
    records = []
    for start, stop, first in windows(len(data)):
        inputs = torch.tensor([list(data[start:stop])], dtype=torch.long)
        original, ref_ids = _full(dense, inputs, first - start)
        deployed, out_ids = _full(packed, inputs, first - start)
        for row, pos in enumerate(range(first, stop)):
            records.append(
                {
                    "position": pos,
                    "window_start": start,
                    "dense_nll": original[row],
                    "packed_nll": deployed[row],
                    "dense_correct": ref_ids[row] == data[pos],
                    "packed_correct": out_ids[row] == data[pos],
                    "agree": ref_ids[row] == out_ids[row],
                }
            )
    return records


def _compare(measured, expected, field):
    if type(expected) not in (int, float) or not math.isclose(
        measured, expected, rel_tol=1e-7, abs_tol=1e-6
    ):
        raise ValueError(f"Direct score disagrees with {field}")


def verify(records, report):
    count = len(records)
    if not count or report["scored_tokens"] != count:
        raise ValueError("Inconsistent number of targets")
    spans = list(windows(count + 1))
    if (
        report.get("input_tokens") != count + 1
        or report.get("context_size") != 64
        or report.get("stride") != 32
        or report.get("windows") != len(spans)
    ):
        raise ValueError("Unexpected held-out scoring geometry")
    summary = {}
    for variant in ("dense", "packed"):
        total = math.fsum(r[f"{variant}_nll"] for r in records)
        mean = total / count
        correct = sum(r[f"{variant}_correct"] for r in records)
        row = report[variant]
        _compare(mean, row["mean_negative_log_likelihood"], f"{variant} mean loss")
        _compare(
            total / count,
            row["negative_log_likelihood"] / count,
            f"{variant} total loss",
        )
        if row["scored_tokens"] != count or row["top1_correct"] != correct:
            raise ValueError(f"Direct counts disagree for {variant}")
        _compare(math.exp(mean), row["perplexity"], f"{variant} perplexity")
        _compare(correct / count, row["top1_accuracy"], f"{variant} accuracy")
        summary[variant] = {
            "mean_nll": mean,
            "top1_correct": correct,
            "mean_nll_difference": mean - row["mean_negative_log_likelihood"],
        }
    changes = [r["packed_nll"] - r["dense_nll"] for r in records]
    agreement = sum(r["agree"] for r in records)
    expected = report["comparison"]
    _compare(math.fsum(changes) / count, expected["mean_nll_delta"], "loss change")
    _compare(
        math.fsum(map(abs, changes)) / count,
        expected["mean_abs_target_nll_delta"],
        "absolute drift",
    )
    _compare(
        max(map(abs, changes)), expected["max_abs_target_nll_delta"], "maximum drift"
    )
    _compare(agreement / count, expected["top1_agreement"], "prediction agreement")
    if expected["top1_agreement_count"] != agreement:
        raise ValueError("Direct top-1 agreement count differs")
    return summary


def trace(training, source, candidates, result, *, expected_sha256):
    if not expected_sha256:
        raise ValueError("Supply the expected evaluation SHA-256")
    report, digest = read_json(result, 1 << 20, expected_sha256=expected_sha256)
    if (
        not isinstance(report, dict)
        or report.get("schema") != "slatequant-byte-evaluation/1"
    ):
        raise ValueError("Expected a byte evaluation report")
    name = report.get("winner")
    if not isinstance(name, str) or name not in PLANS:
        raise ValueError("Unknown winner")
    receipt, pin = load_receipt(training)
    if (
        pin != report.get("training_sha256")
        or report.get("heldout") != receipt["regions"]["heldout"]
    ):
        raise ValueError("Unexpected held-out region or training receipt")
    family = report.get("family")
    if not isinstance(family, str) or family not in receipt["decoders"]:
        raise ValueError("Unknown decoder family")
    reference = receipt["decoders"][family]["model_sha256"]
    evaluation = report.get("evaluation")
    if not isinstance(evaluation, dict) or not evaluation.get("checkpoint_sha256"):
        raise ValueError("Missing packed checkpoint identity")
    if (
        reference != evaluation["reference_sha256"]
        or evaluation["workload"] != "byte-heldout"
    ):
        raise ValueError("Unexpected dense model or evaluation role")
    dense, _ = load_verified_stock_model(
        source,
        expected_model_sha256=reference,
        max_tensor_bytes=MODEL_LIMIT,
        max_template_bytes=MODEL_LIMIT,
    )
    packed = load_model_checkpoint(
        candidates / name / "weights",
        dense,
        expected_checkpoint_sha256=evaluation["checkpoint_sha256"],
        max_tensor_bytes=MODEL_LIMIT,
        max_shard_bytes=SHARD_BYTES,
    )
    tokens = region_bytes(training, receipt, "heldout")
    records = paired(dense.eval(), packed.eval(), tokens)
    summary = verify(records, evaluation)
    return {
        "schema": "slatequant-byte-trace/1",
        "evaluation_sha256": digest,
        "winner": name,
        "family": family,
        "checkpoint_sha256": evaluation["checkpoint_sha256"],
        "heldout_sha256": receipt["regions"]["heldout"]["sha256"],
        "summary": summary,
        "targets": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument(
        "trace", type=Path, help="New JSON file with position-wise losses"
    )
    parser.add_argument("--expected-evaluation-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        if args.trace.exists() or args.trace.is_symlink():
            raise FileExistsError(args.trace)
        output = trace(
            args.training,
            args.source,
            args.candidates,
            args.evaluation,
            expected_sha256=args.expected_evaluation_sha256,
        )
        digest = write_report(args.trace, output)
    except (ImportError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "trace_sha256": digest,
                "targets": len(output["targets"]),
                "summary": output["summary"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
