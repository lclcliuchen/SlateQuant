"""Cross-check candidate descriptions, fit diagnostics and packed file sizes."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from fit_byte_candidates import MODEL_LIMIT, PLANS, SHARD_BYTES
from verify_byte_corpus import _digest, read_json

from slatequant import inspect_model_checkpoint


def _same(left, right, description):
    # Keep booleans separate from integral fields and compare tuples as JSON arrays.
    if json.dumps(left, sort_keys=True) != json.dumps(right, sort_keys=True):
        raise ValueError(f"Inconsistent {description}")


def _positive(item, name):
    value = item.get(name)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected a positive {name}")
    return value


def _check_layers(fit, inventory, name):
    layers = fit.get("layers")
    projections = inventory["layout"]["projections"]
    if not isinstance(layers, dict) or set(layers) != {p["name"] for p in projections}:
        raise ValueError("The packed projections and fit report cover different layers")
    methods = Counter()
    plan = PLANS[name]
    for projection in projections:
        key = projection["name"]
        layer = layers[key]
        if not isinstance(layer, dict):
            raise ValueError(f"Invalid layer record for {key}")
        shape = projection["shape"]
        _same(layer.get("shape"), shape, f"stored shape for {key}")
        columns = layer.get("residual_columns")
        if (
            not isinstance(columns, list)
            or len(columns) != projection["residual_count"]
        ):
            raise ValueError(f"Residual width differs for {key}")
        _same(
            projection["residual_count"],
            plan.options.keep,
            f"residual budget for {key}",
        )
        method = layer.get("weight_method")
        if method not in ("clip", plan.options.weight_method):
            raise ValueError(f"Unexpected fitted method for {key}")
        methods[method] += 1
        higher = plan.int8_down and key.endswith((".mlp.c_proj", ".mlp.down_proj"))
        for field in (
            "bits",
            "activation_bits",
            "activation_mode",
            "activation_dtype",
            "sparsity",
            "group_size",
        ):
            expected = getattr(plan.options, field)
            if field == "activation_bits" and expected is None:
                expected = plan.options.bits
            if higher and field in ("bits", "activation_bits"):
                expected = 8
            _same(shape[field], expected, f"{field} for {key}")
    return dict(methods)


def _check_one(directory, report, name, entry):
    if name not in PLANS or not isinstance(entry, dict):
        raise ValueError("Unknown packing policy")
    _same(entry.get("plan"), asdict(PLANS[name]), "candidate specification")
    folder = directory / name
    if folder.is_symlink() or (folder / "fit.json").is_symlink():
        raise ValueError("Supply regular local candidate files")
    fit, fit_digest = read_json(folder / "fit.json", 1 << 20)
    if not isinstance(fit, dict) or not isinstance(fit.get("calibration"), dict):
        raise ValueError("Invalid calibration report")
    _same(fit_digest, entry.get("fit_sha256"), "fit digest")
    _same(fit.get("model_sha256"), report.get("reference_sha256"), "reference weights")
    _same(fit.get("model_type"), report.get("family"), "decoder family")
    _same(fit["calibration"].get("seed"), report.get("seed"), "calibration seed")
    _same(fit["calibration"].get("tokens"), report["fit"].get("tokens"), "fit tokens")
    _same("stages" in fit, report.get("progressive"), "calibration mode")
    weights = folder / "weights"
    storage = inspect_model_checkpoint(
        weights, details=True, max_shard_bytes=SHARD_BYTES, max_tensor_bytes=MODEL_LIMIT
    )
    _same(storage["format"], "sharded", "storage mode")
    recorded = fit.get("storage")
    if not isinstance(recorded, dict):
        raise ValueError("Missing fit storage diagnostics")
    _same(recorded.get("packed_tensor_bytes"), storage["tensor_bytes"], "fit storage")
    _same(
        recorded.get("dense_tensor_bytes"),
        report.get("dense_registered_bytes"),
        "dense storage",
    )
    _same(fit.get("checkpoint_sha256"), storage["checkpoint_sha256"], "packed identity")
    for key in ("checkpoint_sha256", "tensor_bytes", "checkpoint_bytes"):
        _same(entry.get(key), storage[key], key)
    _same(entry.get("layers"), storage["projections"], "projection count")
    _same(entry.get("registered_bytes"), storage["tensor_bytes"], "registered size")
    directory_bytes = (
        storage["checkpoint_bytes"] + (weights / "manifest.json").stat().st_size
    )
    _same(entry.get("directory_bytes"), directory_bytes, "checkpoint directory size")
    _same(
        entry.get("selected_methods"),
        _check_layers(fit, storage, name),
        "selected fitters",
    )


def check(directory, *, expected_sha256=None):
    report, digest = read_json(
        directory / "candidates.json", 1 << 20, expected_sha256=expected_sha256
    )
    if (
        not isinstance(report, dict)
        or report.get("schema") != "slatequant-byte-candidates/1"
    ):
        raise ValueError("Unsupported candidate report")
    entries = report.get("candidates")
    if not isinstance(entries, dict) or not entries or len(entries) > len(PLANS):
        raise ValueError("Invalid candidate inventory")
    _same(report.get("shard_bytes"), SHARD_BYTES, "shard size")
    _positive(report, "dense_registered_bytes")
    if not isinstance(report.get("fit"), dict):
        raise ValueError("Missing fit region")
    _positive(report["fit"], "tokens")
    if report.get("family") not in ("gpt2", "llama"):
        raise ValueError("Unknown decoder family")
    if type(report.get("seed")) is not int or not 0 <= report["seed"] < 2**31:
        raise ValueError("Invalid calibration seed")
    for identity in (
        report.get("training_sha256"),
        report.get("reference_sha256"),
        report["fit"].get("sha256"),
    ):
        if not _digest(identity):
            raise ValueError("Missing training, model or fit identity")
    for name, entry in entries.items():
        _check_one(directory, report, name, entry)
    return report, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected-candidates-sha256")
    args = parser.parse_args()
    try:
        report, digest = check(
            args.directory, expected_sha256=args.expected_candidates_sha256
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    rows = report["candidates"]
    print(
        json.dumps(
            {
                "candidates_sha256": digest,
                "verified_checkpoints": len(rows),
                "verified_projections": sum(row["layers"] for row in rows.values()),
                "checkpoint_directories_bytes": sum(
                    row["directory_bytes"] for row in rows.values()
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
