"""Pack a byte decoder with several mixed-precision policies on one fit split."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from verify_byte_corpus import load_receipt, region_bytes

from slatequant import (
    LayerCalibrationOptions,
    StockBlockPlan,
    inspect_model_checkpoint,
    inspect_stock_model,
    pack_stock_checkpoint,
)

SHARD_BYTES = 49152
MODEL_LIMIT = 16 << 20


def _plan(*, int8_down=False, **settings):
    if settings.get("weight_method") in ("gptq", "sparsegpt"):
        settings["gptq_block_size"] = 32
    return StockBlockPlan(
        LayerCalibrationOptions(group_size=32, **settings),
        int8_down=int8_down,
    )


PLANS = {
    "w8a8": _plan(bits=8, activation_bits=8),
    "w4a8": _plan(bits=4, activation_bits=8),
    "w4a4": _plan(bits=4, activation_bits=4),
    "affine": _plan(bits=4, activation_bits=4, activation_mode="affine"),
    "gptq": _plan(bits=4, activation_bits=4, weight_method="gptq"),
    "residual": _plan(bits=4, activation_bits=4, weight_method="gptq", keep=2),
    "mixed": _plan(
        bits=4,
        weight_method="gptq",
        keep=2,
        activation_mode="min-offset",
        activation_dtype="float16",
        int8_down=True,
    ),
    "sparse": _plan(
        bits=4, activation_bits=4, weight_method="sparsegpt", sparsity="2:4"
    ),
}


def write_report(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as out:
        out.write(raw)
    return sha256(raw).hexdigest()


def _pack(source, output, name, inputs, *, context, pin, seed, progressive):
    folder = output / name
    folder.mkdir()
    checkpoint = folder / "weights"
    plan = PLANS[name]
    fit = pack_stock_checkpoint(
        source,
        inputs,
        checkpoint,
        layers=plan,
        expected_model_sha256=pin,
        max_tensor_bytes=MODEL_LIMIT,
        max_template_bytes=MODEL_LIMIT,
        context_size=context,
        max_windows=16,
        max_rows=64,
        seed=seed,
        max_shard_bytes=SHARD_BYTES,
        progressive=progressive,
    )
    identity = fit["checkpoint_sha256"]
    storage = inspect_model_checkpoint(
        checkpoint, expected_checkpoint_sha256=identity, max_shard_bytes=SHARD_BYTES
    )
    if storage["projections"] != len(fit["layers"]):
        raise ValueError("Reloaded checkpoint has the wrong projection count")
    manifest = checkpoint / "manifest.json"
    part_bytes = sum(p.stat().st_size for p in checkpoint.glob("part-*.qmc"))
    if storage["checkpoint_bytes"] != part_bytes:
        raise ValueError("Shard sizes disagree with the logical checkpoint")
    methods = Counter(layer["weight_method"] for layer in fit["layers"].values())
    fit_sha256 = write_report(folder / "fit.json", fit)
    return {
        "plan": asdict(plan),
        "fit_sha256": fit_sha256,
        "checkpoint_sha256": identity,
        "layers": storage["projections"],
        "selected_methods": dict(methods),
        "registered_bytes": fit["storage"]["packed_tensor_bytes"],
        "tensor_bytes": storage["tensor_bytes"],
        "checkpoint_bytes": part_bytes,
        "directory_bytes": part_bytes + manifest.stat().st_size,
    }


def pack(
    training, family, source, output, *, names, seed, progressive, training_sha256=None
):
    names = tuple(names)
    if (
        not names
        or any(name not in PLANS for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Select distinct named packing policies")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Use a nonnegative 31-bit seed")
    if type(progressive) is not bool:
        raise ValueError("Progressive mode must be a boolean")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    receipt, digest = load_receipt(training, expected_sha256=training_sha256)
    if family not in receipt["decoders"]:
        raise ValueError("Requested family is absent from the training receipt")
    pin = receipt["decoders"][family]["model_sha256"]
    data = region_bytes(training, receipt, "fit")
    inventory = inspect_stock_model(
        source,
        expected_model_sha256=pin,
        max_tensor_bytes=MODEL_LIMIT,
        max_template_bytes=MODEL_LIMIT,
    )
    if (
        inventory["model_type"] != family
        or inventory["geometry"]["vocabulary_size"] != 256
        or inventory["geometry"]["context_size"] != receipt["context"]
    ):
        raise ValueError("The local model does not match the byte training geometry")

    # Each policy receives the identical verified input, even if files change later.
    with TemporaryDirectory(dir=output.parent) as root:
        directory = Path(root)
        inputs = directory / "fit.jsonl"
        write_report(inputs, list(data))
        records = {}
        for name in names:
            records[name] = _pack(
                source,
                directory,
                name,
                inputs,
                context=receipt["context"],
                pin=pin,
                seed=seed,
                progressive=progressive,
            )
        report = {
            "schema": "slatequant-byte-candidates/1",
            "family": family,
            "reference_sha256": pin,
            "training_sha256": digest,
            "seed": seed,
            "progressive": progressive,
            "shard_bytes": SHARD_BYTES,
            "dense_registered_bytes": inventory["template"]["registered_bytes"],
            "fit": receipt["regions"]["fit"],
            "candidates": records,
        }
        write_report(directory / "candidates.json", report)
        output.mkdir()
        for member in (*names, "candidates.json"):
            (directory / member).rename(output / member)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("family", choices=("gpt2", "llama"))
    parser.add_argument("source", type=Path, help="Original or repacked decoder")
    parser.add_argument("destination", type=Path, help="New directory")
    parser.add_argument("--candidate", action="append", choices=tuple(PLANS))
    parser.add_argument("--seed", type=int, default=441)
    parser.add_argument(
        "--single-pass", action="store_true", help="Fit on dense inputs"
    )
    parser.add_argument("--expected-training-sha256")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        result = pack(
            args.training,
            args.family,
            args.source,
            args.destination,
            names=args.candidate or PLANS,
            seed=args.seed,
            progressive=not args.single_pass,
            training_sha256=args.expected_training_sha256,
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
