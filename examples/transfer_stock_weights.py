"""Repackage a pinned sharded decoder through a verified TorchArchive archive."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from slatequant import inspect_stock_model

_INDEX = "model.safetensors.index.json"
_CONFIG = "config.json"


def _digest(path):
    accumulator = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            accumulator.update(block)
    return accumulator.hexdigest()


def _check_exchange(before, after, original, rebuilt):
    if original["tensor_sha256"] != rebuilt["tensor_sha256"]:
        raise ValueError("The set of named tensor payloads changed")
    if not before["payload_verified"] or not after["payload_verified"]:
        raise ValueError("Both inventories must cover complete tensor payloads")
    if before["model_sha256"] != after["model_sha256"]:
        raise ValueError("Repacking changed the decoder identity")
    if before["template"]["aliases"] != after["template"]["aliases"]:
        raise ValueError("Embedding aliases changed during reconstruction")
    tensor_count = len(original["tensor_sha256"])
    for inventory in before, after:
        if inventory["safetensors"]["tensor_count"] != tensor_count:
            raise ValueError("Tensor count differs between tools")
    return tensor_count


def _round_trip(source, staging, before, budget, compression):
    from torcharchive import (
        ArchiveReader,
        export_safetensors_index,
        fingerprint_safetensors_index,
        import_safetensors_index,
    )

    index = source / _INDEX
    original = fingerprint_safetensors_index(index)
    archive = staging / "weights.tensors"
    import_safetensors_index(index, archive, compression=compression, **original)
    with ArchiveReader(archive) as reader:
        if set(reader) != set(original["tensor_sha256"]):
            raise ValueError("Archive tensor names do not match the source")
        reader.verify()
        restored = staging / "restored"
        restored.mkdir()
        # Only model state goes through the archive. Configuration is a separate asset.
        (restored / _CONFIG).write_bytes((source / _CONFIG).read_bytes())
        export_safetensors_index(reader, restored / _INDEX, max_shard_bytes=budget)

    rebuilt = fingerprint_safetensors_index(restored / _INDEX)
    after = inspect_stock_model(
        restored, verify_weights=True, expected_model_sha256=before["model_sha256"]
    )
    tensors = _check_exchange(before, after, original, rebuilt)
    return {
        "schema": "slatequant-weight-transfer/1",
        "model_type": before["model_type"],
        "model_sha256": before["model_sha256"],
        "config_file_sha256": _digest(restored / _CONFIG),
        "source_index_sha256": original["expected_index_sha256"],
        "restored_index_sha256": rebuilt["expected_index_sha256"],
        "tensors": tensors,
        "tensor_bytes": before["safetensors"]["tensor_bytes"],
        "aliases": after["template"]["aliases"],
        "compression": compression,
        "archive_sha256": _digest(archive),
        "archive_bytes": archive.stat().st_size,
        "max_shard_bytes": budget,
        "source_shards": before["safetensors"]["shards"],
        "restored_shards": after["safetensors"]["shards"],
    }


def transfer(source, destination, *, expected_model_sha256, budget, compression):
    """Publish the archive, repacked decoder and receipt under a fresh directory."""
    if type(budget) is not int or budget <= 0:
        raise ValueError("Choose a positive shard budget in bytes")
    if compression not in ("zlib", "raw"):
        raise ValueError("Choose zlib or raw archive compression")
    if not expected_model_sha256:
        raise ValueError("Supply a trusted model SHA-256")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    before = inspect_stock_model(
        source, verify_weights=True, expected_model_sha256=expected_model_sha256
    )
    if before["safetensors"]["largest_tensor_bytes"] > budget:
        raise ValueError("Shard budget cannot fit the largest individual tensor")
    with TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory)
        report = _round_trip(source, staging, before, budget, compression)
        receipt = staging / "transfer.json"
        receipt.write_text(
            json.dumps(report, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        destination.mkdir()
        for item in ("weights.tensors", "restored", "transfer.json"):
            (staging / item).rename(destination / item)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local sharded Safetensors directory")
    parser.add_argument("destination", type=Path, help="New directory")
    parser.add_argument("--expected-model-sha256", required=True)
    parser.add_argument("--max-shard-bytes", type=int, default=49152)
    parser.add_argument("--compression", choices=("raw", "zlib"), default="zlib")
    args = parser.parse_args()
    try:
        report = transfer(
            args.source,
            args.destination,
            expected_model_sha256=args.expected_model_sha256,
            budget=args.max_shard_bytes,
            compression=args.compression,
        )
    except (ImportError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
