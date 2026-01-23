"""Audit a byte training receipt, corpus reconstruction and role boundaries."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

_ROLES = ("train", "validation", "fit", "ranking", "heldout")
_EXACT_CHARS = {"validation": 256, "fit": 256, "ranking": 256, "heldout": 512}
_MAX_BYTES = 1 << 20


def _unique(entries):
    data = {}
    for name, value in entries:
        if name in data:
            raise ValueError(f"Duplicate field {name!r}")
        data[name] = value
    return data


def _nonfinite(number):
    raise ValueError(f"Invalid number {number}")


def _finite_float(number):
    value = float(number)
    if not isfinite(value):
        _nonfinite(number)
    return value


def read_json(path, maximum, *, expected_sha256=None):
    """Check the exact bytes of one UTF-8 JSON record before decoding."""
    with path.open("rb") as source:
        raw = source.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError(f"{path.name} exceeds {maximum} bytes")
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_nonfinite,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep") from exc
    return value, digest


def _digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def load_receipt(folder, *, expected_sha256=None):
    data, digest = read_json(
        folder / "training.json", 65536, expected_sha256=expected_sha256
    )
    if not isinstance(data, dict) or data.get("schema") != "slatequant-byte-decoders/1":
        raise ValueError("Unsupported training receipt")
    if not _digest(data.get("corpus_sha256")) or not _digest(
        data.get("tokenizer_sha256")
    ):
        raise ValueError("Missing corpus or tokenizer identity")
    regions = data.get("regions")
    if not isinstance(regions, dict) or set(regions) != set(_ROLES):
        raise ValueError("Expected five byte regions")
    total = 0
    for role, record in regions.items():
        if (
            not isinstance(record, dict)
            or type(record.get("tokens")) is not int
            or record["tokens"] <= 0
            or not _digest(record.get("sha256"))
        ):
            raise ValueError(f"Invalid region metadata for {role}")
        total += record["tokens"]
    models = data.get("decoders")
    if (
        not isinstance(models, dict)
        or not models
        or not models.keys() <= {"gpt2", "llama"}
    ):
        raise ValueError("Invalid set of trained decoders")
    if any(
        not isinstance(record, dict) or not _digest(record.get("model_sha256"))
        for record in models.values()
    ):
        raise ValueError("Missing logical decoder identity")
    if (
        total > _MAX_BYTES
        or type(data.get("context")) is not int
        or data["context"] != 64
    ):
        raise ValueError("Invalid corpus size or decoder context")
    return data, digest


def region_bytes(folder, receipt, role):
    """Read only the requested role. This keeps selection separate from final scoring."""
    if role not in _ROLES:
        raise ValueError("Unknown corpus role")
    path = folder / f"{role}.jsonl"
    if role in ("train", "validation"):
        obj, _ = read_json(path, 6 * _MAX_BYTES + 64)
        if (
            not isinstance(obj, dict)
            or set(obj) != {"text"}
            or not isinstance(obj["text"], str)
        ):
            raise ValueError(f"Expected one text object for {role}")
        data = obj["text"].encode("utf-8")
    else:
        values, _ = read_json(path, 16384)
        if not isinstance(values, list) or any(
            type(v) is not int or not 0 <= v <= 255 for v in values
        ):
            raise ValueError(f"Expected byte IDs for {role}")
        data = bytes(values)
    record = receipt["regions"][role]
    if len(data) != record["tokens"] or sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Byte count or payload changed for {role}")
    length = len(data.decode("utf-8"))
    if role in _EXACT_CHARS:
        if length != _EXACT_CHARS[role]:
            raise ValueError(f"Invalid character boundary for {role}")
    elif length < 768:
        raise ValueError("Training prefix is too short")
    return data


def audit(folder, *, expected_sha256=None):
    receipt, digest = load_receipt(folder, expected_sha256=expected_sha256)
    parts = {}
    accumulator = sha256()
    offset = 0
    for role in _ROLES:
        data = region_bytes(folder, receipt, role)
        accumulator.update(data)
        parts[role] = {
            "start": offset,
            "stop": offset + len(data),
            "characters": len(data.decode("utf-8")),
        }
        offset += len(data)
    if accumulator.hexdigest() != receipt["corpus_sha256"]:
        raise ValueError("Reconstructed corpus differs from the training receipt")
    return {
        "schema": "slatequant-byte-audit/1",
        "training_sha256": digest,
        "corpus_sha256": accumulator.hexdigest(),
        "bytes": offset,
        "regions": parts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "training", type=Path, help="Directory from train_stock_pair.py"
    )
    parser.add_argument("--expected-training-sha256")
    args = parser.parse_args()
    try:
        report = audit(args.training, expected_sha256=args.expected_training_sha256)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
