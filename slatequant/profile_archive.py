"""Deterministic checked storage for complete projection input profiles."""

import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from struct import Struct

from .archive import _unique_object, atomic_output
from .model import LinearBinding
from .model_calibration import _positive_integer
from .profile_origin import ProfileOrigin
from .profiles import (
    _DEFAULT_PROFILE_BYTES,
    _FEATURE_BYTES,
    LayerInputProfile,
    _profile_set,
    _validate_binding,
)

_MAGIC = b"QUIKAP01"
_BOUND_MAGIC = b"QUIKAP02"
_MODEL_MAGIC = b"QUIKAP03"
_HEADER = Struct("<8sI")
_MAX_MANIFEST_BYTES = 4 << 20
_CHECKSUM_BYTES = sha256().digest_size
_FIELDS = {"binding", "calls", "rows", "parameter_sha256"}


def save_input_profiles(
    path, profiles, *, max_profile_bytes=_DEFAULT_PROFILE_BYTES, overwrite=False
):
    """Atomically publish a new input profile file, sorted by layer name."""
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a boolean")
    limit = _positive_integer(max_profile_bytes, "Profile byte limit")
    checked = _profile_set(profiles, limit)
    ordered = [checked[name] for name in sorted(checked)]
    layers = [
        {
            "binding": asdict(item.binding),
            "calls": item.calls,
            "rows": item.rows,
            "parameter_sha256": item.parameter_sha256,
        }
        for item in ordered
    ]
    document = {"layers": layers}
    magic = _MAGIC
    origin = ordered[0].origin
    if origin is not None:
        document["origin"] = origin.as_dict()
        magic = _BOUND_MAGIC if origin.model_sha256 is None else _MODEL_MAGIC
    metadata = json.dumps(
        document, separators=(",", ":"), allow_nan=False, sort_keys=True
    ).encode("ascii")
    if len(metadata) > _MAX_MANIFEST_BYTES:
        raise ValueError("Input profile manifest exceeds its byte limit")
    digest = sha256()
    with atomic_output(path, overwrite=overwrite) as stream:
        header = _HEADER.pack(magic, len(metadata))
        stream.write(header)
        stream.write(metadata)
        digest.update(header)
        digest.update(metadata)
        for item in ordered:
            for vector in (item._peak_bytes, item._square_bytes):
                stream.write(vector)
                digest.update(vector)
        stream.write(digest.digest())


def _manifest(metadata, magic):
    try:
        data = json.loads(metadata.decode("ascii"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid input profile JSON") from error
    expected = {"layers"} if magic == _MAGIC else {"layers", "origin"}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError("Invalid input profile manifest")
    layers = data["layers"]
    if not isinstance(layers, list) or not layers:
        raise ValueError("Expected a nonempty input profile layer list")
    origin = None
    if magic != _MAGIC:
        origin = ProfileOrigin.from_dict(data["origin"])
        if (origin.model_sha256 is not None) != (magic == _MODEL_MAGIC):
            raise ValueError("Input profile version disagrees with model identity")
    return origin, list(_records(layers))


def _records(layers):
    seen = set()
    for item in layers:
        if not isinstance(item, dict) or set(item) != _FIELDS:
            raise ValueError("Invalid input profile layer record")
        description = item["binding"]
        if (
            not isinstance(description, dict)
            or description.keys() != LinearBinding.__dataclass_fields__.keys()
            or not isinstance(description.get("paths"), list)
        ):
            raise ValueError("Invalid input profile projection fields")
        binding = LinearBinding(**{**description, "paths": tuple(description["paths"])})
        _validate_binding(binding)
        if not seen.isdisjoint(binding.paths):
            raise ValueError("Duplicate projection in input profiles")
        seen.update(binding.paths)
        yield binding, item


def load_input_profiles(path, *, max_profile_bytes=_DEFAULT_PROFILE_BYTES):
    """Read a complete file after checking schema, tensor capacities and SHA-256."""
    limit = _positive_integer(max_profile_bytes, "Profile byte limit")
    with Path(path).open("rb") as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError("Truncated input profile header")
        magic, size = _HEADER.unpack(header)
        if (
            magic not in (_MAGIC, _BOUND_MAGIC, _MODEL_MAGIC)
            or not 0 < size <= _MAX_MANIFEST_BYTES
        ):
            raise ValueError("Invalid input profile header")
        metadata = stream.read(size)
        if len(metadata) != size:
            raise ValueError("Truncated input profile manifest")
        origin, records = _manifest(metadata, magic)
        amount = sum(binding.inputs * _FEATURE_BYTES for binding, _ in records)
        if amount > limit:
            raise ValueError(
                f"Input profiles require {amount} bytes, above the {limit}-byte limit"
            )
        expected = _HEADER.size + size + amount + _CHECKSUM_BYTES
        if os.fstat(stream.fileno()).st_size != expected:
            raise ValueError("Input profile file size does not match its manifest")
        digest = sha256(header)
        digest.update(metadata)
        profiles = {}
        for binding, item in records:
            peaks = stream.read(binding.inputs * 4)
            squares = stream.read(binding.inputs * 8)
            digest.update(peaks)
            digest.update(squares)
            profiles[binding.name] = LayerInputProfile(
                binding,
                item["calls"],
                item["rows"],
                item["parameter_sha256"],
                peaks,
                squares,
                origin=origin,
            )
        if stream.read(_CHECKSUM_BYTES) != digest.digest() or stream.read(1):
            raise ValueError("Input profile checksum mismatch")
    return profiles
