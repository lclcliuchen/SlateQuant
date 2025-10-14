"""Stream checkpoint metadata and verify content without allocating a decoder."""

from hashlib import sha256
from math import prod

from ._shards import _shard_limit, _ShardReader
from .archive import _arrays
from .checkpoint import (
    _CHECKSUM_SIZE,
    _CHUNK_SIZE,
    _DEFAULT_TENSOR_LIMIT,
    _DTYPE_BYTES,
    _check_checkpoint_pin,
    _checked_checkpoint_manifest,
    _finish_checkpoint,
    _open_checkpoint,
    _tensor_limit,
)


def _consume(stream, digest, scratch, size, *, local=None):
    """Hash an exact payload range under the caller's byte limit."""
    while size:
        view = scratch[: min(len(scratch), size)]
        if stream.readinto(view) != len(view):
            raise ValueError("Truncated checkpoint tensor payload")
        digest.update(view)
        if local is not None:
            local.update(view)
        size -= len(view)


def _fields(manifest, descriptions):
    """Yield the fields in canonical wire order, retaining all tied names."""
    for tensor in manifest["tensors"]:
        size = prod(tensor["shape"]) * _DTYPE_BYTES[tensor["dtype"]]
        yield {"kind": "registered", **tensor, "bytes": size}
    for name, geometry, count, bias in descriptions:
        for field, dtype, shape in _arrays(geometry, count, bias):
            yield {
                "kind": "projection",
                "module": name,
                "field": field,
                "dtype": dtype.name,
                "shape": list(shape),
                "bytes": prod(shape) * dtype.itemsize,
            }


def _byte_totals(records):
    totals = {"registered": {}, "projection": {}}
    for record in records:
        group = totals[record["kind"]]
        key = record["field"] if record["kind"] == "projection" else record["dtype"]
        group[key] = group.get(key, 0) + record["bytes"]
    return totals


def _inspect_fields(stream, digest, scratch, records):
    for record in records:
        local = sha256()
        offset = stream.tell()
        _consume(stream, digest, scratch, record["bytes"], local=local)
        yield {**record, "offset": offset, "sha256": local.hexdigest()}


def _shard_map(index, fields):
    """Locate each payload fragment within its verified shard and field."""
    width = index["shard_bytes"]
    shards = [
        {**entry, "offset": position * width, "fields": []}
        for position, entry in enumerate(index["shards"])
    ]
    for position, field in enumerate(fields):
        consumed = 0
        while consumed < field["bytes"]:
            shard, offset = divmod(field["offset"] + consumed, width)
            size = min(width - offset, field["bytes"] - consumed)
            shards[shard]["fields"].append(
                {
                    "index": position,
                    "offset": offset,
                    "field_offset": consumed,
                    "bytes": size,
                }
            )
            consumed += size
    return shards


def inspect_model_checkpoint(
    path,
    *,
    details=False,
    expected_checkpoint_sha256=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
):
    """Verify a model file or shard directory and return a storage summary.

    Verify all bytes, including shard hashes and the checkpoint footer.
    No PyTorch template is needed for the scan. Use load_model_checkpoint
    to check the actual model bindings and packed tensor values.
    The byte breakdown counts shared storage once, grouping registered
    tensors by data type and packed projections by field.

    With details=True, include the absolute offset and SHA-256 of each
    registered tensor and packed field, using the same single scan. The
    layout records all module paths and any declared stock architecture.
    For a directory, shards also maps each physical fragment to its field
    index and offset. Empty fields consume no shard space.
    """
    if type(details) is not bool:
        raise TypeError("details must be a Boolean")
    _check_checkpoint_pin(expected_checkpoint_sha256)
    maximum = _tensor_limit(max_tensor_bytes)
    if max_shard_bytes is not None:
        _shard_limit(max_shard_bytes)
    with _open_checkpoint(path, max_shard_bytes) as (stream, size):
        manifest, descriptions, digest = _checked_checkpoint_manifest(
            stream, size, maximum
        )
        header = stream.tell()
        payload = size - header - _CHECKSUM_SIZE
        scratch = memoryview(bytearray(min(payload, _CHUNK_SIZE)))
        extra = {}
        records = _fields(manifest, descriptions)
        if details:
            extra["layout"] = {
                "modules": manifest["modules"],
                "projections": manifest["projections"],
                "architecture": manifest.get("architecture"),
            }
            extra["fields"] = list(_inspect_fields(stream, digest, scratch, records))
            records = extra["fields"]
        else:
            _consume(stream, digest, scratch, payload)
        _, identity = _finish_checkpoint(stream, digest)
        _check_checkpoint_pin(expected_checkpoint_sha256, identity)
        if details and isinstance(stream, _ShardReader):
            extra["shards"] = _shard_map(stream.index, extra["fields"])
        return {
            "schema": manifest["schema"],
            "format": "sharded" if isinstance(stream, _ShardReader) else "single",
            "checkpoint_sha256": identity,
            "checkpoint_bytes": size,
            "header_bytes": header,
            "tensor_bytes": payload,
            "byte_breakdown": _byte_totals(records),
            "checksum_bytes": _CHECKSUM_SIZE,
            "modules": len(manifest["modules"]),
            "registered_tensors": len(manifest["tensors"]),
            "projections": len(descriptions),
            **extra,
        }
