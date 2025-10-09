"""Stream checkpoint metadata and verify content without allocating a decoder."""

from ._shards import _shard_limit, _ShardReader
from .checkpoint import (
    _CHECKSUM_SIZE,
    _CHUNK_SIZE,
    _DEFAULT_TENSOR_LIMIT,
    _check_checkpoint_pin,
    _checked_checkpoint_manifest,
    _finish_checkpoint,
    _open_checkpoint,
    _tensor_limit,
)


def _consume(stream, digest, scratch, size):
    """Hash an exact payload range under the caller's byte limit."""
    while size:
        view = scratch[: min(len(scratch), size)]
        if stream.readinto(view) != len(view):
            raise ValueError("Truncated checkpoint tensor payload")
        digest.update(view)
        size -= len(view)


def inspect_model_checkpoint(
    path,
    *,
    expected_checkpoint_sha256=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
):
    """Verify a model file or shard directory and return a storage summary.

    Verify all bytes, including shard hashes and the checkpoint footer.
    No PyTorch template is needed for the scan. Use load_model_checkpoint
    to check the actual model bindings and packed tensor values.
    """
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
        _consume(stream, digest, scratch, payload)
        _, identity = _finish_checkpoint(stream, digest)
        _check_checkpoint_pin(expected_checkpoint_sha256, identity)
        return {
            "schema": manifest["schema"],
            "format": "sharded" if isinstance(stream, _ShardReader) else "single",
            "checkpoint_sha256": identity,
            "checkpoint_bytes": size,
            "header_bytes": header,
            "tensor_bytes": payload,
            "checksum_bytes": _CHECKSUM_SIZE,
            "modules": len(manifest["modules"]),
            "registered_tensors": len(manifest["tensors"]),
            "projections": len(descriptions),
        }
