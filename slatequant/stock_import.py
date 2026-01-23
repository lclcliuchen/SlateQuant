"""Read bounded local Safetensors weights into an owned stock CPU model."""

import hashlib
import json
import os
import struct
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite, prod
from pathlib import Path

import numpy as np
import torch

from ._members import _open_child_member, _open_regular_member
from ._parameter_digest import _digest_tile
from ._shards import _MAX_SHARDS, _valid_hash
from .archive import _unique_object
from .checkpoint import _DEFAULT_TENSOR_LIMIT, _metadata
from .model_calibration import _positive_integer
from .transformers_cli import (
    _CONFIG_LIMIT,
    _TEMPLATE_LIMIT,
    _bad_constant,
    _build_template,
    _json_file,
    _meta_template,
    _stock_config,
)

_SINGLE = "model.safetensors"
_INDEX = "model.safetensors.index.json"
_INDEX_LIMIT = 4 << 20
_HEADER_LIMIT = 16 << 20
_IO_BYTES = 1 << 20
_LENGTH = struct.Struct("<Q")
_DTYPES = {
    "BOOL": (torch.bool, 1),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
    "I16": (torch.int16, 2),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
}
_NAMES = {dtype: name for name, (dtype, _) in _DTYPES.items()}
_FLOAT_WIDENING = {
    torch.float32: {torch.float16, torch.bfloat16},
    torch.float64: {torch.float16, torch.bfloat16, torch.float32},
}


@dataclass(frozen=True, slots=True)
class _Tensor:
    name: str
    dtype: torch.dtype
    item_bytes: int
    shape: tuple[int, ...]
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class _Shard:
    name: str
    revision: tuple[int, ...]
    data_offset: int
    tensors: tuple[_Tensor, ...]
    header_state: object | None


@dataclass(frozen=True, slots=True)
class _StockSource:
    constructor: Callable
    config: object
    config_sha256: str
    shards: tuple[_Shard, ...]
    records: dict[str, _Tensor]


def _revision(stream):
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _model_directory(path):
    path = Path(path)
    if os.name == "posix":
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as error:
            raise ValueError(
                "Stock model path must be a real local directory"
            ) from error
        try:
            yield descriptor
        finally:
            os.close(descriptor)
    else:
        if path.is_symlink() or not path.is_dir():
            raise ValueError("Stock model path must be a real local directory")
        yield path


@dataclass(frozen=True, slots=True)
class _LocalFile:
    directory: int | Path
    name: str
    revision: tuple[int, ...] | None = None

    @contextmanager
    def open(self, mode):
        try:
            child, separator, name = self.name.partition("/")
            if separator:
                stream = _open_child_member(self.directory, child, name, "Stock model")
            else:
                stream = _open_regular_member(self.directory, self.name, "Stock model")
        except OSError as error:
            raise ValueError(
                f"Cannot open local stock model file {self.name!r}"
            ) from error
        with stream:
            initial = _revision(stream)
            if self.revision is not None and initial != self.revision:
                raise ValueError(
                    f"Stock model file {self.name!r} changed before loading"
                )
            yield stream
            if _revision(stream) != initial:
                raise ValueError(
                    f"Stock model file {self.name!r} changed during reading"
                )


def _exists(directory, name):
    try:
        if isinstance(directory, int):
            os.stat(name, dir_fd=directory, follow_symlinks=False)
        else:
            (directory / name).lstat()
    except FileNotFoundError:
        return False
    return True


def _member_name(name):
    return (
        isinstance(name, str)
        and name.endswith(".safetensors")
        and not any(character in name for character in ("/", "\\", ":"))
        and all(
            ord(character) >= 32 and not 0xD800 <= ord(character) <= 0xDFFF
            for character in name
        )
    )


def _check_members(groups):
    """Accept flat shards or exactly one complete TorchArchive generation."""
    if all(_member_name(name) for name in groups):
        return
    folder, _, _ = next(iter(groups)).partition("/")
    prefix = "model-shards-"
    count = len(groups)
    if (
        folder.startswith(prefix)
        and _valid_hash(folder[len(prefix) :])
        and all(
            f"{folder}/model-{i:05d}-of-{count:05d}.safetensors" in groups
            for i in range(1, count + 1)
        )
    ):
        return
    raise ValueError("Invalid or unsafe Safetensors shard path in index")


def _index(directory, maximum):
    single, indexed = _exists(directory, _SINGLE), _exists(directory, _INDEX)
    if single == indexed:
        raise ValueError(f"Stock model requires exactly one of {_SINGLE} and {_INDEX}")
    if single:
        return {_SINGLE: None}, None
    data = _json_file(_LocalFile(directory, _INDEX), _INDEX_LIMIT, "Safetensors index")
    if not isinstance(data, dict) or not {"weight_map"} <= data.keys() <= {
        "weight_map",
        "metadata",
    }:
        raise ValueError("Invalid Safetensors index fields")
    weights, metadata = data["weight_map"], data.get("metadata", {})
    if not isinstance(weights, dict) or not weights or not isinstance(metadata, dict):
        raise ValueError("Invalid Safetensors index weight map or metadata")
    declared = metadata.get("total_size")
    if "total_size" in metadata and (
        type(declared) is not int or not 0 <= declared <= maximum
    ):
        raise ValueError(
            "Safetensors index tensor payload exceeds its byte limit or is invalid"
        )
    groups = {}
    for name, filename in weights.items():
        if not name or name == "__metadata__" or not isinstance(filename, str):
            raise ValueError(
                "Invalid tensor name or unsafe Safetensors shard path in index"
            )
        groups.setdefault(filename, set()).add(name)
    if len(groups) > _MAX_SHARDS:
        raise ValueError("Safetensors index exceeds its shard count limit")
    _check_members(groups)
    return groups, declared


def _record(name, entry, payload):
    if (
        not name
        or not isinstance(entry, dict)
        or entry.keys() != {"dtype", "shape", "data_offsets"}
    ):
        raise ValueError(f"Invalid Safetensors record for {name!r}")
    dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError(f"Unsupported Safetensors dtype for {name!r}")
    if (
        not isinstance(shape, list)
        or len(shape) > 64
        or any(
            type(dimension) is not int or not 0 <= dimension < 1 << 63
            for dimension in shape
        )
    ):
        raise ValueError(f"Invalid Safetensors shape for {name!r}")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or any(type(offset) is not int for offset in offsets)
    ):
        raise ValueError(f"Invalid Safetensors data offsets for {name!r}")
    start, stop = offsets
    dtype, item_bytes = _DTYPES[dtype]
    if not 0 <= start <= stop <= payload or stop - start != prod(shape) * item_bytes:
        raise ValueError(
            f"Safetensors offsets or byte size disagree with the shape of {name!r}"
        )
    return _Tensor(name, dtype, item_bytes, tuple(shape), start, stop)


def _read_header(directory, filename, header_budget, tensor_budget):
    with _LocalFile(directory, filename).open("rb") as stream:
        revision = _revision(stream)
        prefix = stream.read(_LENGTH.size)
        if len(prefix) != _LENGTH.size:
            raise ValueError(f"Truncated Safetensors header in {filename!r}")
        width = _LENGTH.unpack(prefix)[0]
        data_offset = _LENGTH.size + width
        payload = revision[2] - data_offset
        if not 2 <= width <= header_budget or payload < 0:
            raise ValueError(f"Invalid or oversized Safetensors header in {filename!r}")
        if payload > tensor_budget:
            raise ValueError("Safetensors tensor payload exceeds its byte limit")
        encoded = stream.read(width)
        if len(encoded) != width or encoded[:1] != b"{":
            raise ValueError(f"Invalid Safetensors header in {filename!r}")
        try:
            data = json.loads(
                encoded.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_bad_constant,
            )
        except (ValueError, RecursionError) as error:
            raise ValueError(
                f"Invalid Safetensors header in {filename!r}: {error}"
            ) from error
    metadata = data.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(
        not isinstance(value, str) for value in metadata.values()
    ):
        raise ValueError(f"Invalid Safetensors metadata in {filename!r}")
    tensors = sorted(
        (_record(name, record, payload) for name, record in data.items()),
        key=lambda tensor: (tensor.start, tensor.stop),
    )
    offset = 0
    for tensor in tensors:
        if tensor.start != offset:
            raise ValueError(
                f"Safetensors payload contains a gap or overlap in {filename!r}"
            )
        offset = tensor.stop
    if offset != payload:
        raise ValueError(
            f"Safetensors payload has unexpected trailing bytes in {filename!r}"
        )
    header_state = None
    if "/" in filename:
        header_state = hashlib.sha256(prefix)
        header_state.update(encoded)
    shard = _Shard(filename, revision, data_offset, tuple(tensors), header_state)
    return shard, width, payload


def _inventory(directory, maximum):
    groups, declared = _index(directory, maximum)
    shards, records = [], {}
    header_budget, tensor_budget = _HEADER_LIMIT, maximum
    for filename, expected in groups.items():
        shard, header_size, payload = _read_header(
            directory, filename, header_budget, tensor_budget
        )
        names = {tensor.name for tensor in shard.tensors}
        if expected is not None and names != expected:
            raise ValueError(
                f"Safetensors shard {filename!r} keys do not match its index"
            )
        if names & records.keys():
            raise ValueError(f"Duplicate Safetensors tensor key in shard {filename!r}")
        header_budget -= header_size
        tensor_budget -= payload
        records.update((tensor.name, tensor) for tensor in shard.tensors)
        shards.append(shard)
    if declared is not None and declared != maximum - tensor_budget:
        raise ValueError("Safetensors index total_size disagrees with its shards")
    return shards, records


def _check_config_values(data):
    pending = [data]
    while pending:
        value = pending.pop()
        if isinstance(value, float) and not isfinite(value):
            raise ValueError("Stock model configuration contains a non-finite value")
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


def _source(directory, tensor_limit):
    """Read config, index and shard headers before constructing any decoder."""
    config_data = _json_file(
        _LocalFile(directory, "config.json"), _CONFIG_LIMIT, "model configuration"
    )
    _check_config_values(config_data)
    # Config constructors may normalize nested dictionaries in-place.
    try:
        config_sha256 = hashlib.sha256(_metadata(config_data)).hexdigest()
    except RecursionError as error:
        raise ValueError("Stock configuration exceeds the JSON depth limit") from error
    constructor, config = _stock_config(config_data)
    shards, records = _inventory(directory, tensor_limit)
    layers = _positive_integer(config.num_hidden_layers, "Model layer count")
    if layers > len(records):
        raise ValueError(
            "Safetensors tensor inventory cannot cover the configured model layers"
        )
    return _StockSource(constructor, config, config_sha256, tuple(shards), records)


def _bindings(model, records):
    state = model.state_dict(keep_vars=True)
    extra = records.keys() - state.keys()
    if extra:
        raise ValueError(f"Unexpected Safetensors tensor key {min(extra)!r}")
    aliases, counts = {}, Counter()
    for name, record in records.items():
        target = state[name]
        if tuple(target.shape) != record.shape or not target.is_contiguous():
            raise ValueError(
                f"Safetensors shape or layout does not match model tensor {name!r}"
            )
        if target.dtype != record.dtype and record.dtype not in _FLOAT_WIDENING.get(
            target.dtype, ()
        ):
            raise ValueError(f"Safetensors dtype does not match model tensor {name!r}")
        identifier = id(target)
        if aliases.setdefault(identifier, record.dtype) != record.dtype:
            raise ValueError(
                f"Conflicting Safetensors dtypes for tied model tensor {name!r}"
            )
        counts[identifier] += 1
    missing = next(
        (name for name, target in state.items() if id(target) not in counts), None
    )
    if missing is not None:
        raise ValueError(f"Missing Safetensors tensor for model key {missing!r}")
    return state, counts


def _stream_tensor(stream, tensor, target, scratch, checksum, *, layer_digest=None):
    digest = hashlib.sha256() if checksum else None
    received = 0
    remaining = tensor.stop - tensor.start
    while remaining:
        chunk = scratch[: min(remaining, len(scratch))]
        width = len(chunk)
        if stream.readinto(chunk) != width:
            raise ValueError(f"Truncated Safetensors tensor {tensor.name!r}")
        if digest is not None:
            digest.update(chunk)
        if sys.byteorder != "little" and tensor.item_bytes > 1:
            np.frombuffer(chunk, dtype=f"u{tensor.item_bytes}").byteswap(inplace=True)
        values = torch.frombuffer(chunk, dtype=tensor.dtype)
        if values.is_floating_point() and not bool(torch.isfinite(values).all()):
            raise ValueError(
                f"Safetensors tensor {tensor.name!r} contains non-finite values"
            )
        if (
            tensor.dtype == torch.bool
            and int(torch.frombuffer(chunk, dtype=torch.uint8).max()) > 1
        ):
            raise ValueError(f"Invalid Safetensors Boolean value in {tensor.name!r}")
        end = received + values.numel()
        if layer_digest is not None:
            _digest_tile(layer_digest, values)
        if target is not None:
            target[received:end].copy_(values)
        received = end
        remaining -= width
    return digest.digest() if digest is not None else None


def _tensor_entries(source, state, loaded=None):
    """List logical bindings independent of shard layout and alias repetition."""
    groups = defaultdict(list)
    for name, tensor in state.items():
        groups[id(tensor)].append(name)
    entries = []
    for identifier, names in groups.items():
        # _bindings ensures at least one record and a common dtype and
        # shape. Duplicate values are checked in the optional streaming pass.
        record = next(source.records[name] for name in names if name in source.records)
        entry = {
            "names": sorted(names),
            "dtype": _NAMES[record.dtype],
            "shape": list(record.shape),
        }
        if loaded is not None:
            entry["sha256"] = loaded[identifier].hex()
        entries.append(entry)
    return sorted(entries, key=lambda entry: entry["names"])


STOCK_SOURCE_SCHEMA = "slatequant-stock-source/1"


def _model_fingerprint(source, entries):
    manifest = {
        "schema": STOCK_SOURCE_SCHEMA,
        "config_sha256": source.config_sha256,
        "tensors": entries,
    }
    return hashlib.sha256(_metadata(manifest)).hexdigest()


def _check_model_pin(expected):
    if expected is not None and not _valid_hash(expected):
        raise ValueError("Expected a lowercase stock model SHA-256")


def _weight_passes(shards, state, deferred):
    """Visit all selected weights before their biases, reading each record once."""
    if not deferred:
        for shard in shards:
            yield shard, shard.tensors
        return
    for late in (False, True):
        for shard in shards:
            records = [
                tensor
                for tensor in shard.tensors
                if (id(state[tensor.name]) in deferred) == late
            ]
            if records:
                yield shard, records


class _GenerationReader:
    """Cover raw bytes in file order, including bias ranges deferred by profiles."""

    def __init__(self, stream, shard, scratch):
        self._stream = stream
        self._scratch = scratch
        self._digest = shard.header_state.copy()
        self._offset = stream.seek(shard.data_offset)

    def readinto(self, buffer):
        size = self._stream.readinto(buffer)
        self._digest.update(buffer[:size])
        self._offset += size
        return size

    def seek(self, position):
        if position < self._offset:
            raise ValueError("Generation records must be processed in file order")
        while self._offset < position:
            if not self.readinto(self._scratch[: position - self._offset]):
                raise ValueError("Truncated Safetensors generation shard")

    def finish(self, size):
        self.seek(size)
        return self._digest.digest()


def _check_generation(digests):
    if digests:
        aggregate = hashlib.sha256()
        for name in sorted(digests):
            aggregate.update(digests[name])
        folder = next(iter(digests)).partition("/")[0]
        if folder != f"model-shards-{aggregate.hexdigest()}":
            raise ValueError(
                "Safetensors generation SHA-256 does not match the shard files"
            )


def _load_weights(
    directory,
    source,
    state,
    counts,
    *,
    fingerprint=False,
    expected=None,
    profile_checks=None,
):
    """Stream each record once. Meta destinations receive validation only."""
    loaded = {}
    checks = {}
    updates = {}
    deferred = set()
    for name, (layer, pin) in (profile_checks or {}).items():
        digest = hashlib.sha256()
        checks[name] = (digest, pin)
        updates[id(layer.weight)] = digest
        if layer.bias is not None:
            updates[id(layer.bias)] = digest
            deferred.add(id(layer.bias))
    shards = source.shards
    largest = max(
        tensor.stop - tensor.start for shard in shards for tensor in shard.tensors
    )
    scratch = memoryview(bytearray(min(_IO_BYTES, largest)))
    files = {}
    for shard, records in _weight_passes(shards, state, deferred):
        with _LocalFile(directory, shard.name, shard.revision).open("rb") as raw:
            stream = raw
            if shard.header_state is not None and shard.name not in files:
                stream = _GenerationReader(raw, shard, scratch)
            position = None
            for tensor in records:
                if position != tensor.start:
                    stream.seek(shard.data_offset + tensor.start)
                position = tensor.stop
                target = state[tensor.name]
                identifier = id(target)
                first = identifier not in loaded
                options = {}
                if first and identifier in updates:
                    options["layer_digest"] = updates[identifier]
                digest = _stream_tensor(
                    stream,
                    tensor,
                    target.view(-1) if first and not target.is_meta else None,
                    scratch,
                    fingerprint or expected is not None or counts[identifier] > 1,
                    **options,
                )
                if first:
                    loaded[identifier] = digest
                elif loaded[identifier] != digest:
                    raise ValueError(
                        f"Conflicting Safetensors values for tied model tensor {tensor.name!r}"
                    )
            if stream is not raw:
                files[shard.name] = stream.finish(shard.revision[2])
    _check_generation(files)
    for name, (digest, pin) in checks.items():
        if digest.hexdigest() != pin:
            raise ValueError(f"Input profile does not match projection {name!r}")
    if fingerprint or expected is not None:
        entries = _tensor_entries(source, state, loaded)
        actual = _model_fingerprint(source, entries)
        if expected is not None and actual != expected:
            raise ValueError("Stock model SHA-256 does not match the expected digest")
        return actual, entries
    return None, None


@contextmanager
def _open_stock_template(path, *, max_template_bytes, max_tensor_bytes):
    """Bind source records to an unallocated decoder under one directory handle."""
    limit = _positive_integer(max_template_bytes, "Template tensor byte limit")
    maximum = _positive_integer(max_tensor_bytes, "Checkpoint tensor byte limit")
    with _model_directory(path) as directory:
        source = _source(directory, maximum)
        with torch.inference_mode(False), torch.no_grad():
            model = _meta_template(source.constructor, source.config, limit)
            state, counts = _bindings(model, source.records)
            yield directory, source, model, state, counts


def load_stock_model(
    path,
    *,
    expected_model_sha256=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Load local Safetensors into an owned, evaluation-mode stock CPU model.

    ``max_tensor_bytes`` caps total serialized tensor data across all shards.
    The template retains its native dtype, with lossless floating-point
    widening supported for narrower checkpoint dtypes.
    Pass the digest from a verified inventory to check the entire model
    in the same pass that copies its parameters.
    """
    model, _ = _read_stock_model(
        path,
        expected_model_sha256=expected_model_sha256,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
        fingerprint=False,
    )
    return model


def load_verified_stock_model(
    path,
    *,
    expected_model_sha256=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Return an evaluation-mode CPU decoder and the digest of its source.

    Read the weights once. The digest identifies the configuration and
    serialized values before dtype conversion. Later in-memory edits to
    the returned model do not change this source identifier.
    """
    return _read_stock_model(
        path,
        expected_model_sha256=expected_model_sha256,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
        fingerprint=True,
    )


def _read_stock_model(
    path, *, expected_model_sha256, max_template_bytes, max_tensor_bytes, fingerprint
):
    _check_model_pin(expected_model_sha256)
    template_limit = _positive_integer(max_template_bytes, "Template tensor byte limit")
    tensor_limit = _positive_integer(max_tensor_bytes, "Checkpoint tensor byte limit")
    with _model_directory(path) as directory:
        source = _source(directory, tensor_limit)

        def checked_template(settings):
            template = source.constructor(settings)
            if next(template.parameters()).is_meta:
                _bindings(template, source.records)
            return template

        with torch.inference_mode(False), torch.no_grad():
            model = _build_template(checked_template, source.config, template_limit)
            state, counts = _bindings(model, source.records)
            digest, _ = _load_weights(
                directory,
                source,
                state,
                counts,
                expected=expected_model_sha256,
                fingerprint=fingerprint,
            )
    return model, digest
