"""Plan and publish bounded local Safetensors exports of dense CPU decoders."""

import json
import os
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ._shards import _MAX_SHARDS, _publish_new_directory, _shard_limit, _sync_directory
from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .generation import _configuration
from .model_calibration import _positive_integer
from .stock_import import (
    _DTYPES,
    _HEADER_LIMIT,
    _INDEX,
    _INDEX_LIMIT,
    _IO_BYTES,
    _LENGTH,
    _SINGLE,
    _inventory,
    _LocalFile,
    _model_directory,
)
from .transformers_cli import _CONFIG_LIMIT, _stock_config

_LABELS = {dtype: key for key, (dtype, _) in _DTYPES.items()}
_PREFIX = b'{"__metadata__":{"format":"pt"}'


@dataclass(frozen=True, eq=False)
class _Field:
    name: str
    dtype: str
    tensor: torch.Tensor

    @property
    def size(self):
        return self.tensor.numel() * self.tensor.element_size()

    def chunks(self):
        """Yield contiguous little-endian bytes with bounded conversion space."""
        tensor = self.tensor.detach().reshape(-1)
        step = max(1, _IO_BYTES // tensor.element_size())
        for offset in range(0, tensor.numel(), step):
            piece = tensor[offset : offset + step]
            if piece.is_floating_point() and not torch.isfinite(piece).all():
                raise ValueError(f"Non-finite values in export tensor {self.name!r}")
            raw = piece.view(torch.uint8)
            if piece.dtype == torch.bool and int(raw.max()) > 1:
                raise ValueError(
                    f"Invalid Boolean value in export tensor {self.name!r}"
                )
            view = raw.numpy()
            if sys.byteorder != "little" and tensor.element_size() > 1:
                view = view.view(np.dtype(f"u{tensor.element_size()}")).byteswap()
            yield memoryview(view).cast("B")


def _export_fields(state):
    """Emit a registered parameter once, keeping the first name for tied weights."""
    names, fields = {}, []
    for name, tensor in state.items():
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError("Invalid Safetensors export name")
        if (
            not isinstance(tensor, torch.Tensor)
            or torch.nn.parameter.is_lazy(tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.dtype not in _LABELS
            or tensor.ndim > 64
            or not tensor.is_contiguous()
            or tensor.is_neg()
        ):
            raise ValueError(
                f"Expected a materialized contiguous CPU tensor for {name!r}"
            )
        if id(tensor) not in names:
            names[id(tensor)] = name
            fields.append(_Field(name, _LABELS[tensor.dtype], tensor))
    if not fields:
        raise ValueError("Cannot export an empty model state")
    return tuple(fields)


def _json(value):
    return json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _entry(field, offset):
    description = {
        "dtype": field.dtype,
        "shape": list(field.tensor.shape),
        "data_offsets": [offset, offset + field.size],
    }
    return b"," + _json(field.name) + b":" + _json(description)


@dataclass(frozen=True)
class _Partition:
    fields: tuple[_Field, ...]
    header: bytes
    payload: int

    @property
    def size(self):
        return _LENGTH.size + len(self.header) + self.payload


def _partition(fields, max_shard_bytes, max_tensor_bytes):
    """Greedily group whole tensors under an exact on-disk file limit."""
    limit = _positive_integer(max_tensor_bytes, "Checkpoint tensor byte limit")
    if max_shard_bytes is not None:
        max_shard_bytes = _shard_limit(max_shard_bytes)
    if sum(f.size for f in fields) > limit:
        raise ValueError("Safetensors tensor payload exceeds its byte limit")
    result = []
    pending = []
    metadata = bytearray(_PREFIX)
    size = used = 0

    def finish():
        nonlocal used
        if len(result) >= _MAX_SHARDS:
            raise ValueError("Safetensors output exceeds the shard count limit")
        metadata.extend(b"}")
        metadata.extend(b" " * (-len(metadata) % 8))
        used += len(metadata)
        if used > _HEADER_LIMIT:
            raise ValueError("Safetensors output exceeds the header byte limit")
        result.append(_Partition(tuple(pending), bytes(metadata), size))

    def fits(entry, field):
        width = len(metadata) + len(entry) + 1
        padded = width + (-width % 8)
        total = _LENGTH.size + padded + size + field.size
        return max_shard_bytes is None or total <= max_shard_bytes

    for field in fields:
        entry = _entry(field, size)
        if pending and not fits(entry, field):
            finish()
            pending.clear()
            metadata = bytearray(_PREFIX)
            size = 0
            entry = _entry(field, 0)
        if not fits(entry, field):
            raise ValueError(
                f"Tensor {field.name!r} and its header exceed the shard byte limit"
            )
        if used + len(metadata) + len(entry) + 1 > _HEADER_LIMIT:
            raise ValueError("Safetensors output exceeds the header byte limit")
        metadata.extend(entry)
        size += field.size
        pending.append(field)
    if pending:
        finish()
    return tuple(result)


def _weight_files(partitions):
    """Assign stable stock file names and charge the shard index separately."""
    count = len(partitions)
    if count == 1:
        return {_SINGLE: partitions[0]}, None
    if not count:
        raise ValueError("No Safetensors output files")
    files = {
        f"model-{number:05d}-of-{count:05d}.safetensors": part
        for number, part in enumerate(partitions, start=1)
    }
    mapping = {
        field.name: filename
        for filename, part in files.items()
        for field in part.fields
    }
    total = sum(part.payload for part in partitions)
    index = _json({"metadata": {"total_size": total}, "weight_map": mapping})
    if len(index) > _INDEX_LIMIT:
        raise ValueError("Safetensors output exceeds the index byte limit")
    return files, index


@dataclass(frozen=True)
class StockFile:
    """Size and SHA-256 of one completed file, relative to its model directory."""

    name: str
    size: int
    sha256: str


def _write_file(path, chunks, expected):
    digest = sha256()
    size = 0
    with path.open("xb") as stream:
        for chunk in chunks:
            if stream.write(chunk) != len(chunk):
                raise OSError(f"Incomplete write to {path.name!r}")
            digest.update(chunk)
            size += len(chunk)
        if size != expected:
            raise ValueError(f"Output size changed while exporting {path.name!r}")
        stream.flush()
        os.fsync(stream.fileno())
    return StockFile(path.name, size, digest.hexdigest())


def _file_chunks(part):
    yield _LENGTH.pack(len(part.header))
    yield part.header
    for field in part.fields:
        yield from field.chunks()


def _write_weights(stage, partitions):
    files, index = _weight_files(partitions)
    written = [
        _write_file(stage / name, _file_chunks(part), part.size)
        for name, part in files.items()
    ]
    if index is not None:
        written.append(_write_file(stage / _INDEX, [index], len(index)))
    return tuple(written)


def _stock_description(model):
    """Retain built-in architecture fields without local paths or remote loaders."""
    original = getattr(model, "config", None)
    kind = getattr(original, "model_type", None)
    constructor, defaults = _stock_config({"model_type": kind})
    if type(model) is not constructor or type(original) is not type(defaults):
        raise ValueError("Export requires an unwrapped stock decoder and config")
    allowed = defaults.to_dict().keys() - {
        "_name_or_path",
        "tokenizer_class",
        "task_specific_params",
        "finetuning_task",
    }
    settings = {
        name: value for name, value in original.to_dict().items() if name in allowed
    }
    settings["architectures"] = [constructor.__name__]
    settings["dtype"] = "float32"
    attention = original._attn_implementation
    if attention is not None:
        settings["attn_implementation"] = attention
    data = _json(settings)
    if len(data) > _CONFIG_LIMIT:
        raise ValueError("Stock configuration exceeds its JSON byte limit")
    _, restored = _stock_config(json.loads(data))
    _configuration(restored, 4)
    return data, constructor, restored


def _checked_fields(model, constructor, config):
    """Verify that the on-disk config can reconstruct all layers and ties."""
    state = model.state_dict(keep_vars=True)
    if config.num_hidden_layers > len(state):
        raise ValueError("Decoder has fewer tensors than the configured layer count")
    with torch.device("meta"):
        expected = constructor(config)
    if {k: type(v) for k, v in model.named_modules()} != {
        k: type(v) for k, v in expected.named_modules()
    }:
        raise ValueError("Model layers do not match the stock decoder configuration")
    template = expected.state_dict(keep_vars=True)
    if state.keys() != template.keys():
        raise ValueError("Model state keys differ from the stock decoder")
    actual_names, expected_names = {}, {}
    for name, target in template.items():
        tensor = state[name]
        if (
            tensor.shape != target.shape
            or tensor.dtype != target.dtype
            or (tensor.is_floating_point() and tensor.dtype != torch.float32)
        ):
            raise ValueError(f"Expected stock shape and FP32 parameters for {name!r}")
        actual = actual_names.setdefault(id(tensor), name)
        required = expected_names.setdefault(id(target), name)
        if actual != required:
            raise ValueError(f"Model ties disagree with stock decoder at {name!r}")
    # Visit keys in template order so repeated entries keep the canonical name.
    return _export_fields({name: state[name] for name in template})


def _verify_stage(stage, files, payload):
    """Reopen staged bytes and check the reader's view before publication."""
    with _model_directory(stage) as directory:
        if set(os.listdir(directory)) != {file.name for file in files}:
            raise ValueError("Unexpected or missing files in the staged stock model")
        scratch = memoryview(bytearray(min(_IO_BYTES, max(f.size for f in files))))
        for file in files:
            digest = sha256()
            remaining = file.size
            with _LocalFile(directory, file.name).open("rb") as stream:
                while remaining > 0:
                    chunk = scratch[: min(remaining, len(scratch))]
                    if stream.readinto(chunk) != len(chunk):
                        raise ValueError(f"Truncated export file {file.name!r}")
                    digest.update(chunk)
                    remaining -= len(chunk)
                if stream.read(1) or digest.hexdigest() != file.sha256:
                    raise ValueError(f"Export integrity check failed for {file.name!r}")
        _, records = _inventory(directory, payload)
        if sum(t.stop - t.start for t in records.values()) != payload:
            raise ValueError("Unexpected total size for exported decoder weights")


@dataclass(frozen=True)
class StockExport:
    """A verified local model directory. Tensor bytes exclude all metadata."""

    model_type: str
    tensors: int
    tensor_bytes: int
    shards: int
    files: tuple[StockFile, ...]

    @property
    def file_bytes(self):
        return sum(entry.size for entry in self.files)


@torch.no_grad()
def save_stock_model(
    path,
    model,
    *,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
):
    """Publish a dense FP32 stock CPU decoder in a new local directory.

    Keep the model fixed throughout the call. The tensor budget counts tied
    parameters once. A shard cap includes the Safetensors header and padding.
    The model config and optional weight index have separate limits. No
    tokenizers or custom model code are included.
    """
    destination = Path(path)
    if os.path.lexists(destination):
        raise FileExistsError(f"Stock export path already exists: {destination}")
    if max_shard_bytes is not None:
        _shard_limit(max_shard_bytes)
    maximum = _positive_integer(max_tensor_bytes, "Checkpoint tensor byte limit")
    data, constructor, config = _stock_description(model)
    fields = _checked_fields(model, constructor, config)
    parts = _partition(fields, max_shard_bytes, maximum)
    total = sum(part.payload for part in parts)
    with TemporaryDirectory(
        dir=destination.parent, prefix=".slatequant-stock-"
    ) as folder:
        stage = Path(folder)
        files = (_write_file(stage / "config.json", [data], len(data)),)
        files += _write_weights(stage, parts)
        _verify_stage(stage, files, total)
        _sync_directory(stage)
        _publish_new_directory(stage, destination)
    return StockExport(config.model_type, len(fields), total, len(parts), files)
