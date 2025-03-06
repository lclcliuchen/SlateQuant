"""Stream a packed CPU model's registered tensors into a portable checkpoint."""

import json
import os
import struct
import sys
from dataclasses import asdict
from hashlib import sha256
from hmac import compare_digest
from math import prod

import numpy as np
import torch
from torch import nn

from .archive import (
    _ACTIVATION_BITS_SCHEMA,
    _arrays,
    _describe,
    _unique_object,
    atomic_output,
)
from .budget import _copy_model
from .model import (
    _LINEAR_KIND,
    _SOURCE_TYPES,
    _resolve_targets,
    plan_projection_bindings,
)
from .projection import PackedProjection

_MAGIC = b"QUIKMC01"
_SCHEMA = "quik-model/1"
_LENGTH = struct.Struct("<Q")
_CHECKSUM_SIZE = 32
_MANIFEST_LIMIT = 4 << 20
_CHUNK_SIZE = 1 << 20
_DEFAULT_TENSOR_LIMIT = 32 << 30
_DTYPES = {
    torch.bool: "bool",
    torch.uint8: "uint8",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
}


def _tensor_limit(size):
    if type(size) is not int or size <= 0:
        raise ValueError("Maximum checkpoint tensor bytes must be a positive integer")
    return size


def _module_groups(model):
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    groups = {}
    try:
        for path, module in model.named_modules(remove_duplicate=False):
            groups.setdefault(id(module), (module, []))[1].append(path)
    except RecursionError as error:
        raise ValueError(
            "Checkpoint model hierarchy must be finite and acyclic"
        ) from error
    return sorted(
        ((tuple(sorted(paths)), module) for module, paths in groups.values()),
        key=lambda entry: entry[0],
    )


def _topology(groups, packed=()):
    records = []
    for paths, module in groups:
        if paths[0] in packed:
            kind = getattr(module, "_source_projection_kind", _LINEAR_KIND)
            if not isinstance(kind, str) or kind not in _SOURCE_TYPES:
                raise ValueError(
                    f"Unknown checkpoint source projection kind at {paths[0]!r}"
                )
            qualified = _SOURCE_TYPES[kind]
        else:
            qualified = f"{type(module).__module__}.{type(module).__qualname__}"
        records.append({"paths": list(paths), "type": qualified})
    return records


def _check_storage(tensors):
    ranges = []
    for tensor in tensors:
        if tensor.numel():
            storage = tensor.untyped_storage()
            address = storage.data_ptr()
            ranges.append((address, address + storage.nbytes()))
    ordered = sorted(ranges)
    if any(end > next_start for (_, end), (next_start, _) in zip(ordered, ordered[1:])):
        raise ValueError("Distinct registered checkpoint tensors share storage")


def _tensor_inventory(groups, excluded):
    tensors = {}
    for paths, module in groups:
        if paths[0] in excluded:
            continue
        for kind, entries in (
            ("parameter", module._parameters),
            ("buffer", module._buffers),
        ):
            for name, tensor in entries.items():
                if tensor is None:
                    continue
                persistent = (
                    kind == "parameter"
                    or name not in module._non_persistent_buffers_set
                )
                aliases, _ = tensors.setdefault(id(tensor), ([], tensor))
                aliases.extend((path, name, kind, persistent) for path in paths)
    inventory = []
    for aliases, tensor in tensors.values():
        canonical = sorted(aliases)
        if (
            type(tensor) not in (torch.Tensor, nn.Parameter)
            or nn.parameter.is_lazy(tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.is_neg()
            or tensor.dtype not in _DTYPES
        ):
            raise ValueError(
                f"Unsupported registered tensor at {canonical[0][:2]!r}; "
                "checkpoint tensors must be materialized contiguous CPU tensors of a supported dtype"
            )
        inventory.append(
            (
                {
                    "aliases": [list(alias) for alias in canonical],
                    "dtype": _DTYPES[tensor.dtype],
                    "shape": list(tensor.shape),
                },
                tensor,
            )
        )
    _check_storage(tensor for _, tensor in inventory)
    return sorted(inventory, key=lambda entry: entry[0]["aliases"])


def _metadata(value):
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _projection_record(name, layer):
    if (
        type(layer) is not PackedProjection
        or layer._modules
        or layer._parameters
        or "forward" in vars(layer)
        or layer._forward_pre_hooks
        or layer._forward_hooks
    ):
        raise ValueError(
            f"Checkpoint projection {name!r} must be a plain, unhooked PackedProjection"
        )
    if set(layer._buffers) != {
        "codes",
        "scales",
        "residual_columns",
        "residual_weight",
        "bias",
        "masks",
    }:
        raise ValueError(f"Checkpoint projection {name!r} has unexpected buffers")
    if any(
        buffer.device.type != "cpu" or not buffer.is_contiguous()
        for buffer in layer.buffers(recurse=False)
    ):
        raise ValueError(
            f"Checkpoint projection {name!r} must use contiguous CPU buffers"
        )
    layer._validate(
        layer.codes,
        layer.scales,
        layer.residual_columns,
        layer.residual_weight,
        layer.bias,
        masks=layer.masks,
    )
    return {
        "name": name,
        "shape": asdict(layer.shape),
        "residual_count": layer.residual_columns.numel(),
        "bias": layer.bias is not None,
    }


def _packed_tensors(packed):
    for layer in packed.values():
        for field, _, _ in _arrays(
            layer.shape, layer.residual_columns.numel(), layer.bias is not None
        ):
            yield getattr(layer, field)


def _wire_size(inventory, descriptions):
    payload = sum(tensor.numel() * tensor.element_size() for _, tensor in inventory)
    return payload + sum(
        prod(shape) * dtype.itemsize
        for _, geometry, residual_count, has_bias in descriptions
        for _, dtype, shape in _arrays(geometry, residual_count, has_bias)
    )


def _projection_descriptions(records):
    return _describe({"schema": _ACTIVATION_BITS_SCHEMA, "projections": records})


def _buffer_bytes(tensor):
    return memoryview(tensor.detach().view(-1).view(torch.uint8).numpy())


def _little_endian(view, width):
    if sys.byteorder == "little" or width == 1:
        return view
    lanes = np.frombuffer(view, dtype=np.uint8).reshape(-1, width)
    return lanes[:, ::-1].copy()


def _write_tensor(stream, tensor, digest):
    source = _buffer_bytes(tensor)
    width = tensor.element_size()
    for start in range(0, len(source), _CHUNK_SIZE):
        block = _little_endian(source[start : start + _CHUNK_SIZE], width)
        stream.write(block)
        digest.update(block)


def _read_tensor(stream, tensor, digest):
    target = _buffer_bytes(tensor)
    width = tensor.element_size()
    for start in range(0, len(target), _CHUNK_SIZE):
        block = target[start : start + _CHUNK_SIZE]
        if stream.readinto(block) != len(block):
            raise ValueError("Truncated checkpoint tensor payload")
        digest.update(block)
        if sys.byteorder != "little" and width > 1:
            block[:] = memoryview(_little_endian(block, width)).cast("B")


def _checkpoint_layout(packed_model, maximum):
    groups = _module_groups(packed_model)
    packed = {
        paths[0]: module
        for paths, module in groups
        if isinstance(module, PackedProjection)
    }
    if not packed or "" in packed:
        raise ValueError(
            "Checkpoint requires a model with a bound packed child projection"
        )
    projections = [_projection_record(name, layer) for name, layer in packed.items()]
    inventory = _tensor_inventory(groups, packed)
    _check_storage([tensor for _, tensor in inventory] + list(_packed_tensors(packed)))
    expected = _wire_size(inventory, _projection_descriptions(projections))
    if expected > maximum:
        raise ValueError("Checkpoint tensor payload exceeds the configured byte limit")
    encoded = _metadata(
        {
            "schema": _SCHEMA,
            "modules": _topology(groups, packed),
            "projections": projections,
            "tensors": [record for record, _ in inventory],
        }
    )
    if len(encoded) > _MANIFEST_LIMIT:
        raise ValueError("Checkpoint manifest exceeds the supported size")
    return packed, inventory, encoded, expected


def _model_checkpoint_bytes(packed_model):
    _, _, encoded, payload = _checkpoint_layout(packed_model, _DEFAULT_TENSOR_LIMIT)
    return len(_MAGIC) + _LENGTH.size + len(encoded) + payload + _CHECKSUM_SIZE


@torch.no_grad()
def save_model_checkpoint(
    path, packed_model, *, max_tensor_bytes=_DEFAULT_TENSOR_LIMIT
):
    """Atomically save a CPU model with one or more bound PackedProjection children."""
    packed, inventory, encoded, _ = _checkpoint_layout(
        packed_model, _tensor_limit(max_tensor_bytes)
    )
    header = _MAGIC + _LENGTH.pack(len(encoded))
    digest = sha256(header + encoded)
    with atomic_output(path) as stream:
        stream.write(header)
        stream.write(encoded)
        for _, tensor in inventory:
            _write_tensor(stream, tensor, digest)
        for tensor in _packed_tensors(packed):
            _write_tensor(stream, tensor, digest)
        stream.write(digest.digest())


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _read_manifest(stream):
    header = stream.read(len(_MAGIC) + _LENGTH.size)
    if len(header) != len(_MAGIC) + _LENGTH.size or not header.startswith(_MAGIC):
        raise ValueError("Invalid QUIK model checkpoint header")
    (length,) = _LENGTH.unpack(header[len(_MAGIC) :])
    if not 0 < length <= _MANIFEST_LIMIT:
        raise ValueError("Checkpoint manifest exceeds the supported size")
    encoded = stream.read(length)
    if len(encoded) != length:
        raise ValueError("Truncated checkpoint manifest")
    try:
        manifest = json.loads(
            encoded.decode("ascii"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid checkpoint manifest JSON") from error
    if (
        not isinstance(manifest, dict)
        or manifest.keys() != {"schema", "modules", "projections", "tensors"}
        or manifest["schema"] != _SCHEMA
    ):
        raise ValueError("Unsupported QUIK model checkpoint schema")
    return manifest, sha256(header + encoded)


def _checked_inventory(groups, manifest, excluded):
    if _topology(groups) != manifest["modules"]:
        raise ValueError(
            "Checkpoint registered module topology does not match the template"
        )
    inventory = _tensor_inventory(groups, excluded)
    try:
        actual = _metadata(manifest["tensors"])
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid checkpoint tensor schema") from error
    if _metadata([record for record, _ in inventory]) != actual:
        raise ValueError(
            "Checkpoint registered tensors or tied aliases do not match the template"
        )
    return inventory


def _check_projection_aliases(groups, records):
    canonical = {names[0] for names, _ in groups}
    if not records <= canonical - {""}:
        raise ValueError(
            "Checkpoint projections must refer to canonical registered child paths"
        )


def _load_projections(stream, descriptions, digest):
    projections = {}
    for name, geometry, residual_count, has_bias in descriptions:
        tensors = {}
        for field, dtype, shape in _arrays(geometry, residual_count, has_bias):
            actual_dtype = torch.from_numpy(
                np.empty(0, dtype=dtype.newbyteorder("="))
            ).dtype
            tensor = torch.empty(shape, dtype=actual_dtype, device="cpu")
            _read_tensor(stream, tensor, digest)
            tensors[field] = tensor
        if not residual_count:
            tensors["residual_columns"] = torch.empty(0, dtype=torch.int64)
            tensors["residual_weight"] = torch.empty(
                (geometry.outputs, 0), dtype=torch.float32
            )
        projections[name] = PackedProjection(geometry, **tensors)
    return projections


@torch.no_grad()
def load_model_checkpoint(path, template, *, max_tensor_bytes=_DEFAULT_TENSOR_LIMIT):
    """Restore a checkpoint into an isolated eval copy of a caller-owned CPU template."""
    maximum = _tensor_limit(max_tensor_bytes)
    groups = _module_groups(template)
    if any(
        tensor.device.type != "cpu" or nn.parameter.is_lazy(tensor)
        for _, module in groups
        for tensor in (
            *module.parameters(recurse=False),
            *module.buffers(recurse=False),
        )
    ):
        raise ValueError("Checkpoint requires materialized CPU template tensors")
    with open(path, "rb") as stream:
        manifest, digest = _read_manifest(stream)
        descriptions = _projection_descriptions(manifest["projections"])
        names = {name for name, _, _, _ in descriptions}
        _check_projection_aliases(groups, names)
        original = _checked_inventory(groups, manifest, names)
        payload = _wire_size(original, descriptions)
        if payload > maximum:
            raise ValueError(
                "Checkpoint tensor payload exceeds the configured byte limit"
            )
        if (
            os.fstat(stream.fileno()).st_size
            != stream.tell() + payload + _CHECKSUM_SIZE
        ):
            raise ValueError(
                "Checkpoint size does not match its declared tensor payload"
            )

        candidate = _copy_model(template, operation="Model checkpoint")
        _, targets = _resolve_targets(
            candidate, (name for name, _, _, _ in descriptions)
        )
        for (_, geometry, _, bias), (binding, _) in zip(descriptions, targets):
            if (geometry.inputs, geometry.outputs) != (
                binding.inputs,
                binding.outputs,
            ) or bias != binding.has_bias:
                raise ValueError(
                    f"Checkpoint projection shape or bias does not match {binding.name!r}"
                )
        copies = _checked_inventory(_module_groups(candidate), manifest, names)
        for _, destination in copies:
            _read_tensor(stream, destination, digest)
        projections = _load_projections(stream, descriptions, digest)
        if not compare_digest(
            stream.read(_CHECKSUM_SIZE), digest.digest()
        ) or stream.read(1):
            raise ValueError("Checkpoint checksum mismatch")
    plan_projection_bindings(candidate, projections).apply()
    return candidate
