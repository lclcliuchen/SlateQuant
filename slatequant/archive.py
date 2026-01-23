"""Atomic storage for packed CPU projections using JSON and little-endian arrays."""

import json
import math
import os
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

from .projection import PackedProjection, ProjectionShape

_DENSE_SCHEMA = "slatequant-packed/2"
_SPARSE_SCHEMA = "slatequant-packed/3"
_AFFINE_SCHEMA = "slatequant-packed/4"
_MIN_OFFSET_SCHEMA = "slatequant-packed/5"
_ACTIVATION_BITS_SCHEMA = "slatequant-packed/6"
_MANIFEST_LIMIT = 1 << 20
_DENSE_SHAPE_KEYS = {"inputs", "outputs", "bits", "group_size"}


@contextmanager
def atomic_output(path, *, overwrite=True):
    target = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w+b", dir=target.parent, prefix=".slatequant-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            # A concurrent publisher can win after an existence check. Link
            # the already flushed inode without ever replacing their output.
            os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _arrays(geometry, residual_count, has_bias):
    yield "codes", np.dtype("u1"), geometry.code_shape
    yield "scales", np.dtype("<f4"), (geometry.outputs, geometry.groups)
    if geometry.sparsity == "2:4":
        yield "masks", np.dtype("u1"), geometry.mask_shape
    if residual_count:
        yield "residual_columns", np.dtype("<i8"), (residual_count,)
        yield "residual_weight", np.dtype("<f4"), (geometry.outputs, residual_count)
    if has_bias:
        yield "bias", np.dtype("<f4"), (geometry.outputs,)


def _payload_name(index, field):
    return f"projections/{index}/{field}.bin"


def save_bundle(path, projections):
    """Save a nonempty mapping of names to PackedProjection operators."""
    if not isinstance(projections, Mapping) or not projections:
        raise ValueError("A bundle requires a nonempty mapping of named projections")
    entries = tuple(projections.items())
    manifest = []
    for name, layer in entries:
        if not isinstance(name, str) or not name:
            raise ValueError("Projection names must be nonempty strings")
        if not isinstance(layer, PackedProjection):
            raise TypeError("Every bundle entry must be a PackedProjection")
        layer._validate(
            layer.codes,
            layer.scales,
            layer.residual_columns,
            layer.residual_weight,
            layer.bias,
            masks=layer.masks,
        )
        manifest.append(
            {
                "name": name,
                "shape": asdict(layer.shape),
                "residual_count": layer.residual_columns.numel(),
                "bias": layer.bias is not None,
            }
        )
    modes = {entry["shape"]["activation_mode"] for entry in manifest}
    if any(
        layer.shape.activation_bits != layer.shape._default_activation_bits
        for _, layer in entries
    ):
        schema = _ACTIVATION_BITS_SCHEMA
    elif "min-offset" in modes:
        schema = _MIN_OFFSET_SCHEMA
    elif "affine" in modes:
        schema = _AFFINE_SCHEMA
    elif any(entry["shape"]["sparsity"] == "2:4" for entry in manifest):
        schema = _SPARSE_SCHEMA
    else:
        schema = _DENSE_SCHEMA
    for entry in manifest:
        if schema != _ACTIVATION_BITS_SCHEMA:
            del entry["shape"]["activation_bits"]
        if schema not in (_MIN_OFFSET_SCHEMA, _ACTIVATION_BITS_SCHEMA):
            del entry["shape"]["activation_dtype"]
        if schema in (_DENSE_SCHEMA, _SPARSE_SCHEMA):
            del entry["shape"]["activation_mode"]
        if schema == _DENSE_SCHEMA:
            del entry["shape"]["sparsity"]
    metadata = json.dumps(
        {"schema": schema, "projections": manifest}, ensure_ascii=True
    ).encode("ascii")
    if len(metadata) > _MANIFEST_LIMIT:
        raise ValueError("Bundle manifest exceeds the supported size")

    with (
        atomic_output(path) as stream,
        ZipFile(stream, mode="w", compression=ZIP_STORED) as storage,
    ):
        storage.writestr("manifest.json", metadata)
        for index, (_, layer) in enumerate(entries):
            for field, dtype, _ in _arrays(
                layer.shape, layer.residual_columns.numel(), layer.bias is not None
            ):
                tensor = getattr(layer, field).contiguous().resolve_neg()
                array = tensor.numpy().astype(dtype, copy=False)
                storage.writestr(
                    _payload_name(index, field), memoryview(array).cast("B")
                )


def _read_array(storage, entry, dtype, shape):
    if storage.getinfo(entry).file_size != math.prod(shape) * dtype.itemsize:
        raise ValueError(f"Invalid size for packed tensor {entry}")
    array = np.frombuffer(storage.read(entry), dtype=dtype).reshape(shape)
    return torch.from_numpy(array.astype(dtype.newbyteorder("="), copy=True))


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON contains duplicate object keys")
    return result


def _describe(manifest):
    schemas = (
        _DENSE_SCHEMA,
        _SPARSE_SCHEMA,
        _AFFINE_SCHEMA,
        _MIN_OFFSET_SCHEMA,
        _ACTIVATION_BITS_SCHEMA,
    )
    if not isinstance(manifest, dict) or manifest.get("schema") not in schemas:
        raise ValueError("Unsupported SlateQuant bundle schema")
    shape_keys = _DENSE_SHAPE_KEYS
    schema = manifest["schema"]
    if schema != _DENSE_SCHEMA:
        shape_keys = shape_keys | {"sparsity"}
    if schema in (_AFFINE_SCHEMA, _MIN_OFFSET_SCHEMA, _ACTIVATION_BITS_SCHEMA):
        shape_keys = shape_keys | {"activation_mode"}
    if schema in (_MIN_OFFSET_SCHEMA, _ACTIVATION_BITS_SCHEMA):
        shape_keys = shape_keys | {"activation_dtype"}
    if schema == _ACTIVATION_BITS_SCHEMA:
        shape_keys = shape_keys | {"activation_bits"}
    layers = manifest.get("projections")
    if not isinstance(layers, list) or not layers:
        raise ValueError("Bundle manifest contains no projections")
    names = set()
    descriptions = []
    for layer in layers:
        if not isinstance(layer, dict) or set(layer) != {
            "name",
            "shape",
            "residual_count",
            "bias",
        }:
            raise ValueError("Invalid packed projection record")
        name = layer["name"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Bundle projection names must be nonempty and unique")
        names.add(name)
        dimensions = layer["shape"]
        if not isinstance(dimensions, dict) or set(dimensions) != shape_keys:
            raise ValueError(f"Invalid shape record for projection {name!r}")
        if dimensions.get("activation_mode") == "min-offset" and (
            schema not in (_MIN_OFFSET_SCHEMA, _ACTIVATION_BITS_SCHEMA)
            or dimensions["activation_dtype"] is None
        ):
            raise ValueError(
                "Min-offset bundles require schema 5 or 6 and an activation dtype"
            )
        if schema == _ACTIVATION_BITS_SCHEMA and dimensions["activation_bits"] is None:
            raise ValueError("Activation precision must be explicit in schema 6")
        geometry = ProjectionShape(**dimensions)
        residual_count, has_bias = layer["residual_count"], layer["bias"]
        if (
            type(residual_count) is not int
            or not 0 <= residual_count <= geometry.inputs
            or type(has_bias) is not bool
        ):
            raise ValueError(f"Invalid residual or bias record for projection {name!r}")
        descriptions.append((name, geometry, residual_count, has_bias))
    return descriptions


def load_bundle(path):
    """Load a named projection bundle without executing or deserializing Python objects."""
    with ZipFile(path, mode="r") as storage:
        entries = storage.namelist()
        if len(set(entries)) != len(entries) or "manifest.json" not in entries:
            raise ValueError("Bundle must contain a unique manifest and tensor entries")
        if storage.getinfo("manifest.json").file_size > _MANIFEST_LIMIT:
            raise ValueError("Bundle manifest exceeds the supported size")
        manifest = json.loads(
            storage.read("manifest.json"), object_pairs_hook=_unique_object
        )
        descriptions = _describe(manifest)
        expected = {"manifest.json"}
        for index, (_, geometry, residual_count, has_bias) in enumerate(descriptions):
            expected.update(
                _payload_name(index, field)
                for field, _, _ in _arrays(geometry, residual_count, has_bias)
            )
        if set(entries) != expected:
            raise ValueError("Bundle contents do not match its manifest")

        projections = {}
        for index, (name, geometry, residual_count, has_bias) in enumerate(
            descriptions
        ):
            tensors = {
                field: _read_array(storage, _payload_name(index, field), dtype, shape)
                for field, dtype, shape in _arrays(geometry, residual_count, has_bias)
            }
            if not residual_count:
                tensors["residual_columns"] = torch.empty(
                    0, dtype=torch.int64, device="cpu"
                )
                tensors["residual_weight"] = torch.empty(
                    (geometry.outputs, 0), dtype=torch.float32, device="cpu"
                )
            projections[name] = PackedProjection(geometry, **tensors)
        return projections
