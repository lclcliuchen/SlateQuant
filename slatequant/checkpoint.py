"""Stream a packed CPU model's registered tensors into a portable checkpoint."""

import json
import os
import struct
import sys
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from hmac import compare_digest
from math import prod
from pathlib import Path
from stat import S_ISREG

import numpy as np
import torch
from torch import nn

from ._checkpoint_schema import _check_bindings
from ._model_copy import _copy_model
from ._shards import _DEFAULT_SHARD_BYTES, _open_shards, _valid_hash, _write_shards
from .archive import (
    _ACTIVATION_BITS_SCHEMA,
    _arrays,
    _describe,
    _unique_object,
    atomic_output,
)
from .generation import _configuration
from .model import (
    _LINEAR_KIND,
    _SOURCE_TYPES,
    _binding_slots,
    _resolve_targets,
)
from .projection import PackedProjection

_MAGIC = b"SQNTMC01"
_SCHEMA = "slatequant-model/1"
_ARCHITECTURE_SCHEMA = "slatequant-model/2"
_STOCK_CLASSES = {
    "GPT2LMHeadModel": "gpt2",
    "LlamaForCausalLM": "llama",
    "OPTForCausalLM": "opt",
    "FalconForCausalLM": "falcon",
    "MistralForCausalLM": "mistral",
}
# These settings affect the forward pass even for identical parameter shapes.
_ROTARY_FIELDS = ("rope_theta", "rope_scaling", "original_max_position_embeddings")
_FAMILY_FIELDS = {
    "gpt2": (
        "activation_function",
        "layer_norm_epsilon",
        "add_cross_attention",
        "scale_attn_weights",
        "scale_attn_by_inverse_layer_idx",
        "reorder_and_upcast_attn",
    ),
    "llama": _ROTARY_FIELDS
    + (
        "hidden_act",
        "intermediate_size",
        "rms_norm_eps",
        "attention_bias",
        "mlp_bias",
    ),
    "opt": (
        "word_embed_proj_dim",
        "ffn_dim",
        "activation_function",
        "enable_bias",
        "layer_norm_elementwise_affine",
        "do_layer_norm_before",
        "_remove_final_layer_norm",
        "pad_token_id",
    ),
    "falcon": _ROTARY_FIELDS
    + (
        "alibi",
        "bias",
        "activation",
        "ffn_hidden_size",
        "layer_norm_epsilon",
        "multi_query",
        "new_decoder_architecture",
        "num_kv_heads",
        "num_ln_in_parallel_attn",
        "parallel_attn",
    ),
    "mistral": _ROTARY_FIELDS
    + (
        "hidden_act",
        "intermediate_size",
        "rms_norm_eps",
        "sliding_window",
    ),
}
_LEGACY_MISTRAL_FIELDS = frozenset(
    {
        "name",
        "max_position_embeddings",
        "sliding_window",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rope_theta",
        "rope_scaling",
        "hidden_act",
        "rms_norm_eps",
    }
)
_LENGTH = struct.Struct("<Q")
_CHECKSUM_SIZE = 32
_MANIFEST_LIMIT = 4 << 20
_CHUNK_SIZE = 1 << 20
_DEFAULT_TENSOR_LIMIT = 32 << 30
_DTYPES = {
    torch.bool: ("bool", 1),
    torch.uint8: ("uint8", 1),
    torch.int8: ("int8", 1),
    torch.int16: ("int16", 2),
    torch.int32: ("int32", 4),
    torch.int64: ("int64", 8),
    torch.float16: ("float16", 2),
    torch.bfloat16: ("bfloat16", 2),
    torch.float32: ("float32", 4),
    torch.float64: ("float64", 8),
}
_DTYPE_BYTES = {name: size for name, size in _DTYPES.values()}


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


def _tensor_inventory(groups, excluded, *, metadata_only=False):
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
            or tensor.device.type != ("meta" if metadata_only else "cpu")
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.is_neg()
            or tensor.dtype not in _DTYPES
        ):
            requirement = (
                "contiguous meta" if metadata_only else "materialized contiguous CPU"
            )
            raise ValueError(
                f"Unsupported registered tensor at {canonical[0][:2]!r}; "
                f"checkpoint tensors must be {requirement} tensors of a supported dtype"
            )
        inventory.append(
            (
                {
                    "aliases": [list(alias) for alias in canonical],
                    "dtype": _DTYPES[tensor.dtype][0],
                    "shape": list(tensor.shape),
                },
                tensor,
            )
        )
    if not metadata_only:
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


def _model_architecture(model):
    """Describe supported stock models without importing optional dependencies."""
    cls = type(model)
    family = _STOCK_CLASSES.get(cls.__name__)
    if family is None:
        return None
    provider = sys.modules.get(f"transformers.models.{family}.modeling_{family}")
    if provider is None or vars(provider).get(cls.__name__) is not cls:
        return None
    config = model.config
    if config.model_type != family:
        raise ValueError("Stock model class and configuration disagree")
    geometry = _configuration(config, 4)
    architecture = {
        "name": family,
        "max_position_embeddings": geometry.context,
        "vocab_size": geometry.vocabulary,
        "num_hidden_layers": geometry.layers,
        "hidden_size": config.hidden_size,
        "tie_word_embeddings": config.tie_word_embeddings,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": geometry.key_heads,
        "head_dim": geometry.head_width,
        **{key: getattr(config, key, None) for key in _FAMILY_FIELDS[family]},
    }
    if family == "gpt2":
        architecture["n_inner"] = (
            config.n_inner if config.n_inner is not None else 4 * config.hidden_size
        )
    return architecture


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
    return _projection_metadata(
        name, layer.shape, layer.residual_columns.numel(), layer.bias is not None
    )


def _projection_metadata(name, shape, residual_count, has_bias):
    return {
        "name": name,
        "shape": asdict(shape),
        "residual_count": residual_count,
        "bias": has_bias,
    }


def _packed_tensors(packed):
    for layer in packed.values():
        for field, _, _ in _arrays(
            layer.shape, layer.residual_columns.numel(), layer.bias is not None
        ):
            yield getattr(layer, field)


def _wire_size(records, descriptions):
    if not isinstance(records, list):
        raise ValueError("Invalid checkpoint tensor schema")
    payload = 0
    for record in records:
        if not isinstance(record, dict) or set(record) != {"aliases", "dtype", "shape"}:
            raise ValueError("Invalid checkpoint tensor schema")
        dtype, shape = record["dtype"], record["shape"]
        if (
            not isinstance(dtype, str)
            or dtype not in _DTYPE_BYTES
            or not isinstance(shape, list)
            or any(type(dimension) is not int or dimension < 0 for dimension in shape)
        ):
            raise ValueError("Invalid checkpoint tensor dtype or shape schema")
        payload += prod(shape) * _DTYPE_BYTES[dtype]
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


def _checkpoint_manifest(model, modules, projections, tensors):
    """Encode the complete structural declaration with canonical JSON spacing."""
    manifest = {
        "schema": _SCHEMA,
        "modules": modules,
        "projections": projections,
        "tensors": tensors,
    }
    architecture = _model_architecture(model)
    if architecture is not None:
        _validate_architecture(architecture)
        manifest["schema"] = _ARCHITECTURE_SCHEMA
        manifest["architecture"] = architecture
    return _metadata(manifest)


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
    records = [record for record, _ in inventory]
    expected = _wire_size(records, _projection_descriptions(projections))
    if expected > maximum:
        raise ValueError("Checkpoint tensor payload exceeds the configured byte limit")
    encoded = _checkpoint_manifest(
        packed_model, _topology(groups, packed), projections, records
    )
    if len(encoded) > _MANIFEST_LIMIT:
        raise ValueError("Checkpoint manifest exceeds the supported size")
    return packed, inventory, encoded, expected


def _model_checkpoint_bytes(packed_model, *, max_tensor_bytes=_DEFAULT_TENSOR_LIMIT):
    _, _, encoded, payload = _checkpoint_layout(
        packed_model, _tensor_limit(max_tensor_bytes)
    )
    return _checkpoint_size(encoded, payload)


def _checkpoint_size(encoded, payload):
    return len(_MAGIC) + _LENGTH.size + len(encoded) + payload + _CHECKSUM_SIZE


def _write_checkpoint(stream, packed, inventory, encoded, _payload):
    header = _MAGIC + _LENGTH.pack(len(encoded))
    digest = sha256(header + encoded)
    stream.write(header)
    stream.write(encoded)
    for _, tensor in inventory:
        _write_tensor(stream, tensor, digest)
    for tensor in _packed_tensors(packed):
        _write_tensor(stream, tensor, digest)
    footer = digest.digest()
    stream.write(footer)
    digest.update(footer)
    return digest.hexdigest()


@torch.no_grad()
def save_model_checkpoint(
    path, packed_model, *, max_tensor_bytes=_DEFAULT_TENSOR_LIMIT, overwrite=True
):
    """Save a CPU model atomically and return the full file SHA-256.

    The digest includes the internal checksum. Set overwrite=False to
    require a new file. No second read of the destination is needed.
    """
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a Boolean")
    layout = _checkpoint_layout(packed_model, _tensor_limit(max_tensor_bytes))
    with atomic_output(path, overwrite=overwrite) as stream:
        return _write_checkpoint(stream, *layout)


@torch.no_grad()
def save_sharded_model_checkpoint(
    path,
    packed_model,
    *,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=_DEFAULT_SHARD_BYTES,
):
    """Publish a shard directory and return the full logical checkpoint SHA-256.

    Part sizes and the index encoding do not affect the digest. It is the
    same value as a single-file save of the same model.
    """
    layout = _checkpoint_layout(packed_model, _tensor_limit(max_tensor_bytes))
    return _write_shards(
        path,
        _checkpoint_size(*layout[2:]),
        max_shard_bytes,
        lambda stream: _write_checkpoint(stream, *layout),
    )


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _validate_architecture(data):
    """Check the stock signature without importing a Transformers model."""
    family = data.get("name") if isinstance(data, dict) else None
    if not isinstance(family, str) or family not in _FAMILY_FIELDS:
        raise ValueError("Invalid checkpoint architecture metadata family")
    dimensions = {
        "max_position_embeddings",
        "vocab_size",
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    }
    fields = dimensions | {"name", "tie_word_embeddings"} | set(_FAMILY_FIELDS[family])
    if family == "gpt2":
        fields.add("n_inner")
    if family == "mistral" and data.keys() == _LEGACY_MISTRAL_FIELDS:
        dimensions.intersection_update(data)
    elif data.keys() != fields or type(data["tie_word_embeddings"]) is not bool:
        raise ValueError("Invalid checkpoint architecture metadata fields")
    if any(type(data[key]) is not int or data[key] < 1 for key in dimensions):
        raise ValueError("Invalid checkpoint architecture metadata dimensions")
    try:
        _metadata(data)
    except (ValueError, RecursionError) as error:
        raise ValueError("Invalid checkpoint architecture metadata") from error


def _read_manifest(stream):
    header = stream.read(len(_MAGIC) + _LENGTH.size)
    if len(header) != len(_MAGIC) + _LENGTH.size or not header.startswith(_MAGIC):
        raise ValueError("Invalid SlateQuant model checkpoint header")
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
    schema = manifest.get("schema") if isinstance(manifest, dict) else None
    expected = {"schema", "modules", "projections", "tensors"}
    if schema == _ARCHITECTURE_SCHEMA:
        _validate_architecture(manifest.get("architecture"))
        expected.add("architecture")
    if schema not in (_SCHEMA, _ARCHITECTURE_SCHEMA) or manifest.keys() != expected:
        raise ValueError("Unsupported SlateQuant model checkpoint schema")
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


def _read_projections(stream, descriptions, digest):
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
        yield name, PackedProjection(geometry, **tensors)


def _open_local(name, flags):
    return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))


@contextmanager
def _checkpoint_file(path):
    """Read a sized local file without waiting for a pipe writer."""
    with open(path, "rb", opener=_open_local) as stream:
        info = os.fstat(stream.fileno())
        if not S_ISREG(info.st_mode):
            raise ValueError("Checkpoint input must be a regular file")
        yield stream, info.st_size


@contextmanager
def _open_checkpoint(path, max_shard_bytes=None):
    if Path(path).is_dir():
        with _open_shards(path, max_shard_bytes) as (stream, _):
            yield stream, stream.index["checkpoint_bytes"]
    else:
        with _checkpoint_file(path) as source:
            yield source


def _checked_checkpoint_manifest(stream, size, maximum):
    manifest, digest = _read_manifest(stream)
    descriptions = _projection_descriptions(manifest["projections"])
    payload = size - stream.tell() - _CHECKSUM_SIZE
    if payload <= 0:
        raise ValueError("Checkpoint size does not match its declared tensor payload")
    if payload > maximum:
        raise ValueError("Checkpoint tensor payload exceeds the configured byte limit")
    if _wire_size(manifest["tensors"], descriptions) != payload:
        raise ValueError("Checkpoint size does not match its declared tensor payload")
    _check_bindings(manifest, {name for name, *_ in descriptions})
    return manifest, descriptions, digest


def _finish_checkpoint(stream, digest):
    """Validate the internal footer and account for it in the external digest."""
    footer = stream.read(_CHECKSUM_SIZE)
    if not compare_digest(footer, digest.digest()) or stream.read(1):
        raise ValueError("Checkpoint checksum mismatch")
    digest.update(footer)
    return footer, digest.hexdigest()


def _restore_model(stream, manifest, descriptions, digest, template, *, owned):
    if manifest["schema"] == _ARCHITECTURE_SCHEMA:
        architecture = _model_architecture(template)
        # Early v2 archives recorded exactly ten Mistral fields. Never treat
        # arbitrary subsets of the current signature as a legacy archive.
        if (
            architecture is not None
            and architecture["name"] == "mistral"
            and manifest["architecture"].keys() == _LEGACY_MISTRAL_FIELDS
        ):
            architecture = {k: architecture[k] for k in _LEGACY_MISTRAL_FIELDS}
        stored = _metadata(manifest["architecture"])
        if architecture is None or _metadata(architecture) != stored:
            raise ValueError(
                "Checkpoint architecture metadata does not match the template"
            )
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
    names = {name for name, _, _, _ in descriptions}
    _check_projection_aliases(groups, names)
    inventory = _checked_inventory(groups, manifest, names)

    candidate = (
        template.eval()
        if owned
        else _copy_model(template, operation="Model checkpoint")
    )
    paths, targets = _resolve_targets(
        candidate, (name for name, _, _, _ in descriptions)
    )
    slots = {}
    for (_, geometry, _, bias), (binding, layer) in zip(
        descriptions, targets, strict=True
    ):
        if (geometry.inputs, geometry.outputs) != (
            binding.inputs,
            binding.outputs,
        ) or bias != binding.has_bias:
            raise ValueError(
                f"Checkpoint projection shape or bias does not match {binding.name!r}"
            )
        slots[binding.name] = binding.source_kind, _binding_slots(paths, binding, layer)
    del groups, paths, targets, layer
    if not owned:
        inventory = _checked_inventory(_module_groups(candidate), manifest, names)
    for _, destination in inventory:
        _read_tensor(stream, destination, digest)
    for name, projection in _read_projections(stream, descriptions, digest):
        kind, replacements = slots[name]
        projection._source_projection_kind = kind
        projection.eval()
        for owner, child in replacements:
            owner._modules[child] = projection
    _, identity = _finish_checkpoint(stream, digest)
    return candidate, identity


def _check_checkpoint_pin(expected, actual=None):
    if expected is not None:
        if not _valid_hash(expected):
            raise ValueError("Expected a lowercase checkpoint SHA-256")
        if actual is not None and not compare_digest(actual, expected):
            raise ValueError("Checkpoint SHA-256 does not match the expected digest")


@torch.no_grad()
def _load_checkpoint(
    path, template_or_factory, maximum, max_shard_bytes, *, owned, expected
):
    _check_checkpoint_pin(expected)
    with _open_checkpoint(path, max_shard_bytes) as (stream, size):
        manifest, descriptions, digest = _checked_checkpoint_manifest(
            stream, size, maximum
        )
        template = template_or_factory() if owned else template_or_factory
        candidate, actual = _restore_model(
            stream, manifest, descriptions, digest, template, owned=owned
        )
        _check_checkpoint_pin(expected, actual)
        return candidate, actual


def load_model_checkpoint(
    path,
    template,
    *,
    expected_checkpoint_sha256=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
):
    """Restore a private CPU model, optionally requiring a trusted full digest."""
    candidate, _ = load_verified_model_checkpoint(
        path,
        template,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        max_tensor_bytes=max_tensor_bytes,
        max_shard_bytes=max_shard_bytes,
    )
    return candidate


def load_verified_model_checkpoint(
    path,
    template,
    *,
    expected_checkpoint_sha256=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
):
    """Return a restored private model and the full checkpoint SHA-256.

    The digest covers the bytes used to restore the model, including the
    footer. Shard boundaries and index formatting do not enter the digest.
    Supply expected_checkpoint_sha256 from a trusted publication to reject
    a different checkpoint even if its internal checksum is valid.
    """
    return _load_checkpoint(
        path,
        template,
        _tensor_limit(max_tensor_bytes),
        max_shard_bytes,
        owned=False,
        expected=expected_checkpoint_sha256,
    )


def _load_owned_model_checkpoint(
    path, factory, *, max_tensor_bytes, max_shard_bytes, expected_checkpoint_sha256=None
):
    """Restore into a fresh template and return the model and checkpoint digest."""
    return _load_checkpoint(
        path,
        factory,
        _tensor_limit(max_tensor_bytes),
        max_shard_bytes,
        owned=True,
        expected=expected_checkpoint_sha256,
    )


def shard_model_checkpoint(
    source,
    destination,
    *,
    expected_checkpoint_sha256=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=_DEFAULT_SHARD_BYTES,
):
    """Stream a canonical checkpoint to shards and return the source file SHA-256.

    A supplied digest must match before the new directory becomes visible.
    """
    _check_checkpoint_pin(expected_checkpoint_sha256)
    maximum = _tensor_limit(max_tensor_bytes)
    with _checkpoint_file(source) as (original, size):
        _, _, checked_digest = _checked_checkpoint_manifest(original, size, maximum)
        prefix_size = original.tell()
        original.seek(0)
        prefix = original.read(prefix_size)
        if not compare_digest(sha256(prefix).digest(), checked_digest.digest()):
            raise ValueError("Checkpoint manifest changed during conversion")

        def copy_verified(output):
            output.write(prefix)
            digest = checked_digest.copy()
            remaining = size - prefix_size - _CHECKSUM_SIZE
            buffer = bytearray(_CHUNK_SIZE)
            while remaining:
                block = memoryview(buffer)[: min(remaining, len(buffer))]
                if original.readinto(block) != len(block):
                    raise ValueError("Truncated original checkpoint payload")
                output.write(block)
                digest.update(block)
                remaining -= len(block)
            footer, identity = _finish_checkpoint(original, digest)
            _check_checkpoint_pin(expected_checkpoint_sha256, identity)
            output.write(footer)

        return _write_shards(destination, size, max_shard_bytes, copy_verified)
