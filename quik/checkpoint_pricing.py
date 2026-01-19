"""Price exact logical checkpoint lengths from registered layer geometry."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .checkpoint import (
    _MANIFEST_LIMIT,
    _checkpoint_manifest,
    _checkpoint_size,
    _metadata,
    _module_groups,
    _projection_metadata,
    _tensor_inventory,
    _topology,
)
from .model_calibration import _packing_spec


def _resolve_assignment(choices, allocation):
    """Read each requested option once and require exact layer coverage."""
    if not isinstance(allocation, Mapping) or allocation.keys() != choices.keys():
        raise ValueError("Allocation must select exactly one choice per layer")
    result = {}
    for name, options in choices.items():
        label = allocation[name]
        if not isinstance(label, str) or label not in options:
            raise ValueError(f"Unknown precision choice for {name!r}")
        result[name] = label
    return result


@dataclass(frozen=True)
class _Choice:
    packed: bool
    tensor_bytes: int
    entry_bytes: int


@dataclass(frozen=True)
class _CheckpointMenu:
    fixed_tensor_bytes: int
    fixed_entry_bytes: int
    fixed_records: bool
    choices: Mapping[str, Mapping[str, _Choice]]

    def measure(self, allocation):
        """Price one complete assignment including framing, metadata and checksum."""
        selected = _resolve_assignment(self.choices, allocation)
        tensors = self.fixed_tensor_bytes
        entries = self.fixed_entry_bytes
        packed = 0
        for name, options in self.choices.items():
            choice = options[selected[name]]
            packed += choice.packed
            tensors += choice.tensor_bytes
            entries += choice.entry_bytes
        # Every record was charged one separator. The first entry in each
        # nonempty array replaces an empty array and needs no separator.
        registered = self.fixed_records or packed < len(self.choices)
        manifest = entries - int(registered) - 1 if packed else None
        total = (
            tensors + manifest + _checkpoint_size(b"", 0)
            if manifest is not None
            else None
        )
        return {
            "packed_projections": packed,
            "tensor_bytes": tensors,
            "manifest_bytes": manifest,
            "checkpoint_bytes": total,
            "manifest_within_limit": manifest is not None
            and manifest <= _MANIFEST_LIMIT,
        }


def _dense_declarations(model, targets, *, metadata_only):
    """Price tensor declarations by owner, retaining aliases as a single entry."""
    modules = _module_groups(model)
    inventory = _tensor_inventory(modules, set(), metadata_only=metadata_only)
    base = len(_checkpoint_manifest(model, _topology(modules), [], []))
    owners = {
        id(tensor): binding.name
        for binding, layer in targets
        for tensor in layer.parameters(recurse=False)
    }
    dense_entries = defaultdict(int)
    fixed_payload = 0
    for record, tensor in inventory:
        name = owners.get(id(tensor))
        dense_entries[name] += len(_metadata(record)) + 1
        if name is None:
            fixed_payload += tensor.numel() * tensor.element_size()
    return base, dense_entries, fixed_payload


def _checkpoint_menu(model, groups, targets, estimate, *, metadata_only=True):
    """Charge each optional dense or packed declaration to a single projection."""
    base, dense_entries, fixed_payload = _dense_declarations(
        model, targets, metadata_only=metadata_only
    )
    if fixed_payload != estimate.fixed_model_bytes:
        raise ValueError("Precision estimate disagrees with fixed checkpoint tensors")

    choices = {}
    for binding, _ in targets:
        name = binding.name
        row = {}
        for label, option in groups[name].items():
            if option is None:
                length = dense_entries[name]
            else:
                shape, keep, _ = _packing_spec(binding, option)
                record = _projection_metadata(
                    binding.paths[0], shape, keep, binding.has_bias
                )
                length = len(_metadata(record)) + 1
            row[label] = _Choice(
                option is not None, estimate.layer_bytes[name][label], length
            )
        choices[name] = MappingProxyType(row)
    return _CheckpointMenu(
        estimate.fixed_model_bytes,
        base + dense_entries[None],
        bool(dense_entries[None]),
        MappingProxyType(choices),
    )


def _restoration_menu(model, matches, costs):
    """Price the original packed records without inferring fitting options."""
    targets = tuple((entry.binding, entry.original) for entry in matches.values())
    base, dense_entries, fixed = _dense_declarations(
        model, targets, metadata_only=False
    )
    choices = {}
    for name, entry in matches.items():
        layer = entry.packed
        record = _projection_metadata(
            name, layer.shape, layer.residual_columns.numel(), layer.bias is not None
        )
        cost = costs[name]
        choices[name] = MappingProxyType(
            {
                "packed": _Choice(
                    True, cost["packed_payload_bytes"], len(_metadata(record)) + 1
                ),
                "dense": _Choice(
                    False, cost["dense_float32_payload_bytes"], dense_entries[name]
                ),
            }
        )
    return _CheckpointMenu(
        fixed,
        base + dense_entries[None],
        bool(dense_entries[None]),
        MappingProxyType(choices),
    )
