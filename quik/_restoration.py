"""Match a packed decoder with the exact parts kept at source precision."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .checkpoint import _module_groups, _tensor_inventory, _topology
from .checkpoint_pricing import _restoration_menu
from .evaluation import _storage_report
from .model import LinearBinding, _binding_slots, _resolve_targets
from .projection import PackedProjection


@dataclass(frozen=True)
class _Replacement:
    binding: LinearBinding
    original: torch.nn.Module
    packed: PackedProjection


def _matching_projections(dense, packed):
    """Compare registered aliases and every tensor outside the packed layers."""
    source = _module_groups(dense)
    deployed = _module_groups(packed)
    layers = {
        paths[0]: child
        for paths, child in deployed
        if isinstance(child, PackedProjection)
    }
    if not layers or "" in layers:
        raise ValueError("Restoration requires a packed child projection")
    if _topology(source) != _topology(deployed, layers):
        raise ValueError("Dense and packed decoder module trees must match")
    _, targets = _resolve_targets(dense, layers)
    matches = {}
    for binding, original in targets:
        candidate = layers[binding.name]
        if (
            candidate.shape.inputs,
            candidate.shape.outputs,
            candidate.bias is not None,
        ) != (binding.inputs, binding.outputs, binding.has_bias):
            raise ValueError(f"Restoration shape or bias differs for {binding.name!r}")
        matches[binding.name] = _Replacement(binding, original, candidate)

    expected = _tensor_inventory(source, layers)
    observed = _tensor_inventory(deployed, layers)
    if [spec for spec, _ in expected] != [spec for spec, _ in observed]:
        raise ValueError("Unpacked decoder tensor metadata or aliases differ")
    for (spec, left), (_, right) in zip(expected, observed, strict=True):
        if not torch.equal(left, right):
            path, field = spec["aliases"][0][:2]
            raise ValueError(
                f"Unpacked tensor differs from reference at {path}.{field}"
            )
    return matches


class _RestorationPlan:
    """Borrow reference modules inside a trial on a private loaded checkpoint."""

    def __init__(self, dense, packed):
        self.matches = _matching_projections(dense, packed)
        paths = dict(packed.named_modules(remove_duplicate=False))
        self._slots = {
            name: _binding_slots(paths, entry.binding, entry.packed)
            for name, entry in self.matches.items()
        }
        self._costs = {
            name: _storage_report(
                entry.packed, entry.original.weight, entry.original.bias
            )
            for name, entry in self.matches.items()
        }

        self._menu = _restoration_menu(dense, self.matches, self._costs)

    def checkpoint_price(self, names):
        """Return the complete single-file size, or None for a fully dense model."""
        selected = set(names)
        if not selected.issubset(self.matches):
            raise ValueError("Unknown packed layer in checkpoint estimate")
        assignment = {
            name: "dense" if name in selected else "packed" for name in self.matches
        }
        return self._menu.measure(assignment)

    def price(self, names):
        """Count each distinct module once, even when several paths refer to it."""
        selected = [self._costs[name] for name in dict.fromkeys(names)]
        before = sum(cost["packed_payload_bytes"] for cost in selected)
        after = sum(cost["dense_float32_payload_bytes"] for cost in selected)
        return {
            "removed_packed_bytes": before,
            "restored_dense_bytes": after,
            "tensor_byte_delta": after - before,
        }

    @contextmanager
    def restore(self, names):
        # Resolve every slot before replacing any of them. A shared parent
        # can give multiple paths for the same slot.
        slots = {}
        for name in names:
            if name not in self.matches:
                raise ValueError(f"No packed projection at {name!r}")
            entry = self.matches[name]
            for owner, key in self._slots[name]:
                if owner._modules.get(key) is not entry.packed:
                    raise ValueError(f"Packed layer changed before trial at {name!r}")
                slots[id(owner), key] = (owner, entry)
        if not slots:
            raise ValueError("Select at least one packed projection")
        try:
            for (_, key), (owner, entry) in slots.items():
                owner._modules[key] = entry.original
            yield
        finally:
            for (_, key), (owner, entry) in slots.items():
                owner._modules[key] = entry.packed
