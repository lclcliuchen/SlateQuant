"""Match a packed decoder with the exact parts kept at source precision."""

from dataclasses import dataclass

import torch

from .checkpoint import _module_groups, _tensor_inventory, _topology
from .model import LinearBinding, _resolve_targets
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
