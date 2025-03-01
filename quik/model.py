"""Plan and bind packed weights to registered linear layers for CPU inference."""

from collections.abc import Mapping
from dataclasses import dataclass
from weakref import ReferenceType, ref

import torch
from torch import nn

from .projection import PackedProjection


@dataclass(frozen=True)
class LinearBinding:
    """One requested layer and all registered paths referring to that layer."""

    name: str
    paths: tuple[str, ...]
    inputs: int
    outputs: int
    has_bias: bool


@dataclass(frozen=True)
class _PlannedBinding:
    binding: LinearBinding
    target: ReferenceType
    packed: PackedProjection


def _check_linear(layer, name):
    if type(layer) is not nn.Linear:
        raise TypeError(f"{name!r} must be a plain torch.nn.Linear")
    if layer.training:
        raise ValueError(f"{name!r} must be in evaluation mode")
    if (
        layer._modules
        or layer._buffers
        or set(layer._parameters) != {"weight", "bias"}
        or "forward" in vars(layer)
    ):
        raise ValueError(f"{name!r} has custom state or forward behavior")
    if any(
        (
            layer._forward_pre_hooks,
            layer._forward_hooks,
            layer._backward_pre_hooks,
            layer._backward_hooks,
            layer._state_dict_pre_hooks,
            layer._state_dict_hooks,
            layer._load_state_dict_pre_hooks,
            layer._load_state_dict_post_hooks,
        )
    ):
        raise ValueError(f"{name!r} has registered hooks")
    weight, bias = layer.weight, layer.bias
    if (
        weight is None
        or nn.parameter.is_lazy(weight)
        or weight.layout != torch.strided
        or weight.dtype != torch.float32
        or weight.shape != (layer.out_features, layer.in_features)
    ):
        raise ValueError(
            f"{name!r} must have a dense float32 linear weight of the declared shape"
        )
    if bias is not None and (
        nn.parameter.is_lazy(bias)
        or bias.layout != torch.strided
        or bias.dtype != torch.float32
        or bias.shape != (layer.out_features,)
    ):
        raise ValueError(
            f"{name!r} must have a dense float32 bias of the declared shape"
        )


def _resolve_targets(model, names):
    if not isinstance(model, nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    if model.training:
        raise ValueError("Set the model to evaluation mode before binding projections")
    try:
        paths = dict(model.named_modules(remove_duplicate=False))
    except RecursionError as error:
        raise ValueError(
            "The registered module hierarchy must be finite and acyclic"
        ) from error
    aliases = {}
    unique_modules = {}
    for path, module in paths.items():
        aliases.setdefault(id(module), []).append(path)
        unique_modules[id(module)] = module

    parameter_owners = {}
    for module_id, module in unique_modules.items():
        for parameter in module.parameters(recurse=False):
            if parameter.device.type != "cpu":
                raise ValueError("All registered model tensors must be on the CPU")
            parameter_owners.setdefault(id(parameter), set()).add(module_id)
        if any(buffer.device.type != "cpu" for buffer in module.buffers(recurse=False)):
            raise ValueError("All registered model tensors must be on the CPU")

    targets = {}
    for name in names:
        if not isinstance(name, str) or not name or name not in paths:
            raise ValueError(f"Unknown registered child layer {name!r}")
        target = paths[name]
        _check_linear(target, name)
        if id(target) in targets:
            raise ValueError(
                f"Name {name!r} refers to a tied module that already has a projection"
            )
        if any(
            len(parameter_owners[id(parameter)]) > 1
            for parameter in target.parameters(recurse=False)
        ):
            raise ValueError(f"{name!r} shares a parameter with a distinct module")
        binding = LinearBinding(
            name,
            tuple(sorted(aliases[id(target)])),
            target.in_features,
            target.out_features,
            target.bias is not None,
        )
        targets[id(target)] = (binding, target)
    return paths, tuple(targets.values())


def _copy_projection(source, binding):
    if not isinstance(source, PackedProjection):
        raise TypeError(f"Bundle entry {binding.name!r} must be a PackedProjection")
    if (source.shape.inputs, source.shape.outputs) != (binding.inputs, binding.outputs):
        raise ValueError(
            f"Packed shape for {binding.name!r} does not match the linear layer"
        )
    if (source.bias is not None) != binding.has_bias:
        raise ValueError(
            f"Packed bias for {binding.name!r} does not match the linear layer"
        )
    buffers = (
        source.codes,
        source.scales,
        source.residual_columns,
        source.residual_weight,
        source.bias,
        source.masks,
    )
    if any(tensor is not None and tensor.device.type != "cpu" for tensor in buffers):
        raise ValueError(f"Packed buffers for {binding.name!r} must be on the CPU")
    *copies, masks = [
        tensor.detach().clone() if tensor is not None else None for tensor in buffers
    ]
    return PackedProjection(source.shape, *copies, masks=masks).eval()


class ProjectionBindingPlan:
    """A validated single-use plan produced by :func:`plan_projection_bindings`."""

    def __init__(self, model, bindings):
        self._model = model
        self._bindings = bindings

    @property
    def bindings(self):
        return tuple(item.binding for item in self._bindings)

    def apply(self):
        """Replace the planned children in place and return the model."""
        try:
            paths, current = _resolve_targets(
                self._model, (item.binding.name for item in self._bindings)
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Binding plan no longer matches the model: {error}"
            ) from error

        slots = {}
        for planned, (binding, target) in zip(self._bindings, current):
            if planned.target() is not target or planned.binding != binding:
                raise ValueError(
                    f"Binding plan no longer matches layer {binding.name!r}"
                )
            for path in binding.paths:
                parent, _, child = path.rpartition(".")
                owner = paths[parent]
                if owner._modules.get(child) is not target:
                    raise ValueError(f"Binding plan no longer matches layer {path!r}")
                slots[id(owner), child] = (owner, planned.packed)
        # Commit only to the verified registry slots, without invoking registration hooks.
        for (_, child), (owner, packed) in slots.items():
            owner._modules[child] = packed
        return self._model


def plan_projection_bindings(model, projections):
    """Validate a mapping of child paths to packed CPU projections.

    Each shared linear module takes one bundle entry. Its registered aliases
    will share a replacement. Untouched children retain their identities.
    """
    if not isinstance(projections, Mapping) or not projections:
        raise ValueError("A binding plan requires named projections")
    entries = dict(projections)
    _, targets = _resolve_targets(model, entries)
    bindings = tuple(
        _PlannedBinding(
            binding, ref(target), _copy_projection(entries[binding.name], binding)
        )
        for binding, target in targets
    )
    return ProjectionBindingPlan(model, bindings)
