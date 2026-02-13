"""Compare packed projection bundles without dense reference weights."""

from dataclasses import asdict

import torch

from .archive import load_bundle

_TENSOR_FIELDS = (
    "codes",
    "scales",
    "masks",
    "residual_columns",
    "residual_weight",
    "bias",
)


def _payload_bytes(layer):
    return sum(
        tensor.numel() * tensor.element_size()
        for tensor in (
            layer.codes,
            layer.scales,
            layer.masks,
            layer.residual_columns,
            layer.residual_weight,
            layer.bias,
        )
        if tensor is not None
    )


def _summary(bundle):
    return {
        "projections": len(bundle),
        "packed_payload_bytes": sum(_payload_bytes(layer) for layer in bundle.values()),
    }


def _record(layer):
    shape = asdict(layer.shape)
    if shape["activation_dtype"] is None:
        del shape["activation_dtype"]
    return {
        "shape": shape,
        "residual_columns": layer.residual_columns.tolist(),
        "has_bias": layer.bias is not None,
        "packed_payload_bytes": _payload_bytes(layer),
    }


def _tensor_equal(left, right):
    if left is None or right is None:
        return left is right
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(
        left.contiguous().view(torch.uint8),
        right.contiguous().view(torch.uint8),
    )


def compare_bundles(reference, candidate):
    """Compare two packed projection bundles by configuration and stored bytes.

    Both bundles are loaded and validated. Projections match by name; a
    projection changes when its shape settings, residual column list or any
    stored tensor differs. Physical bundle order is reported separately.
    """
    before = load_bundle(reference)
    after = load_bundle(candidate)
    reference_names = list(before)
    candidate_names = list(after)
    added = [name for name in candidate_names if name not in before]
    removed = [name for name in reference_names if name not in after]
    changed = []
    unchanged = 0
    for name in reference_names:
        if name not in after:
            continue
        left, right = before[name], after[name]
        left_shape = asdict(left.shape)
        right_shape = asdict(right.shape)
        changes = [
            field
            for field in sorted(left_shape)
            if left_shape[field] != right_shape[field]
        ]
        changes.extend(
            field
            for field in _TENSOR_FIELDS
            if not _tensor_equal(getattr(left, field), getattr(right, field))
        )
        if not changes:
            unchanged += 1
            continue
        changed.append(
            {
                "name": name,
                "changes": changes,
                "reference": _record(left),
                "candidate": _record(right),
            }
        )
    order_changed = [
        name for name in reference_names if name in after
    ] != [name for name in candidate_names if name in before]
    return {
        "reference": _summary(before),
        "candidate": _summary(after),
        "same_bundle": not (added or removed or changed or order_changed),
        "order_changed": order_changed,
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged": unchanged,
    }
