"""Compare verified model snapshots by logical field and binding."""

from .checkpoint import _DEFAULT_TENSOR_LIMIT, _check_checkpoint_pin, _metadata
from .checkpoint_inspection import inspect_model_checkpoint


def _by_field(records):
    """Address a shared tensor only once, by its first canonical binding."""
    result = {}
    for record in records:
        kind = record["kind"]
        if kind == "registered":
            module, field = record["aliases"][0][:2]
        else:
            module, field = record["module"], record["field"]
        result[kind, module, field] = {
            key: value
            for key, value in record.items()
            if key not in {"offset", "kind", "module", "field"}
        }
    return result


def _field_changes(reference, candidate):
    before = _by_field(reference)
    after = _by_field(candidate)
    for key in sorted(before.keys() | after.keys()):
        old = before.get(key)
        new = after.get(key)
        if old == new:
            continue
        if old is None:
            changes = ["added"]
        elif new is None:
            changes = ["removed"]
        else:
            changes = sorted(name for name in old if old[name] != new[name])
        kind, module, field = key
        yield {
            "kind": kind,
            "module": module,
            "field": field,
            "changes": changes,
            "reference": old,
            "candidate": new,
        }


def _layout_members(section, records):
    if section == "modules":
        return {record["paths"][0]: record for record in records}
    if section == "projections":
        return {record["name"]: record for record in records}
    return records or {}


def _layout_details(section, reference, candidate):
    before = _layout_members(section, reference)
    after = _layout_members(section, candidate)
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            change = "added"
        elif name not in after:
            change = "removed"
        elif _metadata(before[name]) != _metadata(after[name]):
            change = "modified"
        else:
            continue
        yield {
            "section": section,
            "name": name,
            "change": change,
            "reference": before.get(name),
            "candidate": after.get(name),
        }


def compare_model_checkpoints(
    reference,
    candidate,
    *,
    expected_reference_sha256=None,
    expected_candidate_sha256=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
):
    """Compare verified snapshots without constructing either model.

    Limits apply to each input independently. The complete checkpoint digest
    is invariant to sharding. Layout checks compare parsed metadata. Field
    comparisons ignore physical offsets and address each registered tensor
    by its first sorted alias. A change of primary name appears as a removal
    and an addition. Matching field digests alone cannot establish matching
    runtime behavior across different model configurations.
    """
    _check_checkpoint_pin(expected_reference_sha256)
    _check_checkpoint_pin(expected_candidate_sha256)

    def inspect(path, expected):
        report = inspect_model_checkpoint(
            path,
            details=True,
            expected_checkpoint_sha256=expected,
            max_tensor_bytes=max_tensor_bytes,
            max_shard_bytes=max_shard_bytes,
        )
        report.pop("shards", None)
        return report

    before = inspect(reference, expected_reference_sha256)
    after = inspect(candidate, expected_candidate_sha256)
    layout_before = before.pop("layout")
    layout_after = after.pop("layout")
    fields = list(_field_changes(before.pop("fields"), after.pop("fields")))
    sections = [
        key
        for key in sorted(layout_before)
        if _metadata(layout_before[key]) != _metadata(layout_after[key])
    ]
    return {
        "reference": before,
        "candidate": after,
        "same_checkpoint": before["checkpoint_sha256"] == after["checkpoint_sha256"],
        "layout_changes": sections,
        "layout_details": [
            detail
            for key in sections
            for detail in _layout_details(key, layout_before[key], layout_after[key])
        ],
        "field_changes": fields,
        "tensor_byte_delta": after["tensor_bytes"] - before["tensor_bytes"],
        "checkpoint_byte_delta": after["checkpoint_bytes"] - before["checkpoint_bytes"],
    }
