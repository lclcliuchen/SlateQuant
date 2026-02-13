import json

import torch

from slatequant import PackedProjection, compare_bundles, save_bundle
from slatequant.cli import main


def _bundles(tmp_path):
    weight = torch.arange(8.0, dtype=torch.float32).reshape(2, 4)
    other = torch.arange(6.0, dtype=torch.float32).reshape(2, 3)
    reference = {
        "kept": PackedProjection.from_weight(
            weight, bits=4, group_size=4, bias=torch.ones(2)
        ),
        "changed": PackedProjection.from_weight(weight, bits=4, group_size=4),
        "removed": PackedProjection.from_weight(other, bits=8, group_size=3),
    }
    candidate = {
        "kept": PackedProjection.from_weight(
            weight, bits=4, group_size=4, bias=torch.ones(2)
        ),
        "changed": PackedProjection.from_weight(weight, bits=8, group_size=4),
        "added": PackedProjection.from_weight(other, bits=8, group_size=3),
    }
    reference_path = tmp_path / "reference.sqpack"
    candidate_path = tmp_path / "candidate.sqpack"
    save_bundle(reference_path, reference)
    save_bundle(candidate_path, candidate)
    return reference_path, candidate_path


def test_compare_bundles_reports_structure_and_tensor_changes(tmp_path):
    reference, candidate = _bundles(tmp_path)
    report = compare_bundles(reference, candidate)
    assert report["same_bundle"] is False
    assert report["order_changed"] is False
    assert report["added"] == ["added"]
    assert report["removed"] == ["removed"]
    assert report["unchanged"] == 1
    (changed,) = report["changed"]
    assert changed["name"] == "changed"
    assert changed["changes"] == ["bits", "codes", "scales"]
    assert changed["reference"]["shape"]["bits"] == 4
    assert changed["candidate"]["shape"]["bits"] == 8
    assert report["reference"]["projections"] == 3
    assert report["candidate"]["projections"] == 3
    assert report["reference"]["packed_payload_bytes"] > 0


def test_compare_bundles_detects_order_only_changes(tmp_path):
    weight = torch.ones(2, 4)
    first = tmp_path / "first.sqpack"
    second = tmp_path / "second.sqpack"
    first_layer = PackedProjection.from_weight(weight, bits=4, group_size=4)
    second_layer = PackedProjection.from_weight(weight, bits=8, group_size=4)
    save_bundle(first, {"a": first_layer, "b": second_layer})
    save_bundle(second, {"b": second_layer, "a": first_layer})
    report = compare_bundles(first, second)
    assert report["same_bundle"] is False
    assert report["order_changed"] is True
    assert report["added"] == []
    assert report["removed"] == []
    assert report["changed"] == []
    assert report["unchanged"] == 2
    identical = compare_bundles(first, first)
    assert identical["same_bundle"] is True
    assert identical["reference"] == identical["candidate"]


def test_compare_bundles_cli_and_require_identical(tmp_path, capsys):
    reference, candidate = _bundles(tmp_path)
    assert main(["compare-bundles", str(reference), str(candidate)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["changed"][0]["name"] == "changed"
    assert (
        main(
            [
                "compare-bundles",
                str(reference),
                str(candidate),
                "--require-identical",
            ]
        )
        == 1
    )
    capsys.readouterr()
    assert main(["compare-bundles", str(reference), str(reference)]) == 0
    assert json.loads(capsys.readouterr().out)["same_bundle"] is True
