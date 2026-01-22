"""Identify payload, binding and projection changes across two verified models."""

import json

import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    cli,
    compare_model_checkpoints,
    inspect_model_checkpoint,
    plan_projection_bindings,
    save_model_checkpoint,
    shard_model_checkpoint,
)


def _write(
    path, *, scale=0.5, bits=4, tied=True, residual=(), activation=8, extra=False
):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(321)
        network = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4)).eval()
    value = torch.tensor(scale)
    network.register_buffer("a", value)
    network.register_buffer("b", value if tied else value.clone())
    if extra:
        network.add_module("skip", nn.Identity())
    packed = PackedProjection.from_linear(
        network[0],
        bits=bits,
        group_size=8,
        residual_columns=residual,
        activation_bits=activation,
    )
    plan_projection_bindings(network, {"0": packed}).apply()
    return save_model_checkpoint(path, network)


def test_repartition_is_identical_and_uses_separate_limits(tmp_path):
    path, parts = tmp_path / "model", tmp_path / "parts"
    digest = _write(path)
    shard_model_checkpoint(path, parts, max_shard_bytes=131)
    original = inspect_model_checkpoint(path)
    report = compare_model_checkpoints(
        path,
        parts,
        expected_candidate_sha256=digest,
        expected_reference_sha256=digest,
        max_shard_bytes=131,
        max_tensor_bytes=original["tensor_bytes"],
    )
    assert report == {
        "reference": original,
        "candidate": inspect_model_checkpoint(parts),
        "same_checkpoint": True,
        "layout_changes": [],
        "layout_details": [],
        "field_changes": [],
        "tensor_byte_delta": 0,
        "checkpoint_byte_delta": 0,
    }
    assert json.loads(json.dumps(report)) == report
    with pytest.raises(ValueError, match="shard exceeds"):
        compare_model_checkpoints(path, parts, max_shard_bytes=130)
    with pytest.raises(ValueError, match="payload exceeds"):
        compare_model_checkpoints(path, parts, max_tensor_bytes=1)


def test_report_one_change_for_a_shared_scalar(tmp_path):
    reference, candidate = tmp_path / "a", tmp_path / "b"
    _write(reference)
    _write(candidate, scale=0.75)
    report = compare_model_checkpoints(reference, candidate)
    assert not report["same_checkpoint"]
    assert report["tensor_byte_delta"] == report["checkpoint_byte_delta"] == 0
    assert report["layout_changes"] == []
    (change,) = report["field_changes"]
    assert (change["kind"], change["module"], change["field"]) == (
        "registered",
        "",
        "a",
    )
    assert change["changes"] == ["sha256"]
    assert len(change["reference"]["aliases"]) == 2


def test_untied_buffer_does_not_relabel_other_fields_after_an_offset_shift(tmp_path):
    reference, candidate = tmp_path / "a", tmp_path / "b"
    _write(reference)
    _write(candidate, tied=False)
    forward = compare_model_checkpoints(reference, candidate)
    reverse = compare_model_checkpoints(candidate, reference)
    assert forward["tensor_byte_delta"] == -reverse["tensor_byte_delta"] == 4
    renamed, new = forward["field_changes"]
    assert renamed["field"] == "a" and renamed["changes"] == ["aliases"]
    assert new["field"] == "b" and new["changes"] == ["added"]
    assert new["reference"] is None
    assert reverse["field_changes"][1]["changes"] == ["removed"]


def test_new_precision_and_residuals_are_local_to_one_projection(tmp_path):
    reference, candidate = tmp_path / "a", tmp_path / "b"
    _write(reference)
    _write(candidate, bits=8, residual=(2, 6))
    report = compare_model_checkpoints(reference, candidate)
    assert report["layout_changes"] == ["projections"]
    assert (
        report["checkpoint_byte_delta"]
        == candidate.stat().st_size - reference.stat().st_size
    )
    assert report["tensor_byte_delta"] == 32 + 2 * 8 + 8 * 2 * 4
    assert {record["module"] for record in report["field_changes"]} == {"0"}
    changes = {record["field"]: record["changes"] for record in report["field_changes"]}
    assert "shape" in changes["codes"]
    assert changes["residual_columns"] == changes["residual_weight"] == ["added"]


def test_only_binding_and_activation_metadata_change(tmp_path):
    reference, candidate = tmp_path / "a", tmp_path / "b"
    _write(reference)
    _write(candidate, activation=4, extra=True)
    report = compare_model_checkpoints(reference, candidate)
    assert not report["same_checkpoint"]
    assert report["layout_changes"] == ["modules", "projections"]
    added, changed = report["layout_details"]
    assert added["name"] == "skip" and added["change"] == "added"
    assert added["reference"] is None
    assert changed["name"] == "0" and changed["change"] == "modified"
    assert changed["reference"]["shape"]["activation_bits"] == 8
    assert changed["candidate"]["shape"]["activation_bits"] == 4
    assert report["field_changes"] == []
    assert report["tensor_byte_delta"] == 0
    assert report["checkpoint_byte_delta"] > 0
    assert (
        compare_model_checkpoints(candidate, reference)["layout_details"][0]["change"]
        == "removed"
    )


@pytest.mark.parametrize("side", ["reference", "candidate"])
def test_reject_incorrect_or_invalid_digest_on_either_side(tmp_path, side):
    path = tmp_path / "model"
    _write(path)
    with pytest.raises(ValueError, match="does not match"):
        compare_model_checkpoints(path, path, **{f"expected_{side}_sha256": "0" * 64})
    with pytest.raises(ValueError, match="lowercase"):
        compare_model_checkpoints("missing", path, **{f"expected_{side}_sha256": "x"})


def test_cli_identical_check_emits_a_report_for_both_results(tmp_path, capsys):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    first = _write(a)
    second = _write(b, scale=0.25)
    shard_model_checkpoint(a, c, max_shard_bytes=93)
    for path, digest, status in ((b, second, 1), (c, first, 0)):
        args = [
            "compare-checkpoints",
            str(a),
            str(path),
            "--max-shard-bytes",
            "93",
            "--expect-reference-sha256",
            first,
            "--expect-candidate-sha256",
            digest,
        ]
        assert cli.main(args) == 0
        expected = compare_model_checkpoints(a, path)
        assert json.loads(capsys.readouterr().out) == expected
        assert cli.main([*args, "--require-identical"]) == status
        assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize(
    "args",
    [
        ["--max-shard-bytes", "92"],
        ["--max-tensor-bytes", "1"],
        ["--expect-reference-sha256", "0" * 64],
        ["--expect-candidate-sha256", "0" * 64],
    ],
)
def test_cli_distinguishes_invalid_inputs_from_model_differences(
    tmp_path, capsys, args
):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a)
    shard_model_checkpoint(a, b, max_shard_bytes=93)
    with pytest.raises(SystemExit) as error:
        cli.main(["compare-checkpoints", str(a), str(b), "--require-identical", *args])
    assert error.value.code == 2
    assert capsys.readouterr().out == ""
