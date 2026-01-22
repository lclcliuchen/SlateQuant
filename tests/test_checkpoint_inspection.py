"""Read canonical and sharded checkpoint inventories without a model template."""

import json
from hashlib import sha256

import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    checkpoint,
    checkpoint_inspection,
    cli,
    inspect_model_checkpoint,
    plan_projection_bindings,
    save_model_checkpoint,
    shard_model_checkpoint,
)


def _model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(417)
        dense = nn.Linear(9, 7)
        network = nn.Sequential(dense, nn.Linear(7, 9), dense).eval()
    network.register_buffer("empty", torch.empty(2, 0))
    network.register_buffer("temperature", torch.tensor(0.5))
    layer = PackedProjection.from_linear(dense, group_size=4, residual_columns=(2, 8))
    plan_projection_bindings(network, {"0": layer}).apply()
    return network


def _archives(tmp_path):
    file, parts = tmp_path / "model.qmc", tmp_path / "parts"
    identity = save_model_checkpoint(file, _model())
    assert shard_model_checkpoint(file, parts, max_shard_bytes=59) == identity
    return file, parts, identity


def test_inventory_matches_exact_file_bytes_without_materializing_weights(
    tmp_path, monkeypatch
):
    file, parts, identity = _archives(tmp_path)
    raw = file.read_bytes()
    header = 16 + int.from_bytes(raw[8:16], "little")
    metadata = json.loads(raw[16:header])

    def unexpected(*args, **kwargs):
        pytest.fail("Checkpoint scan tried to materialize a decoder tensor")

    monkeypatch.setattr(torch, "empty", unexpected)
    monkeypatch.setattr(checkpoint, "_restore_model", unexpected)
    monkeypatch.setattr(checkpoint_inspection, "_CHUNK_SIZE", 13)
    for source, storage in ((file, "single"), (parts, "sharded")):
        report = inspect_model_checkpoint(
            source,
            expected_checkpoint_sha256=identity,
            max_shard_bytes=59,
            max_tensor_bytes=len(raw) - header - 32,
        )
        assert report == {
            "schema": metadata["schema"],
            "format": storage,
            "checkpoint_sha256": sha256(raw).hexdigest(),
            "checkpoint_bytes": len(raw),
            "header_bytes": header,
            "tensor_bytes": len(raw) - header - 32,
            "byte_breakdown": {
                "registered": {"float32": 292},
                "projection": {
                    "codes": 42,
                    "scales": 84,
                    "bias": 28,
                    "residual_columns": 16,
                    "residual_weight": 56,
                },
            },
            "checksum_bytes": 32,
            "modules": 3,
            "registered_tensors": 4,
            "projections": 1,
        }
        with pytest.raises(ValueError, match="does not match"):
            inspect_model_checkpoint(source, expected_checkpoint_sha256=raw[-32:].hex())
        with pytest.raises(ValueError, match="payload exceeds"):
            inspect_model_checkpoint(
                source, max_tensor_bytes=report["tensor_bytes"] - 1
            )
    with pytest.raises(ValueError, match="shard exceeds"):
        inspect_model_checkpoint(parts, max_shard_bytes=58)


@pytest.mark.parametrize("sharded", [False, True])
def test_inventory_rejects_late_corruption(tmp_path, sharded):
    file, parts, _ = _archives(tmp_path)
    target = sorted(parts.glob("*.qmc"))[-1] if sharded else file
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 1
    target.write_bytes(raw)
    with pytest.raises(
        ValueError, match="hash mismatch" if sharded else "checksum mismatch"
    ):
        inspect_model_checkpoint(parts if sharded else file)


def test_checkpoint_field_hashes_match_logical_file_ranges_across_shards(
    tmp_path, monkeypatch
):
    file, parts, identity = _archives(tmp_path)
    raw = file.read_bytes()
    monkeypatch.setattr(checkpoint_inspection, "_CHUNK_SIZE", 17)
    report = inspect_model_checkpoint(parts, details=True)
    assert "shards" in report
    assert "shards" not in inspect_model_checkpoint(file, details=True)
    del report["shards"]
    fields = report.pop("fields")
    layout = report.pop("layout")
    assert layout["architecture"] is None
    assert layout["modules"][1]["paths"] == ["0", "2"]
    assert layout["projections"][0]["name"] == "0"
    assert layout["projections"][0]["residual_count"] == 2
    assert layout["projections"][0]["shape"]["inputs"] == 9
    assert report == inspect_model_checkpoint(parts)
    assert fields == inspect_model_checkpoint(file, details=True)["fields"]
    assert report["checkpoint_sha256"] == identity
    start = report["header_bytes"]
    for field in fields:
        assert field["offset"] == start
        block = raw[start : start + field["bytes"]]
        assert field["sha256"] == sha256(block).hexdigest()
        start += field["bytes"]
    assert start == len(raw) - 32
    assert [r["aliases"] for r in fields if r["bytes"] == 0] == [
        [["", "empty", "buffer", True]]
    ]
    assert [r["field"] for r in fields if r["kind"] == "projection"] == [
        "codes",
        "scales",
        "residual_columns",
        "residual_weight",
        "bias",
    ]
    weights = next(r for r in fields if r.get("field") == "residual_weight")
    assert weights["module"] == "0" and weights["dtype"] == "float32"
    assert weights["shape"] == [7, 2] and weights["bytes"] == 56
    assert json.loads(json.dumps(fields)) == fields


@pytest.mark.parametrize("width", [31, 64, 100_000])
def test_map_reconstructs_every_field_without_header_or_checksum(tmp_path, width):
    path, parts = tmp_path / "saved", tmp_path / "parts"
    save_model_checkpoint(path, _model())
    shard_model_checkpoint(path, parts, max_shard_bytes=width)
    report = inspect_model_checkpoint(parts, details=True)
    expected = path.read_bytes()
    payloads = [bytearray() for _ in report["fields"]]
    position = 0
    for shard in report["shards"]:
        raw = (parts / shard["name"]).read_bytes()
        assert shard["offset"] == position
        assert shard["sha256"] == sha256(raw).hexdigest()
        assert shard["bytes"] == len(raw)
        for fragment in shard["fields"]:
            index = fragment["index"]
            assert fragment["field_offset"] == len(payloads[index])
            offset = fragment["offset"]
            assert position + offset == report["fields"][index]["offset"] + len(
                payloads[index]
            )
            assert 0 < fragment["bytes"] <= len(raw) - offset
            payloads[index].extend(raw[offset : offset + fragment["bytes"]])
        position += len(raw)
    assert position == len(expected)
    for payload, field in zip(payloads, report["fields"], strict=True):
        start = field["offset"]
        assert payload == expected[start : start + field["bytes"]]
        assert sha256(payload).hexdigest() == field["sha256"]


def test_details_choice_must_be_explicit_before_io():
    with pytest.raises(TypeError, match="details"):
        inspect_model_checkpoint("unread", details=1)


def test_breakdown_counts_sparse_masks_and_shared_storage_once(tmp_path):
    model = nn.Sequential(nn.Linear(16, 8, bias=False), nn.Linear(8, 4)).eval()
    shared = torch.arange(12, dtype=torch.int16)
    model.register_buffer("first", shared)
    model.register_buffer("second", shared)
    plan_projection_bindings(
        model,
        {
            name: PackedProjection.from_linear(layer, group_size=8, sparsity="2:4")
            for name, layer in model.named_children()
        },
    ).apply()
    path = tmp_path / "sparse"
    save_model_checkpoint(path, model)
    for details in (True, False):
        report = inspect_model_checkpoint(path, details=details)
        totals = report["byte_breakdown"]
        assert totals["registered"] == {"int16": 24}
        assert set(totals["projection"]) == {"codes", "scales", "bias", "masks"}
        assert totals["projection"]["bias"] == 16
        assert totals["projection"]["masks"] > 0
        assert report["tensor_bytes"] == sum(
            sum(group.values()) for group in totals.values()
        )


def test_command_prints_verified_inventory_for_either_layout(tmp_path, capsys):
    file, parts, identity = _archives(tmp_path)
    args = ["--expect-checkpoint-sha256", identity, "--max-shard-bytes", "59"]
    for path in (file, parts):
        for extra in ([], ["--details"]):
            assert cli.main(["inspect-checkpoint", str(path), *args, *extra]) == 0
            assert json.loads(capsys.readouterr().out) == inspect_model_checkpoint(
                path, details=bool(extra)
            )


@pytest.mark.parametrize(
    "option,value,reason",
    [
        ("--expect-checkpoint-sha256", "0" * 64, "does not match"),
        ("--max-shard-bytes", "58", "shard exceeds"),
        ("--max-tensor-bytes", "1", "payload exceeds"),
        ("--max-tensor-bytes", "0", "positive"),
    ],
)
def test_command_withholds_inventory_on_failure(
    tmp_path, capsys, option, value, reason
):
    _, parts, _ = _archives(tmp_path)
    with pytest.raises(SystemExit) as error:
        cli.main(["inspect-checkpoint", str(parts), "--details", option, value])
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert captured.out == ""
    assert reason in captured.err
