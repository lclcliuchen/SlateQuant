import ctypes
import errno
import json
import os
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    _shards,
    checkpoint,
    inspect_sharded_model_checkpoint,
    load_model_checkpoint,
    load_verified_model_checkpoint,
    plan_projection_bindings,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
    shard_model_checkpoint,
)
from slatequant._shards import _ShardReader
from slatequant.cli import main


class SharedShards(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(17, 8)
        self.head = nn.Linear(8, 17, bias=False)
        self.head.weight = self.embed.weight
        self.projection = nn.Linear(8, 8)
        self.alias = self.projection
        self.register_buffer("table", torch.arange(153, dtype=torch.float32))
        self.register_buffer("table_alias", self.table, persistent=False)

    def forward(self, token_ids):
        return self.head(self.alias(self.embed(token_ids))) * self.table[1]


def _packed():
    model = SharedShards().eval()
    plan_projection_bindings(
        model,
        {
            "projection": PackedProjection.from_linear(
                model.projection,
                group_size=4,
                residual_columns=(1, 7),
                activation_mode="min-offset",
                activation_dtype="bfloat16",
            )
        },
    ).apply()
    return model


def _index(path):
    return path / "manifest.json"


def _bytes(path):
    return {file.name: file.read_bytes() for file in path.iterdir()}


def test_direct_and_conversion_shards_are_exact_legacy_bytes_and_keep_aliases(
    tmp_path, monkeypatch
):
    original = _packed()
    legacy = tmp_path / "legacy.qmc"
    direct = tmp_path / "direct"
    converted = tmp_path / "converted"
    monkeypatch.setattr(checkpoint, "_CHUNK_SIZE", 61)
    identity = save_model_checkpoint(legacy, original)
    assert (
        save_sharded_model_checkpoint(direct, original, max_shard_bytes=97) == identity
    )
    assert shard_model_checkpoint(legacy, converted, max_shard_bytes=97) == identity
    other = tmp_path / "other"
    assert (
        save_sharded_model_checkpoint(other, original, max_shard_bytes=257) == identity
    )
    assert inspect_sharded_model_checkpoint(other)["sha256"] == identity
    assert _index(other).read_bytes() != _index(direct).read_bytes()
    assert _bytes(direct) == _bytes(converted)
    inventory = inspect_sharded_model_checkpoint(direct, max_shard_bytes=97)
    assert inventory["checkpoint_bytes"] == legacy.stat().st_size
    assert inventory["sha256"] == sha256(legacy.read_bytes()).hexdigest()
    assert inventory["directory_file_bytes"] == sum(
        file.stat().st_size for file in direct.iterdir()
    )
    assert (
        b"".join((direct / row["name"]).read_bytes() for row in inventory["shards"])
        == legacy.read_bytes()
    )

    requested = []
    previous = _ShardReader.readinto

    def observed(reader, buffer):
        requested.append(len(buffer))
        return previous(reader, buffer)

    monkeypatch.setattr(_ShardReader, "readinto", observed)
    template = SharedShards()
    before = {
        name: value.detach().clone() for name, value in template.state_dict().items()
    }
    restored = load_model_checkpoint(direct, template, max_shard_bytes=97)
    assert max(requested) < inventory["checkpoint_bytes"]
    assert requested.count(61) > 5
    assert restored.projection is restored.alias
    assert restored.embed.weight is restored.head.weight
    assert restored.table is restored.table_alias
    assert isinstance(template.alias, nn.Linear) and template.training
    for name, value in template.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    tokens = torch.tensor([[3, 5, 2, 12]])
    torch.testing.assert_close(restored(tokens), original(tokens), atol=0, rtol=0)


@pytest.mark.parametrize(
    "problem", ["truncated", "tampered", "rehash", "extra", "symlink", "oversized"]
)
def test_bad_shard_directories_fail_without_touching_the_caller(tmp_path, problem):
    target = tmp_path / "model-shards"
    save_sharded_model_checkpoint(target, _packed(), max_shard_bytes=101)
    index = json.loads(_index(target).read_bytes())
    last = target / index["shards"][-1]["name"]
    body = last.read_bytes()
    if problem == "truncated":
        last.write_bytes(body[:-1])
    elif problem == "oversized":
        last.write_bytes(body + b"x")
    elif problem in ("tampered", "rehash"):
        replaced = body[:-1] + bytes([body[-1] ^ 1])
        last.write_bytes(replaced)
        if problem == "rehash":
            index["shards"][-1]["sha256"] = sha256(replaced).hexdigest()
            merged = b"".join(
                (target / row["name"]).read_bytes() for row in index["shards"]
            )
            index["sha256"] = sha256(merged).hexdigest()
            _index(target).write_text(json.dumps(index))
    elif problem == "extra":
        (target / "extra").write_text("extra")
    else:
        outside = tmp_path / "external"
        outside.write_bytes(body)
        last.unlink()
        last.symlink_to(outside)
    template = SharedShards()
    state = deepcopy(template.state_dict())
    with pytest.raises(
        ValueError, match="size|hash mismatch|checksum mismatch|inventory"
    ):
        load_model_checkpoint(target, template)
    assert template.training and isinstance(template.alias, nn.Linear)
    assert template.embed.weight is template.head.weight
    for key, value in template.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)


def test_size_caps_and_atomic_publication_leave_existing_paths_alone(
    tmp_path, monkeypatch
):
    model = _packed()
    target = tmp_path / "native"
    save_sharded_model_checkpoint(target, model, max_shard_bytes=127)
    original = _bytes(target)
    with pytest.raises(ValueError, match="configured byte limit"):
        load_model_checkpoint(target, SharedShards(), max_shard_bytes=126)
    with pytest.raises(ValueError, match="tensor payload exceeds"):
        load_model_checkpoint(target, SharedShards(), max_tensor_bytes=1)
    with pytest.raises(FileExistsError, match="already exists"):
        save_sharded_model_checkpoint(target, model, max_shard_bytes=13)
    assert _bytes(target) == original

    calls = []
    writer = checkpoint._write_tensor

    def fail(stream, tensor, digest):
        writer(stream, tensor, digest)
        calls.append(None)
        if len(calls) == 3:
            raise OSError(errno.ENOSPC, "No space after third checkpoint tensor")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_write_tensor", fail)
        with pytest.raises(OSError) as failure:
            save_sharded_model_checkpoint(
                tmp_path / "unpublished", model, max_shard_bytes=73
            )
    assert failure.value.errno == errno.ENOSPC
    assert len(calls) == 3
    assert _bytes(target) == original
    assert list(tmp_path.iterdir()) == [target]

    legacy = tmp_path / "file.qmc"
    save_model_checkpoint(legacy, model)
    corrupt = bytearray(legacy.read_bytes())
    corrupt[-1] ^= 1
    legacy.write_bytes(corrupt)
    with pytest.raises(ValueError, match="checksum mismatch"):
        shard_model_checkpoint(legacy, tmp_path / "unpublished", max_shard_bytes=73)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["file.qmc", "native"]


def test_shard_and_inspect_cli(tmp_path, capsys):
    model = _packed()
    source = tmp_path / "original.qmc"
    target = tmp_path / "portable"
    save_model_checkpoint(source, model)
    assert (
        main(["shard-checkpoint", str(source), str(target), "--max-shard-bytes", "127"])
        == 0
    )
    assert main(["inspect", str(target), "--max-shard-bytes", "127"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["checkpoint_bytes"] == source.stat().st_size
    assert all(Path(entry["name"]).suffix == ".qmc" for entry in output["shards"])


def test_concurrent_empty_destination_survives_the_atomic_publish(
    tmp_path, monkeypatch
):
    destination = tmp_path / "shards"
    publish = _shards._publish_new_directory
    created = []

    def concurrent_creator(stage, target):
        assert (stage / "manifest.json").is_file()
        target.mkdir()
        created.append(target.stat().st_ino)
        publish(stage, target)

    monkeypatch.setattr(_shards, "_publish_new_directory", concurrent_creator)
    with pytest.raises(FileExistsError):
        save_sharded_model_checkpoint(destination, _packed(), max_shard_bytes=509)
    assert created == [destination.stat().st_ino]
    assert not list(destination.iterdir())
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.skipif(os.name != "posix", reason="tests the POSIX native rename error")
def test_unsupported_exclusive_publication_cleans_up_staging(tmp_path, monkeypatch):
    def unsupported(*_arguments):
        ctypes.set_errno(errno.ENOTSUP)
        return -1

    native = SimpleNamespace(renameatx_np=unsupported, renameat2=unsupported)
    monkeypatch.setattr(_shards.ctypes, "CDLL", lambda *args, **kwargs: native)
    with pytest.raises(
        OSError, match="Atomic exclusive checkpoint publication"
    ) as error:
        save_sharded_model_checkpoint(tmp_path / "shards", _packed())
    assert error.value.errno == errno.ENOTSUP
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("schema", "Unsupported SlateQuant sharded checkpoint schema"),
        ("stream digest", "Invalid sharded checkpoint inventory"),
        ("shard digest", "Invalid checkpoint shard record"),
        ("declared length", "Invalid checkpoint shard record"),
    ],
)
def test_invalid_single_shard_index_is_rejected_before_reading(
    tmp_path, issue, message
):
    target = tmp_path / "shards"
    save_sharded_model_checkpoint(target, _packed())
    index = json.loads(_index(target).read_bytes())
    assert len(index["shards"]) == 1
    if issue == "schema":
        index["schema"] = "slatequant-sharded-model/2"
    elif issue == "stream digest":
        index["sha256"] = "!" * 64
    elif issue == "shard digest":
        index["shards"][0]["sha256"] = "a" * 63
    else:
        index["checkpoint_bytes"] += 1
    _index(target).write_text(json.dumps(index))
    with pytest.raises(ValueError, match=message):
        inspect_sharded_model_checkpoint(target)


def test_whole_stream_digest_is_checked_when_the_only_shard_hash_matches(tmp_path):
    target = tmp_path / "shards"
    save_sharded_model_checkpoint(target, _packed())
    index = inspect_sharded_model_checkpoint(target)
    (entry,) = index["shards"]
    content = (target / entry["name"]).read_bytes()
    assert sha256(content).hexdigest() == entry["sha256"] == index["sha256"]
    manifest = json.loads(_index(target).read_bytes())
    manifest["sha256"] = sha256(content + b"x").hexdigest()
    _index(target).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Sharded checkpoint stream hash mismatch"):
        inspect_sharded_model_checkpoint(target)
    with pytest.raises(ValueError, match="Sharded checkpoint stream hash mismatch"):
        load_model_checkpoint(target, SharedShards())


def test_native_restore_rejects_trailing_bytes_listed_in_a_valid_single_shard(tmp_path):
    target = tmp_path / "shards"
    save_sharded_model_checkpoint(target, _packed())
    manifest = json.loads(_index(target).read_bytes())
    (entry,) = manifest["shards"]
    part = target / entry["name"]
    content = part.read_bytes() + b"x"
    digest = sha256(content).hexdigest()
    part.write_bytes(content)
    entry.update({"bytes": len(content), "sha256": digest})
    manifest.update({"checkpoint_bytes": len(content), "sha256": digest})
    _index(target).write_text(json.dumps(manifest))
    assert inspect_sharded_model_checkpoint(target)["checkpoint_bytes"] == len(content)
    with pytest.raises(
        ValueError, match="size does not match its declared tensor payload"
    ):
        load_model_checkpoint(target, SharedShards())


def test_file_save_reports_the_complete_digest_without_reading_back(
    tmp_path, monkeypatch
):
    model = _packed()
    destination = tmp_path / "head.qmc"
    with monkeypatch.context() as patch:

        def unexpected(*args, **kwargs):
            pytest.fail("The checkpoint was reopened to compute its digest")

        patch.setattr(checkpoint, "open", unexpected, raising=False)
        patch.setattr(Path, "read_bytes", unexpected)
        patch.setattr(checkpoint, "_CHUNK_SIZE", 19)
        identity = save_model_checkpoint(destination, model, overwrite=False)
    raw = destination.read_bytes()
    assert sha256(raw[:-32]).digest() == raw[-32:]
    assert identity == sha256(raw).hexdigest() and identity != raw[-32:].hex()
    assert save_model_checkpoint(destination, model) == identity
    model.table.add_(1)
    replacement = save_model_checkpoint(destination, model)
    assert (
        replacement != identity
        and replacement == sha256(destination.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("sharded", [False, True])
def test_restored_digest_identifies_the_consumed_bytes_after_replacement(
    sharded, tmp_path, monkeypatch
):
    packed = _packed()
    path = tmp_path / "weights"
    other = tmp_path / "new"
    save = save_sharded_model_checkpoint if sharded else save_model_checkpoint
    identity = save(path, packed)
    replacement = _packed()
    replacement.table.add_(51)
    different = save(other, replacement)
    assert identity != different
    original = checkpoint._restore_model
    completed = []

    def replace_after_restoration(*args, **kwargs):
        result = original(*args, **kwargs)
        path.rename(tmp_path / "old")
        other.rename(path)
        completed.append(True)
        return result

    template = SharedShards()
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_restore_model", replace_after_restoration)
        restored, observed = load_verified_model_checkpoint(path, template)
    assert completed == [True] and observed == identity
    assert torch.equal(restored.table, packed.table)
    assert load_verified_model_checkpoint(path, template)[1] == different
    assert restored.projection is restored.alias
    assert restored.head.weight is restored.embed.weight
    assert isinstance(template.projection, nn.Linear) and template.training


@pytest.mark.parametrize("api", [load_model_checkpoint, load_verified_model_checkpoint])
@pytest.mark.parametrize("sharded", [False, True])
def test_trusted_checkpoint_digest_refuses_another_valid_archive(
    api, sharded, tmp_path
):
    source = _packed()
    original = save_model_checkpoint(tmp_path / "original.qmc", source)
    source.table.add_(51)
    path = tmp_path / "replacement"
    save = save_sharded_model_checkpoint if sharded else save_model_checkpoint
    replacement = save(path, source)
    template = SharedShards()
    before = {k: v.clone() for k, v in template.state_dict().items()}
    with pytest.raises(ValueError, match="Checkpoint SHA-256 does not match"):
        api(path, template, expected_checkpoint_sha256=original)
    assert isinstance(template.projection, nn.Linear) and template.training
    assert all(torch.equal(v, before[k]) for k, v in template.state_dict().items())
    accepted = api(path, template, expected_checkpoint_sha256=replacement)
    if api is load_verified_model_checkpoint:
        accepted, actual = accepted
        assert actual == replacement
    assert torch.equal(accepted.table, source.table)


@pytest.mark.parametrize(
    "expected", ["", "x" * 64, "B" * 64, "1" * 63, "0" * 65, bytes(64), False]
)
def test_invalid_checkpoint_pin_fails_before_filesystem_access(tmp_path, expected):
    with pytest.raises(ValueError, match="lowercase checkpoint SHA-256"):
        load_model_checkpoint(
            tmp_path / "missing", None, expected_checkpoint_sha256=expected
        )


def test_shard_digest_mismatch_discards_all_temporary_parts(tmp_path, capsys):
    original = tmp_path / "in.qmc"
    digest = save_model_checkpoint(original, _packed())
    destination = tmp_path / "shards"
    args = [
        "shard-checkpoint",
        str(original),
        str(destination),
        "--max-shard-bytes",
        "127",
        "--expect-checkpoint-sha256",
    ]
    for invalid in ("!", original.read_bytes()[-32:].hex()):
        with pytest.raises(SystemExit) as failure:
            main([*args, invalid])
        assert failure.value.code == 2
        captured = capsys.readouterr()
        assert "SHA-256" in captured.err and not captured.out
        assert list(tmp_path.iterdir()) == [original]
        assert sha256(original.read_bytes()).hexdigest() == digest
    assert main([*args, digest]) == 0
    assert inspect_sharded_model_checkpoint(destination)["sha256"] == digest


def test_matching_outer_pin_never_overrides_a_bad_internal_checksum(tmp_path):
    original = tmp_path / "corrupt.qmc"
    destination = tmp_path / "parts"
    save_model_checkpoint(original, _packed())
    raw = bytearray(original.read_bytes())
    raw[-1] ^= 1
    original.write_bytes(raw)
    expected = sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="Checkpoint checksum mismatch"):
        load_model_checkpoint(
            original, SharedShards(), expected_checkpoint_sha256=expected
        )
    with pytest.raises(ValueError, match="Checkpoint checksum mismatch"):
        shard_model_checkpoint(
            original,
            destination,
            max_shard_bytes=97,
            expected_checkpoint_sha256=expected,
        )
    assert list(tmp_path.iterdir()) == [original]
