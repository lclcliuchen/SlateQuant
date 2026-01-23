import errno
import json
import os
import stat
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from torch import nn

from slatequant import PackedProjection, checkpoint, plan_projection_bindings
from slatequant._shards import (
    ShardPublicationDurabilityError,
    inspect_sharded_model_checkpoint,
)


def _model_pair():
    dense = nn.Sequential(nn.Linear(8, 5)).eval()
    dense.register_buffer("threshold", torch.tensor(0.75, dtype=torch.float64))
    dense.register_buffer("empty", torch.empty((4, 0), dtype=torch.bfloat16))
    packed = deepcopy(dense)
    projection = PackedProjection.from_linear(dense[0], group_size=8)
    plan_projection_bindings(packed, {"0": projection}).apply()
    return dense, packed


def _replace_manifest(content, mutate):
    header_size = len(checkpoint._MAGIC) + checkpoint._LENGTH.size
    size = checkpoint._LENGTH.unpack(content[len(checkpoint._MAGIC) : header_size])[0]
    manifest = json.loads(content[header_size : header_size + size])
    mutate(manifest["tensors"][0])
    encoded = json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode(
        "ascii"
    )
    return (
        checkpoint._MAGIC
        + checkpoint._LENGTH.pack(len(encoded))
        + encoded
        + content[header_size + size :]
    )


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("short", "size does not match"),
        ("long", "size does not match"),
        ("dtype", "tensor dtype or shape schema"),
        ("shape", "tensor dtype or shape schema"),
    ],
)
def test_model_conversion_and_load_share_declared_payload_checks(
    tmp_path, issue, message
):
    _, packed = _model_pair()
    source, destination = tmp_path / "source.qmc", tmp_path / "shards"
    checkpoint.save_model_checkpoint(source, packed)
    content = source.read_bytes()[: -checkpoint._CHECKSUM_SIZE]
    if issue == "short":
        content = content[:-4]
    elif issue == "long":
        content += b"\0"
    elif issue == "dtype":
        content = _replace_manifest(
            content, lambda tensor: tensor.update(dtype="float24")
        )
    else:
        content = _replace_manifest(content, lambda tensor: tensor.update(shape=[True]))
    malformed = content + sha256(content).digest()
    source.write_bytes(malformed)

    def unexpected_template():
        pytest.fail("invalid manifest must be rejected before allocating its template")

    with pytest.raises(ValueError, match=message):
        checkpoint._load_owned_model_checkpoint(
            source, unexpected_template, max_tensor_bytes=1 << 20, max_shard_bytes=None
        )
    with pytest.raises(ValueError, match=message):
        checkpoint.shard_model_checkpoint(source, destination, max_shard_bytes=127)
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == malformed


def test_convert_preserves_checkpoint_bytes_and_loaded_outputs(tmp_path):
    dense, packed = _model_pair()
    source, destination = tmp_path / "source.qmc", tmp_path / "shards"
    checkpoint.save_model_checkpoint(source, packed)
    checkpoint.shard_model_checkpoint(source, destination, max_shard_bytes=127)
    index = inspect_sharded_model_checkpoint(destination)
    assert (
        b"".join(
            (destination / shard["name"]).read_bytes() for shard in index["shards"]
        )
        == source.read_bytes()
    )
    restored = checkpoint.load_model_checkpoint(destination, dense)
    assert restored.threshold.item() == packed.threshold.item()
    assert restored.empty.shape == packed.empty.shape
    sample = torch.linspace(-1, 1, 8).reshape(1, 8)
    torch.testing.assert_close(restored(sample), packed(sample), atol=0, rtol=0)


@pytest.mark.skipif(
    sys.platform != "darwin" and not sys.platform.startswith("linux"),
    reason="checks POSIX exclusive publication with directory fsync",
)
@pytest.mark.parametrize("operation", ["save", "convert"])
@pytest.mark.parametrize("phase", ["staging", "published"])
def test_shard_sync_failures_report_whether_directory_was_published(
    tmp_path, monkeypatch, operation, phase
):
    dense, packed = _model_pair()
    destination = tmp_path / "shards"
    source = tmp_path / "source.qmc"
    if operation == "convert":
        checkpoint.save_model_checkpoint(source, packed)

    def publish():
        if operation == "save":
            checkpoint.save_sharded_model_checkpoint(
                destination, packed, max_shard_bytes=127
            )
        else:
            checkpoint.shard_model_checkpoint(source, destination, max_shard_bytes=127)

    parent = tmp_path.stat()
    real_sync = os.fsync
    failures = []

    def fsync(descriptor):
        current = os.fstat(descriptor)
        is_parent = (current.st_dev, current.st_ino) == (parent.st_dev, parent.st_ino)
        if stat.S_ISDIR(current.st_mode) and is_parent == (phase == "published"):
            failures.append(destination.exists())
            raise OSError(errno.EIO, "injected directory sync failure")
        real_sync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fsync)
        with pytest.raises(OSError) as failed:
            publish()
    assert failed.value.errno == errno.EIO
    assert not list(tmp_path.glob(".slatequant-shards-*"))
    if phase == "staging":
        assert failures == [False]
        assert not destination.exists()
        assert not isinstance(failed.value, ShardPublicationDurabilityError)
        publish()
    else:
        assert failures == [True]
        assert isinstance(failed.value, ShardPublicationDurabilityError)
        assert Path(failed.value.filename) == destination
        assert "published but durability is unconfirmed" in str(failed.value)
        assert failed.value.__cause__.errno == errno.EIO
        with pytest.raises(FileExistsError):
            publish()
    assert len(inspect_sharded_model_checkpoint(destination)["shards"]) > 1
    restored = checkpoint.load_model_checkpoint(destination, dense)
    sample = torch.linspace(-1, 1, 8).reshape(1, 8)
    torch.testing.assert_close(restored(sample), packed(sample), atol=0, rtol=0)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires a POSIX named pipe")
def test_checkpoint_inputs_reject_named_pipes_before_reading_headers(
    tmp_path, monkeypatch
):
    fifo = tmp_path / "stream"
    destination = tmp_path / "parts"
    os.mkfifo(fifo)
    previous = os.open
    opens = []

    def observe(path, flags, *args, **kwargs):
        if Path(path) == fifo:
            assert flags & os.O_NONBLOCK
            opens.append(flags)
        return previous(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", observe)
    with pytest.raises(ValueError, match="regular file"):
        checkpoint.load_model_checkpoint(fifo, None)
    with pytest.raises(ValueError, match="regular file"):
        checkpoint.shard_model_checkpoint(fifo, destination, max_shard_bytes=97)
    assert len(opens) == 2 and not destination.exists()
