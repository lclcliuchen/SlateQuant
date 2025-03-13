"""Bounded sequential storage for an intact QUIK checkpoint byte stream."""

import ctypes
import errno
import json
import os
import sys
from contextlib import contextmanager
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory

from .archive import _unique_object

_SCHEMA = "quik-sharded-model/1"
_INDEX = "manifest.json"
_INDEX_LIMIT = 4 << 20
_MAX_SHARDS = 16_384
_DEFAULT_SHARD_BYTES = 1 << 30
_IO_BYTES = 1 << 20


class ShardPublicationDurabilityError(OSError):
    """A shard directory was published before syncing its parent failed."""


def _shard_limit(size):
    if type(size) is not int or size <= 0:
        raise ValueError("Maximum checkpoint shard size must be a positive integer")
    return size


def _name(index):
    return f"part-{index + 1:05d}.qmc"


def _valid_hash(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_index(index):
    if (
        not isinstance(index, dict)
        or set(index)
        != {"schema", "checkpoint_bytes", "shard_bytes", "sha256", "shards"}
        or index["schema"] != _SCHEMA
    ):
        raise ValueError("Unsupported QUIK sharded checkpoint schema")
    size, capacity = index["checkpoint_bytes"], index["shard_bytes"]
    entries = index["shards"]
    if (
        type(size) is not int
        or size <= 0
        or type(capacity) is not int
        or capacity <= 0
        or not _valid_hash(index["sha256"])
        or not isinstance(entries, list)
        or not 1 <= len(entries) <= _MAX_SHARDS
        or len(entries) != (size + capacity - 1) // capacity
    ):
        raise ValueError("Invalid sharded checkpoint inventory")
    for pos, entry in enumerate(entries):
        expected = min(capacity, size - pos * capacity)
        if (
            not isinstance(entry, dict)
            or set(entry) != {"name", "bytes", "sha256"}
            or entry["name"] != _name(pos)
            or type(entry["bytes"]) is not int
            or entry["bytes"] != expected
            or not _valid_hash(entry["sha256"])
        ):
            raise ValueError(f"Invalid checkpoint shard record at position {pos + 1}")


def _open_part(directory, name):
    if not isinstance(directory, int):
        path = directory / name
        expected = path.lstat()
        if not S_ISREG(expected.st_mode):
            raise ValueError(f"Checkpoint entry {name!r} must be a regular file")
        stream = path.open("rb")
        actual = os.fstat(stream.fileno())
        if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
            stream.close()
            raise ValueError(f"Checkpoint entry {name!r} changed during opening")
        return stream
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(name, flags, dir_fd=directory)
    try:
        if not S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"Checkpoint entry {name!r} must be a regular file")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


class _ShardReader:
    def __init__(self, directory, index):
        self.directory = directory
        self.index = index
        self.entries = iter(index["shards"])
        self.stream = None
        self.offset = 0
        self.remaining = 0
        self.total_digest = sha256()

    def tell(self):
        return self.offset

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def _start(self):
        entry = next(self.entries)
        current = _open_part(self.directory, entry["name"])
        if os.fstat(current.fileno()).st_size != entry["bytes"]:
            current.close()
            raise ValueError(f"Invalid size for checkpoint shard {entry['name']!r}")
        self.stream = current
        self.entry = entry
        self.remaining = entry["bytes"]
        self.part_digest = sha256()

    def _finish(self):
        if self.stream.read(1):
            raise ValueError(
                f"Checkpoint shard {self.entry['name']!r} grew during reading"
            )
        self.close()
        if not compare_digest(self.part_digest.hexdigest(), self.entry["sha256"]):
            raise ValueError(
                f"Checkpoint shard hash mismatch for {self.entry['name']!r}"
            )
        if self.offset == self.index["checkpoint_bytes"] and not compare_digest(
            self.total_digest.hexdigest(), self.index["sha256"]
        ):
            raise ValueError("Sharded checkpoint stream hash mismatch")

    def readinto(self, buffer):
        buffer = memoryview(buffer).cast("B")
        wanted = min(len(buffer), self.index["checkpoint_bytes"] - self.offset)
        received = 0
        while received < wanted:
            if self.stream is None:
                self._start()
            end = min(received + self.remaining, wanted)
            part = buffer[received:end]
            count = self.stream.readinto(part)
            if count != len(part):
                raise ValueError(f"Truncated checkpoint shard {self.entry['name']!r}")
            self.part_digest.update(part)
            self.total_digest.update(part)
            self.offset += count
            self.remaining -= count
            received += count
            if self.remaining == 0:
                self._finish()
        return received

    def read(self, size):
        data = bytearray(min(size, self.index["checkpoint_bytes"] - self.offset))
        self.readinto(data)
        return bytes(data)


@contextmanager
def _open_shards(path, max_shard_bytes=None):
    maximum = None if max_shard_bytes is None else _shard_limit(max_shard_bytes)
    if os.name == "posix":
        directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    else:
        directory = Path(path)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Sharded checkpoint path must be a real directory")
    try:
        with _open_part(directory, _INDEX) as stream:
            encoded = stream.read(_INDEX_LIMIT + 1)
        if len(encoded) > _INDEX_LIMIT:
            raise ValueError("Sharded checkpoint inventory exceeds the supported size")
        try:
            index = json.loads(
                encoded.decode("ascii"), object_pairs_hook=_unique_object
            )
        except (ValueError, RecursionError) as error:
            raise ValueError("Invalid sharded checkpoint inventory JSON") from error
        _validate_index(index)
        entries = index["shards"]
        if maximum is not None and any(entry["bytes"] > maximum for entry in entries):
            raise ValueError("Checkpoint shard exceeds the configured byte limit")
        expected = {_INDEX, *(entry["name"] for entry in entries)}
        if set(os.listdir(directory)) != expected:
            raise ValueError("Checkpoint directory entries do not match its inventory")
        for entry in entries:
            observed = (
                os.stat(entry["name"], dir_fd=directory, follow_symlinks=False)
                if isinstance(directory, int)
                else (directory / entry["name"]).lstat()
            )
            if not S_ISREG(observed.st_mode) or observed.st_size != entry["bytes"]:
                raise ValueError(
                    f"Invalid file or size for checkpoint shard {entry['name']!r}"
                )
        reader = _ShardReader(directory, index)
        try:
            yield reader, len(encoded)
        finally:
            reader.close()
    finally:
        if isinstance(directory, int):
            os.close(directory)


class _ShardWriter:
    def __init__(self, path, capacity):
        self.path = path
        self.capacity = capacity
        self.stream = None
        self.offset = 0
        self.entries = []
        self.total_digest = sha256()

    def _start(self):
        self.name = _name(len(self.entries))
        self.stream = (self.path / self.name).open("xb")
        self.part_bytes = 0
        self.part_digest = sha256()

    def finish(self):
        if self.stream is not None:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.stream.close()
            self.stream = None
            self.entries.append(
                {
                    "name": self.name,
                    "bytes": self.part_bytes,
                    "sha256": self.part_digest.hexdigest(),
                }
            )

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def write(self, data):
        view = memoryview(data).cast("B")
        start = 0
        while start < len(view):
            if self.stream is None:
                self._start()
            end = min(len(view), start + self.capacity - self.part_bytes)
            chunk = view[start:end]
            self.stream.write(chunk)
            self.offset += len(chunk)
            self.part_bytes += len(chunk)
            self.part_digest.update(chunk)
            self.total_digest.update(chunk)
            start = end
            if self.part_bytes == self.capacity:
                self.finish()
        return len(view)


def _sync_directory(path):
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_new_directory(stage, destination):
    if os.name == "nt":
        os.rename(stage, destination)
        return
    if sys.platform == "darwin":
        # Darwin <sys/stdio.h>: RENAME_EXCL.
        symbol, flags = "renameatx_np", 0x00000004
    elif sys.platform.startswith("linux"):
        # Linux <linux/fs.h>: RENAME_NOREPLACE.
        symbol, flags = "renameat2", 1
    else:
        raise OSError(
            errno.ENOTSUP,
            "Atomic exclusive checkpoint publication is unavailable",
            destination,
        )
    try:
        rename = getattr(ctypes.CDLL(None, use_errno=True), symbol)
    except (AttributeError, OSError) as error:
        raise OSError(
            errno.ENOTSUP,
            f"Atomic exclusive checkpoint publication requires {symbol}",
            destination,
        ) from error
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if rename(
            directory,
            os.fsencode(stage.name),
            directory,
            os.fsencode(destination.name),
            flags,
        ):
            number = ctypes.get_errno()
            if number in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(
                    errno.EEXIST, "Checkpoint directory already exists", destination
                )
            message = os.strerror(number)
            if number in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
                message = f"Atomic exclusive checkpoint publication failed: {message}"
            raise OSError(number, message, stage, None, destination)
        try:
            os.fsync(directory)
        except OSError as error:
            raise ShardPublicationDurabilityError(
                error.errno,
                "Checkpoint directory was published but durability is unconfirmed "
                "because its parent directory could not be synced",
                destination,
            ) from error
    finally:
        os.close(directory)


def _write_shards(path, size, capacity, write):
    capacity = _shard_limit(capacity)
    if (size + capacity - 1) // capacity > _MAX_SHARDS:
        raise ValueError("Checkpoint would exceed the maximum shard count")
    destination = Path(path)
    if os.path.lexists(destination):
        raise FileExistsError(f"Checkpoint directory already exists: {destination}")
    with TemporaryDirectory(dir=destination.parent, prefix=".quik-shards-") as folder:
        stage = Path(folder)
        writer = _ShardWriter(stage, capacity)
        try:
            write(writer)
            writer.finish()
        finally:
            writer.close()
        if writer.offset != size:
            raise ValueError(
                "Sharded output differs from the checked checkpoint byte size"
            )
        index = {
            "schema": _SCHEMA,
            "checkpoint_bytes": size,
            "shard_bytes": capacity,
            "sha256": writer.total_digest.hexdigest(),
            "shards": writer.entries,
        }
        encoded = json.dumps(index, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
        with (stage / _INDEX).open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(stage)
        _publish_new_directory(stage, destination)


def inspect_sharded_model_checkpoint(path, *, max_shard_bytes=None):
    """Verify the complete shard inventory and return block sizes and SHA-256 hashes."""
    with _open_shards(path, max_shard_bytes) as (stream, index_bytes):
        buffer = bytearray(_IO_BYTES)
        while stream.readinto(buffer):
            pass
        return {
            **stream.index,
            "index_bytes": index_bytes,
            "directory_file_bytes": stream.index["checkpoint_bytes"] + index_bytes,
        }
