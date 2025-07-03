"""Read only regular members of local model and data directories."""

import os
from contextlib import contextmanager
from pathlib import Path
from stat import S_ISREG


@contextmanager
def _local_directory(path, label):
    if os.name == "posix":
        directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    else:
        directory = Path(path)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"{label} path must be a real directory")
    try:
        yield directory
    finally:
        if isinstance(directory, int):
            os.close(directory)


def _open_regular_member(directory, name, label):
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or any(ch in name for ch in ("/", "\\", ":", "\x00"))
    ):
        raise ValueError(f"Invalid {label} member name")
    if not isinstance(directory, int):
        path = directory / name
        expected = path.lstat()
        if not S_ISREG(expected.st_mode):
            raise ValueError(f"{label} entry {name!r} must be a regular file")
        stream = path.open("rb")
        actual = os.fstat(stream.fileno())
        if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
            stream.close()
            raise ValueError(f"{label} entry {name!r} changed during opening")
        return stream
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(name, flags, dir_fd=directory)
    try:
        if not S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"{label} entry {name!r} must be a regular file")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise
