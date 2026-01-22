"""Read only regular members of local model and data directories."""

import os
from contextlib import contextmanager
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISDIR, S_ISREG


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


def _check_name(name, label):
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or any(ch in name for ch in ("/", "\\", ":", "\x00"))
    ):
        raise ValueError(f"Invalid {label} member name")


def _open_child_member(directory, child, name, label):
    """Open one file below a single real subdirectory of a local root."""
    _check_name(child, label)
    if child.rstrip(" .") != child:
        raise ValueError(f"Invalid {label} directory name")
    if isinstance(directory, int):
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        parent = os.open(child, flags, dir_fd=directory)
        try:
            return _open_regular_member(parent, name, label)
        finally:
            os.close(parent)
    path = directory / child
    expected = path.lstat()
    if not S_ISDIR(expected.st_mode) or (
        getattr(expected, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"{label} entry {child!r} must be a real directory")
    stream = _open_regular_member(path, name, label)
    try:
        if not os.path.samestat(path.lstat(), expected):
            raise ValueError(f"{label} directory {child!r} changed during opening")
        return stream
    except BaseException:
        stream.close()
        raise


def _open_regular_member(directory, name, label):
    _check_name(name, label)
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
