"""Bounded input for local plain and gzip-compressed document files."""

import gzip
import os
import sys
import zlib
from contextlib import contextmanager
from hashlib import sha256
from stat import S_ISREG

from .model_calibration import _positive_integer

_DEFAULT_CORPUS_BYTES = 1 << 30


def _revision(stream):
    info = os.fstat(stream.fileno())
    if not S_ISREG(info.st_mode):
        raise ValueError("A text corpus must be a regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _DocumentBytes:
    def __init__(self, stream, maximum, compressed):
        self._input = gzip.GzipFile(fileobj=stream, mode="rb") if compressed else stream
        self._limit = maximum
        self._digest = sha256()
        self.compression = "gzip" if compressed else "none"
        self.size = 0
        self.lines = 0

    @property
    def sha256(self):
        """Hash of consumed bytes after decompression and before text decoding."""
        return self._digest.hexdigest()

    def readline(self, width):
        remaining = self._limit - self.size
        try:
            raw = self._input.readline(min(width, remaining + 1, sys.maxsize))
        except (EOFError, gzip.BadGzipFile, zlib.error) as error:
            raise ValueError("Incomplete or invalid gzip corpus") from error
        if len(raw) > remaining:
            raise ValueError("Corpus exceeds the uncompressed byte limit")
        if raw:
            self._digest.update(raw)
            self.size += len(raw)
            self.lines += 1
        return raw

    def close(self):
        if self.compression == "gzip":
            self._input.close()


def _open_local(name, flags):
    return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))


@contextmanager
def _open_corpus(path, max_input_bytes):
    maximum = _positive_integer(max_input_bytes, "Corpus byte limit")
    with open(os.fspath(path), "rb", opener=_open_local) as stream:
        initial = _revision(stream)
        source = _DocumentBytes(stream, maximum, stream.peek(2).startswith(b"\x1f\x8b"))
        try:
            yield source
            if _revision(stream) != initial:
                raise ValueError("Text corpus changed during reading")
        finally:
            source.close()
