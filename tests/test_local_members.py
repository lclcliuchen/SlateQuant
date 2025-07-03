import os

import pytest

from quik._members import _local_directory, _open_regular_member


@pytest.mark.parametrize(
    "name", ["", None, ".", "..", "a/b", "a\\b", "C:x", b"data", "a\0b"]
)
def test_members_are_one_portable_name(tmp_path, name):
    with pytest.raises(ValueError, match="member name"):
        _open_regular_member(tmp_path, name, "Partition")


def test_handle_and_path_fallback_see_the_same_bytes(tmp_path):
    (tmp_path / "item").write_bytes(b"row")
    with _local_directory(tmp_path, "Data") as directory:
        for base in (directory, tmp_path):
            with _open_regular_member(base, "item", "Data") as stream:
                assert stream.read() == b"row"
            assert stream.closed
    if isinstance(directory, int):
        with pytest.raises(OSError):
            os.fstat(directory)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file types")
def test_symlink_fifo_and_directory_members_are_never_read(tmp_path):
    (tmp_path / "actual").write_bytes(b"row")
    (tmp_path / "link").symlink_to("actual")
    os.mkfifo(tmp_path / "channel")
    (tmp_path / "nested").mkdir()
    with _local_directory(tmp_path, "Test") as directory:
        for name in ("link", "channel", "nested"):
            for base in (directory, tmp_path):
                with pytest.raises((OSError, ValueError)):
                    _open_regular_member(base, name, "Test")


@pytest.mark.skipif(os.name != "posix", reason="directory descriptors")
def test_directory_descriptor_tracks_original_after_rename(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "item").write_bytes(b"first")
    with _local_directory(source, "Test") as directory:
        source.rename(tmp_path / "previous")
        source.mkdir()
        (source / "item").write_bytes(b"second")
        with _open_regular_member(directory, "item", "Test") as stream:
            assert stream.read() == b"first"
