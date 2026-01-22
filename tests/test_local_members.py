import os

import pytest

from slatequant._members import (
    _local_directory,
    _open_child_member,
    _open_regular_member,
)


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


@pytest.mark.parametrize("child", ["", ".", "..", "x/y", "x\\y", "x:", "x.", "x "])
def test_child_directory_is_a_single_unambiguous_component(tmp_path, child):
    with pytest.raises(ValueError):
        _open_child_member(tmp_path, child, "payload", "Test")


def test_child_file_outlives_parent_handles(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/payload").write_bytes(b"shard")
    with _local_directory(tmp_path, "Test") as directory:
        stream = _open_child_member(directory, "data", "payload", "Test")
    with stream:
        assert stream.read() == b"shard"
    with _open_child_member(tmp_path, "data", "payload", "Test") as stream:
        assert stream.read() == b"shard"
    with pytest.raises(ValueError):
        _open_child_member(tmp_path, "data", "../payload", "Test")


@pytest.mark.skipif(os.name != "posix", reason="local link semantics")
def test_links_at_both_depths_are_rejected(tmp_path):
    real = tmp_path / "actual"
    real.mkdir()
    (real / "weights").write_bytes(b"payload")
    (real / "alias").symlink_to("weights")
    (tmp_path / "current").symlink_to("actual", target_is_directory=True)
    with _local_directory(tmp_path, "Test") as directory:
        for base in (directory, tmp_path):
            for child, member in (("current", "weights"), ("actual", "alias")):
                with pytest.raises((ValueError, OSError)):
                    _open_child_member(base, child, member, "Test")


def test_path_mode_closes_stream_if_parent_changes(tmp_path, monkeypatch):
    from slatequant import _members

    parent = tmp_path / "data"
    parent.mkdir()
    (parent / "file").write_bytes(b"text")
    original = _members._open_regular_member
    streams = []

    def swap(folder, name, label):
        # Replace before opening the leaf, also valid on hosts that lock open files.
        parent.rename(tmp_path / "old")
        parent.mkdir()
        (parent / name).write_bytes(b"other")
        stream = original(folder, name, label)
        streams.append(stream)
        return stream

    monkeypatch.setattr(_members, "_open_regular_member", swap)
    with pytest.raises(ValueError, match="changed during opening"):
        _open_child_member(tmp_path, "data", "file", "Test")
    assert len(streams) == 1 and streams[0].closed
