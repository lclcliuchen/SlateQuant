"""Decode the independent width/value layout and exercise publication failures."""

import json
import struct
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    ProfileOrigin,
    load_input_profiles,
    profile_model_inputs,
    save_input_profiles,
)


@pytest.fixture
def profiles():
    net = nn.Sequential(nn.Linear(5, 3), nn.Linear(3, 1, bias=False))
    return profile_model_inputs(net, ("1", "0"), [torch.arange(25.0).reshape(5, 5)])


def test_deterministic_layout_and_publication_policy(tmp_path, profiles):
    path, other = tmp_path / "observed", tmp_path / "reordered"
    save_input_profiles(path, profiles, max_profile_bytes=96)
    save_input_profiles(other, dict(reversed(list(profiles.items()))))
    raw = path.read_bytes()
    assert raw == other.read_bytes()
    assert raw[:8] == b"QUIKAP01" and sha256(raw[:-32]).digest() == raw[-32:]
    end = 12 + int.from_bytes(raw[8:12], "little")
    manifest = json.loads(raw[12:end])
    assert [item["binding"]["name"] for item in manifest["layers"]] == ["0", "1"]
    actual = np.arange(25.0).reshape(5, 5)
    np.testing.assert_array_equal(np.frombuffer(raw, "<f4", 5, end), actual.max(0))
    np.testing.assert_array_equal(
        np.frombuffer(raw, "<f8", 5, end + 20), np.square(actual).sum(0)
    )
    assert len(raw) == end + 96 + 32
    assert load_input_profiles(path, max_profile_bytes=96) == profiles
    with pytest.raises(FileExistsError):
        save_input_profiles(path, {"0": profiles["0"]})
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="95-byte"):
        save_input_profiles(path, profiles, max_profile_bytes=95, overwrite=True)
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="95-byte"):
        load_input_profiles(path, max_profile_bytes=95)
    save_input_profiles(path, {"1": profiles["1"]}, overwrite=True)
    assert load_input_profiles(path) == {"1": profiles["1"]}
    assert set(tmp_path.iterdir()) == {path, other}


@pytest.mark.parametrize(
    "problem", ["magic", "partial", "manifest", "digest", "tail", "missing", "size"]
)
def test_incomplete_or_altered_archives_are_rejected(tmp_path, profiles, problem):
    path = tmp_path / "profiles"
    save_input_profiles(path, profiles)
    body = path.read_bytes()
    faults = {
        "magic": b"broken!!" + body[8:],
        "partial": body[:9],
        "manifest": body[:17],
        "digest": body[:-1] + bytes([body[-1] ^ 1]),
        "tail": body + b"more",
        "missing": body[:-10],
        "size": body[:8] + (2**32 - 1).to_bytes(4, "little") + body[12:],
    }
    path.write_bytes(faults[problem])
    with pytest.raises(ValueError, match="profile"):
        load_input_profiles(path)


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "key",
        "aliases",
        "calls",
        "name",
        "field",
        "geometry",
        "digest",
        "value",
    ],
)
def test_recomputed_checksum_cannot_override_profile_semantics(
    tmp_path, profiles, problem
):
    path = tmp_path / "profiles"
    save_input_profiles(path, profiles)
    raw = path.read_bytes()
    end = 12 + int.from_bytes(raw[8:12], "little")
    metadata = json.loads(raw[12:end])
    first = metadata["layers"][0]
    payload = raw[end:-32]
    if problem == "duplicate":
        metadata["layers"].append(first)
    elif problem == "aliases":
        first["binding"]["paths"].append("1")
    elif problem == "calls":
        first["calls"] = True
    elif problem == "name":
        first["binding"]["name"] = "alias"
    elif problem == "field":
        first["binding"]["module"] = "new"
    elif problem == "geometry":
        first["binding"]["inputs"] = 2**62
    elif problem == "digest":
        first["parameter_sha256"] = "unknown"
    elif problem == "value":
        payload = struct.pack("<f", float("nan")) + payload[4:]
    data = json.dumps(metadata).encode("ascii")
    if problem == "key":
        data = b'{"layers":[],' + data[1:]
    changed = b"QUIKAP01" + len(data).to_bytes(4, "little") + data + payload
    path.write_bytes(changed + sha256(changed).digest())
    with pytest.raises(ValueError):
        load_input_profiles(path)


def test_window_origin_round_trip_keeps_legacy_payload_unchanged(tmp_path, profiles):
    origin = ProfileOrigin("a" * 64, 8, ((7, 8),))
    scoped = {name: replace(item, origin=origin) for name, item in profiles.items()}
    plain, bound = tmp_path / "plain", tmp_path / "bound"
    save_input_profiles(plain, profiles)
    save_input_profiles(bound, scoped)
    assert load_input_profiles(plain) == profiles
    recovered = load_input_profiles(bound)
    assert recovered == scoped
    assert recovered["0"].origin is recovered["1"].origin

    def wire(path, magic):
        raw = path.read_bytes()
        assert raw[:8] == magic and sha256(raw[:-32]).digest() == raw[-32:]
        stop = 12 + int.from_bytes(raw[8:12], "little")
        return json.loads(raw[12:stop]), raw[stop:-32]

    old, old_values = wire(plain, b"QUIKAP01")
    current, new_values = wire(bound, b"QUIKAP02")
    assert current == {**old, "origin": origin.as_dict()}
    assert old_values == new_values


@pytest.mark.parametrize(
    "fault", ["version", "stripped", "different-role", "rows", "malformed", "injected"]
)
def test_origin_cannot_be_dropped_or_relabelled_by_a_header_mixup(
    tmp_path, profiles, fault
):
    path = tmp_path / "stats"
    origin = ProfileOrigin("a" * 64, 8, ((7, 8),))
    save_input_profiles(
        path, {name: replace(item, origin=origin) for name, item in profiles.items()}
    )
    raw = path.read_bytes()
    end = 12 + int.from_bytes(raw[8:12], "little")
    data = json.loads(raw[12:end])
    if fault == "version":
        magic = b"QUIKAP01"
    else:
        magic = b"QUIKAP02"
        if fault == "stripped":
            del data["origin"]
        elif fault == "different-role":
            data["origin"]["token_split_role"] = "held_out"
        elif fault == "rows":
            data["origin"]["window_ranges"] = [[7, 9]]
        elif fault == "malformed":
            data["origin"] = None
        else:
            data["layers"][0]["origin"] = data["origin"]
    blob = json.dumps(data).encode()
    changed = magic + len(blob).to_bytes(4, "little") + blob + raw[end:-32]
    path.write_bytes(changed + sha256(changed).digest())
    with pytest.raises(ValueError, match="profile"):
        load_input_profiles(path)


def test_decoder_bound_archive_round_trips_without_changing_statistical_payload(
    tmp_path, profiles
):
    scope = ProfileOrigin("a" * 64, 8, ((7, 8),), "d" * 64)
    values = {name: replace(item, origin=scope) for name, item in profiles.items()}
    path = tmp_path / "captured"
    save_input_profiles(path, values)
    raw = path.read_bytes()
    assert raw[:8] == b"QUIKAP03"
    end = 12 + int.from_bytes(raw[8:12], "little")
    assert json.loads(raw[12:end])["origin"] == scope.as_dict()
    assert sha256(raw[:-32]).digest() == raw[-32:]
    restored = load_input_profiles(path)
    assert restored == values
    assert restored["0"].origin is restored["1"].origin
    old = tmp_path / "legacy"
    save_input_profiles(old, profiles)
    plain = old.read_bytes()
    assert raw[end:-32] == plain[12 + int.from_bytes(plain[8:12], "little") : -32]


@pytest.mark.parametrize(
    "fault", ["missing", "null", "uppercase", "older-tag", "newer-tag", "extra"]
)
def test_recomputed_profile_checksum_cannot_relabel_decoder_scope(
    tmp_path, profiles, fault
):
    path = tmp_path / "scoped.ap"
    origin = ProfileOrigin("9" * 64, 8, ((0, 1),), "d" * 64)
    save_input_profiles(
        path, {name: replace(item, origin=origin) for name, item in profiles.items()}
    )
    raw = path.read_bytes()
    end = 12 + int.from_bytes(raw[8:12], "little")
    metadata = json.loads(raw[12:end])
    magic = raw[:8]
    if fault == "older-tag":
        magic = b"QUIKAP02"
    elif fault == "newer-tag":
        magic = b"QUIKAP04"
    elif fault == "extra":
        metadata["model_sha256"] = origin.model_sha256
    elif fault == "missing":
        del metadata["origin"]["model_sha256"]
    else:
        metadata["origin"]["model_sha256"] = None if fault == "null" else "D" * 64
    encoded = json.dumps(metadata).encode("ascii")
    forged = magic + len(encoded).to_bytes(4, "little") + encoded + raw[end:-32]
    path.write_bytes(forged + sha256(forged).digest())
    with pytest.raises(ValueError, match="profile"):
        load_input_profiles(path)
