"""Verify packed checkpoint accounting even if descriptions are rewritten."""

import json
import runpy
from hashlib import sha256

import pytest


@pytest.fixture
def exported(tmp_path, byte_examples, byte_decoder):
    folder = tmp_path / "candidates"
    pack = runpy.run_path(str(byte_examples / "fit_byte_candidates.py"))["pack"]
    pack(
        byte_decoder,
        "gpt2",
        byte_decoder / "gpt2",
        folder,
        names=("mixed", "sparse"),
        seed=15,
        progressive=True,
    )
    checker = runpy.run_path(str(byte_examples / "check_byte_candidates.py"))["check"]
    return folder, checker


def test_verified_digest_matches_exact_file_and_counts_every_shard(exported):
    folder, check = exported
    path = folder / "candidates.json"
    report, digest = check(folder)
    assert digest == sha256(path.read_bytes()).hexdigest()
    assert report["candidates"]["mixed"]["layers"] == 8
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        check(folder, expected_sha256=digest)
    (folder / "mixed/weights/outdated.qmc").write_bytes(b"orphan")
    with pytest.raises(ValueError, match="directory entries"):
        check(folder)


def test_resealed_fit_record_is_compared_to_the_live_projections(exported):
    folder, check = exported
    index = folder / "candidates.json"
    fit = folder / "sparse/fit.json"
    original = json.loads(index.read_bytes())
    data = json.loads(fit.read_bytes())
    layer = next(iter(data["layers"].values()))
    layer["shape"]["bits"] = 8
    fit.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fit digest"):
        check(folder)
    original["candidates"]["sparse"]["fit_sha256"] = sha256(
        fit.read_bytes()
    ).hexdigest()
    index.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="stored shape"):
        check(folder)


def test_byte_totals_and_method_counts_are_recomputed_separately(exported):
    folder, check = exported
    index = folder / "candidates.json"
    original = index.read_bytes()
    for key in (
        "checkpoint_bytes",
        "layers",
        "directory_bytes",
        "registered_bytes",
        "tensor_bytes",
        "selected_methods",
        "plan",
        "checkpoint_sha256",
    ):
        report = json.loads(original)
        report["candidates"]["mixed"][key] = None
        index.write_text(json.dumps(report))
        with pytest.raises(ValueError, match="Inconsistent"):
            check(folder)


def test_only_declared_policies_resolve_to_subdirectories(exported):
    folder, check = exported
    index = folder / "candidates.json"
    report = json.loads(index.read_bytes())
    report["candidates"]["../unknown"] = report["candidates"].pop("mixed")
    index.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Unknown packing policy"):
        check(folder)
