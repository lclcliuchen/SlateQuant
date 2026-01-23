"""Check TorchArchive handoff constraints without importing optional codecs."""

import hashlib
import runpy
from pathlib import Path

import pytest

recipe = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "transfer_stock_weights.py")
)
_options = dict(expected_model_sha256="0" * 64, budget=49152, compression="zlib")


def test_digest_spans_streaming_block_boundary(tmp_path):
    data = b"export" * 175000
    shard = tmp_path / "part"
    shard.write_bytes(data)
    assert recipe["_digest"](shard) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "overrides",
    [
        {"budget": True},
        {"budget": 0},
        {"compression": "lossy"},
        {"expected_model_sha256": ""},
    ],
)
def test_bad_arguments_do_not_read_weights_or_create_destination(tmp_path, overrides):
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        recipe["transfer"](tmp_path / "absent", out, **(_options | overrides))
    assert not out.exists()


def test_existing_receipt_is_never_overwritten(tmp_path):
    out = tmp_path / "previous"
    out.write_text("saved")
    with pytest.raises(FileExistsError):
        recipe["transfer"](tmp_path / "absent", out, **_options)
    assert out.read_text() == "saved"


def test_repartition_preserves_each_named_tensor_and_shared_heads():
    profile = {
        "payload_verified": True,
        "model_sha256": "a" * 64,
        "template": {"aliases": [["embedding.weight", "output.weight"]]},
        "safetensors": {"tensor_count": 2, "shards": 2},
    }
    pins = {"tensor_sha256": {"X": "b" * 64, "Y": "c" * 64}}
    rebuilt = profile | {"safetensors": {"tensor_count": 2, "shards": 1}}
    check = recipe["_check_exchange"]
    assert check(profile, rebuilt, pins, pins) == 2
    for delta in (
        {"payload_verified": False},
        {"model_sha256": "d" * 64},
        {"template": {"aliases": []}},
        {"safetensors": {"tensor_count": 3}},
    ):
        with pytest.raises(ValueError):
            check(profile, rebuilt | delta, pins, pins)
    with pytest.raises(ValueError, match="payloads"):
        swapped = {"tensor_sha256": {"X": "c" * 64, "Y": "b" * 64}}
        check(profile, rebuilt, pins, swapped)


def test_shard_must_hold_largest_tensor_before_archive_is_created(tmp_path):
    pytest.importorskip("safetensors.torch")
    tr = pytest.importorskip("transformers")
    model = tr.GPT2LMHeadModel(
        tr.GPT2Config(n_embd=16, n_layer=1, n_head=2, vocab_size=32, n_positions=8)
    )
    source = tmp_path / "source"
    model.save_pretrained(source, safe_serialization=True, max_shard_size=1200)
    report = recipe["inspect_stock_model"](source, verify_weights=True)
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="largest individual tensor"):
        recipe["transfer"](
            source,
            out,
            expected_model_sha256=report["model_sha256"],
            budget=report["safetensors"]["largest_tensor_bytes"] - 1,
            compression="raw",
        )
    with pytest.raises(ValueError, match="expected digest"):
        recipe["transfer"](source, out, **_options)
    assert not out.exists()
