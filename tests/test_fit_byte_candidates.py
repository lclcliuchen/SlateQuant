"""Exercise every candidate on one local GPT-2 without reading later splits."""

import json
import runpy
from hashlib import sha256

import pytest

from slatequant import inspect_model_checkpoint


def test_fit_uses_only_calibration_and_all_eight_plans_restore(
    tmp_path, byte_examples, byte_decoder
):
    for role in ("ranking", "heldout", "validation", "train"):
        (byte_decoder / f"{role}.jsonl").unlink()
    out = tmp_path / "all"
    script = runpy.run_path(str(byte_examples / "fit_byte_candidates.py"))
    plans = script["PLANS"]
    report = script["pack"](
        byte_decoder,
        "gpt2",
        byte_decoder / "gpt2",
        out,
        names=plans,
        seed=109,
        progressive=True,
    )
    assert report["progressive"]
    assert len(report["candidates"]) == 8
    assert set(report["candidates"]) == set(plans)
    assert json.loads((out / "candidates.json").read_bytes()) == json.loads(
        json.dumps(report)
    )
    for name, entry in report["candidates"].items():
        folder = out / name
        weights = folder / "weights"
        fit = (folder / "fit.json").read_bytes()
        assert entry["fit_sha256"] == sha256(fit).hexdigest()
        details = json.loads(fit)
        assert details["storage"]["packed_tensor_bytes"] == entry["registered_bytes"]
        assert details["calibration"]["tokens"] == 256
        assert len(details["stages"]) == 2
        assert sum(entry["selected_methods"].values()) == entry["layers"] == 8
        assert entry["directory_bytes"] == sum(
            p.stat().st_size for p in weights.iterdir()
        )
        inventory = inspect_model_checkpoint(weights)
        for field in ("checkpoint_sha256", "tensor_bytes", "checkpoint_bytes"):
            assert inventory[field] == entry[field]
    entries = report["candidates"]
    assert entries["sparse"]["registered_bytes"] < entries["w4a4"]["registered_bytes"]
    assert entries["mixed"]["registered_bytes"] > entries["w4a4"]["registered_bytes"]
    assert entries["w4a4"]["checkpoint_sha256"] != entries["w4a8"]["checkpoint_sha256"]


def test_one_pass_uses_same_source_and_rejects_corrupted_fit_bytes(
    tmp_path, byte_examples, byte_decoder
):
    pack = runpy.run_path(str(byte_examples / "fit_byte_candidates.py"))["pack"]
    params = dict(names=["w4a4"], seed=4, progressive=False)
    out = tmp_path / "first"
    source = byte_decoder / "gpt2"
    pack(byte_decoder, "gpt2", source, out, **params)
    details = json.loads((out / "w4a4/fit.json").read_bytes())
    assert "stages" not in details
    with pytest.raises(FileExistsError):
        pack(byte_decoder, "gpt2", source, out, **params)
    (byte_decoder / "fit.jsonl").write_text(json.dumps([34] * 256))
    with pytest.raises(ValueError, match="payload"):
        pack(byte_decoder, "gpt2", source, tmp_path / "second", **params)
    assert not (tmp_path / "second").exists()


@pytest.mark.parametrize("names", [[], ["gptq", "gptq"], ["../w4a8"]])
def test_candidates_are_named_before_any_disk_access(byte_examples, tmp_path, names):
    script = runpy.run_path(str(byte_examples / "fit_byte_candidates.py"))
    with pytest.raises(ValueError, match="policies"):
        script["pack"](
            tmp_path, "gpt2", tmp_path, tmp_path, names=names, seed=3, progressive=True
        )
