"""Exercise the evaluation half of the decoder exchange on an installed CPU wheel."""

import json
import runpy
import shutil
from hashlib import sha256

import pytest


@pytest.fixture
def api(byte_examples):
    return runpy.run_path(str(byte_examples / "run_decoder_exchange.py"))


@pytest.fixture
def scored(api, tmp_path, byte_ranking):
    training, source, candidates, selection = byte_ranking
    directory = tmp_path / "gpt2"
    (directory / "transfer").mkdir(parents=True)
    shutil.copytree(source, directory / "transfer/restored")
    candidates.rename(directory / "candidates")
    picked = json.loads(selection.read_bytes())
    selected = {
        "selection_sha256": sha256(selection.read_bytes()).hexdigest(),
        "winner": picked["winner"],
        "model_sha256": picked["reference_sha256"],
        "checkpoint_sha256": picked["checkpoint_sha256"],
        "candidates_sha256": picked["candidates_sha256"],
        "excluded": picked["excluded"],
        "scored_policies": len(picked["scores"]),
    }
    selection.rename(directory / "selection.json")
    options = api["_settings"]({"gpt2": 80000}, 5, 10)
    report = api["_evaluate"](directory, training, selected, options)
    return directory, report, options


def test_assembled_evaluation_checks_pins_and_emits_fresh_artifacts(scored):
    directory, report, _ = scored
    picked = json.loads((directory / "selection.json").read_bytes())
    assert report["scored_targets"] == 511
    assert report["winner"] == picked["winner"]
    for name in ("evaluation", "trace", "drift"):
        path = directory / f"{name}.json"
        assert report[f"{name}_sha256"] == sha256(path.read_bytes()).hexdigest()
    drift = json.loads((directory / "drift.json").read_bytes())
    assert report["paired_circular_bootstrap"] == drift["paired_circular_bootstrap"]
    assert report["top1_agreement_count"] == drift["agreement"]
    assert report["mean_nll_delta"] == drift["mean_nll_delta"]


def test_existing_destination_rejected_before_optional_imports(api, tmp_path):
    with pytest.raises(FileExistsError):
        api["run"](
            tmp_path / "missing", tmp_path, budgets={"llama": 62000}, steps=2, seed=1
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options",
    [
        {"budgets": {}},
        {"budgets": {"unknown": 4096}},
        {"budgets": {"llama": True}},
        {"steps": 0},
        {"seed": 2**31},
    ],
)
def test_bad_exchange_settings_publish_nothing(api, tmp_path, options):
    args = {"budgets": {"gpt2": 80000}, "steps": 2, "seed": 3} | options
    with pytest.raises(ValueError):
        api["run"](tmp_path / "absent", tmp_path / "exchange", **args)
    assert not list(tmp_path.iterdir())


def test_reopen_scores_with_consistent_hash_and_direct_metrics(scored, byte_examples):
    validate = runpy.run_path(str(byte_examples / "check_decoder_exchange.py"))[
        "_scores"
    ]
    folder, entry, settings = scored
    validate(folder, entry, settings)
    for key in (
        "winner",
        "top1_correct",
        "candidates_sha256",
        "paired_circular_bootstrap",
    ):
        with pytest.raises(ValueError, match="Inconsistent"):
            validate(folder, entry | {key: None}, settings)
    path = folder / "trace.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        validate(folder, entry, settings)


def test_report_hash_is_required_before_reopening_files(tmp_path, byte_examples):
    validate = runpy.run_path(str(byte_examples / "check_decoder_exchange.py"))[
        "validate"
    ]
    path = tmp_path / "exchange.json"
    path.write_text(
        json.dumps(
            {
                "schema": "slatequant-decoder-exchange/1",
                "settings": {},
                "decoders": {"../other": {}},
            }
        )
    )
    for pin in ("0" * 64, None):
        with pytest.raises(ValueError, match="SHA-256"):
            validate(tmp_path, expected_sha256=pin)
    with pytest.raises(ValueError, match="Unknown exchange family"):
        validate(tmp_path, expected_sha256=sha256(path.read_bytes()).hexdigest())
