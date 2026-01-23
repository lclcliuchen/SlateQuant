"""Full-stream activation statistics for local decoder layers."""

import json
from dataclasses import replace

import pytest
import torch

from slatequant import (
    LayerCalibrationOptions,
    ProfileOrigin,
    StockBlockPlan,
    TokenSplit,
    inspect_stock_model,
    load_model_checkpoint,
    load_stock_model,
    merge_input_profiles,
    pack_stock_checkpoint,
    profile_stock_inputs,
    rank_profile_columns,
    split_token_documents,
)

_QUERY = "model.layers.0.self_attn.q_proj"
_DOWN = "model.layers.0.mlp.down_proj"


@pytest.fixture
def corpus(tmp_path):
    documents = tmp_path / "tokens.jsonl"
    prompt = {"tokens": [1, 2, 3, 4, 5], "score_mask": [False] * 5}
    documents.write_text(json.dumps(prompt) + "\n[6, 7]\n", encoding="utf-8")
    return documents


def test_decoder_profiles_capture_all_token_rows_and_tail_windows(decoder, corpus):
    profiles = profile_stock_inputs(decoder, corpus, context_size=3)
    assert len(profiles) == 7
    assert {p.rows for p in profiles.values()} == {7}
    assert {p.calls for p in profiles.values()} == {3}
    subset = profile_stock_inputs(decoder, corpus, context_size=3, layers=[_DOWN])
    assert subset == {_DOWN: profiles[_DOWN]}
    assert profiles == profile_stock_inputs(decoder, corpus, context_size=3, blocks=[0])

    model = load_stock_model(decoder)
    seen = []
    hook = model.get_submodule(_DOWN).register_forward_pre_hook(
        lambda module, args: seen.append(args[0].detach().flatten(0, 1))
    )
    try:
        with torch.no_grad():
            for ids in [[1, 2, 3], [4, 5], [6, 7]]:
                model(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        hook.remove()
    values = torch.cat(seen)
    torch.testing.assert_close(profiles[_DOWN].peaks, values.abs().amax(0))
    torch.testing.assert_close(
        profiles[_DOWN].square_sums, values.double().square().sum(0)
    )


@pytest.mark.parametrize("blocks", [None, [0]])
def test_smoothing_selection_matches_a_filtered_full_pass(decoder, corpus, blocks):
    from slatequant import inspect_stock_smoothing

    plan = inspect_stock_smoothing(decoder, blocks=blocks)
    all_layers = profile_stock_inputs(decoder, corpus, context_size=3, blocks=blocks)
    selected = profile_stock_inputs(
        decoder,
        corpus,
        context_size=3,
        blocks=blocks,
        smoothing_only=True,
        max_profile_bytes=plan.profile_bytes,
    )
    assert selected == {name: all_layers[name] for name in plan.layers}
    assert plan.profile_bytes < sum(p.payload_bytes for p in all_layers.values())
    assert all(p.calls == 3 and p.rows == 7 for p in selected.values())
    with pytest.raises(ValueError, match="require"):
        profile_stock_inputs(
            decoder,
            corpus,
            context_size=3,
            blocks=blocks,
            smoothing_only=True,
            max_profile_bytes=plan.profile_bytes - 1,
        )


def test_smoothing_selection_requires_whole_groups():
    with pytest.raises(ValueError, match="block selection"):
        profile_stock_inputs(
            "missing", "missing", context_size=3, layers=[_QUERY], smoothing_only=True
        )
    with pytest.raises(TypeError, match="boolean"):
        profile_stock_inputs("missing", "missing", context_size=3, smoothing_only=1)


def test_decoder_profile_limit_stops_before_next_document(decoder, corpus):
    corpus.write_bytes(corpus.read_bytes() + b"invalid\n")
    subset = profile_stock_inputs(
        decoder,
        corpus,
        layers=[_QUERY],
        context_size=4,
        max_windows=3,
        max_profile_bytes=16 * 12,
    )
    assert subset[_QUERY].rows == 7
    with pytest.raises(ValueError):
        profile_stock_inputs(decoder, corpus, context_size=4, max_windows=4)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"layers": [_QUERY], "blocks": [0]}, "Choose"),
        ({"layers": []}, "at least one"),
        ({"layers": [_QUERY, _QUERY]}, "distinct"),
        ({"blocks": [1]}, "last index"),
        ({"layers": ["lm_head"]}, "backbone"),
        ({"layers": ["model.unknown"]}, "Unknown"),
        ({"max_profile_bytes": 16 * 12 - 1, "layers": [_QUERY]}, "require 192"),
        ({"context_size": 33}, "model limit"),
        ({"max_windows": 0}, "window limit"),
    ],
)
def test_profile_selection_precedes_corpus_io(decoder, tmp_path, options, error):
    with pytest.raises(ValueError, match=error):
        profile_stock_inputs(
            decoder, tmp_path / "missing", **{"context_size": 3, **options}
        )


def test_precomputed_profile_controls_columns_independently_of_fit_stream(
    decoder, corpus, tmp_path
):
    profiles = profile_stock_inputs(decoder, corpus, context_size=4, layers=[_DOWN])
    model = load_stock_model(decoder)
    columns = rank_profile_columns(model, profiles, fraction=0.125, metric="rms")[_DOWN]
    fit = tmp_path / "fit.jsonl"
    fit.write_bytes(b"[11, 12, 13, 14]\n")
    options = LayerCalibrationOptions(group_size=8, keep_fraction=0.125)
    actual = tmp_path / "actual"
    report = pack_stock_checkpoint(
        decoder,
        fit,
        actual,
        layers={_DOWN: options},
        context_size=4,
        max_rows=3,
        input_profiles=profiles,
        profile_metric="rms",
    )
    assert report["calibration"]["tokens"] == 4
    assert report["input_profiles"] == {
        "metric": "rms",
        "layers": {
            _DOWN: {
                "rows": 7,
                "calls": 3,
                "parameter_sha256": profiles[_DOWN].parameter_sha256,
            }
        },
    }
    summary = report["layers"][_DOWN]
    assert summary["sampled_rows"] == 3
    assert summary["residual_selection"] == "fixed"
    assert summary["residual_columns"] == columns
    expected = tmp_path / "selected"
    fixed = LayerCalibrationOptions(group_size=8, residual_columns=columns)
    manual = pack_stock_checkpoint(
        decoder,
        fit,
        expected,
        layers={_DOWN: fixed},
        context_size=4,
        max_rows=3,
    )
    assert "input_profiles" not in manual
    assert actual.read_bytes() == expected.read_bytes()


def test_profiled_block_restores_all_residual_columns(decoder, corpus, tmp_path):
    profiles = profile_stock_inputs(decoder, corpus, context_size=7)
    dense = load_stock_model(decoder)
    expected = rank_profile_columns(dense, profiles, 2, metric="weighted-peak")
    path = tmp_path / "shards"
    report = pack_stock_checkpoint(
        decoder,
        corpus,
        path,
        layers=StockBlockPlan(LayerCalibrationOptions(keep=2)),
        context_size=3,
        progressive=True,
        input_profiles=profiles,
        max_shard_bytes=4096,
    )
    assert report["input_profiles"]["metric"] == "weighted-peak"
    assert report["storage"]["format"] == "sharded"
    packed = load_model_checkpoint(path, dense)
    assert {
        name: tuple(packed.get_submodule(name).residual_columns.tolist())
        for name in profiles
    } == expected


@pytest.mark.parametrize(
    ("metric", "present", "reason"),
    [
        ("rms", False, "requires input"),
        ("unknown", True, "Expected peak"),
        ("peak", True, "Missing input"),
    ],
)
def test_profile_pack_rejects_bad_layers_before_reading_fit(
    decoder, corpus, tmp_path, metric, present, reason
):
    profiles = profile_stock_inputs(decoder, corpus, context_size=4, layers=[_QUERY])
    output = tmp_path / "missing-output"
    with pytest.raises(ValueError, match=reason):
        pack_stock_checkpoint(
            decoder,
            tmp_path / "absent",
            output,
            layers={_DOWN: LayerCalibrationOptions(keep=1)},
            input_profiles=profiles if present else None,
            profile_metric=metric,
            context_size=4,
        )
    assert not output.exists()


@pytest.mark.parametrize("smoothing_only", [False, True])
def test_profiles_replay_only_the_verified_fit_rows(
    tmp_path, decoder, corpus, smoothing_only
):
    corpus.write_bytes(
        b'{"tokens":[1,2],"score_mask":[false,false]}\n[12,2]\n[0,2]\n[1,23]\n'
    )
    folder = tmp_path / "split"
    split = split_token_documents(
        corpus,
        folder,
        split=TokenSplit(fit=9, ranking=0, seed=23313),
        vocabulary_size=61,
    )
    opts = dict(context_size=4, smoothing_only=smoothing_only)
    profiles = profile_stock_inputs(
        decoder, token_split=folder, expected_split_sha256=split.sha256, **opts
    )
    assert {item.rows for item in profiles.values()} == {4}
    digest = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    assert {p.origin for p in profiles.values()} == {
        ProfileOrigin(split.sha256, 4, ((0, 2),), digest)
    }
    unbound = {name: replace(item, origin=None) for name, item in profiles.items()}
    assert unbound == profile_stock_inputs(decoder, folder / "fit.jsonl", **opts)
    (folder / "heldout.jsonl").unlink()
    with pytest.raises(ValueError, match=r"missing heldout\.jsonl"):
        profile_stock_inputs(decoder, token_split=folder, max_windows=1, **opts)


def test_verified_profiles_keep_consumed_window_ranges_through_merging(
    tmp_path, decoder, corpus
):
    corpus.write_bytes(b"[]\n[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    folder = tmp_path / "split"
    split = split_token_documents(
        corpus,
        folder,
        split=TokenSplit(fit=9, ranking=0, seed=23313),
        vocabulary_size=61,
    )

    def capture(first, count):
        return profile_stock_inputs(
            decoder,
            token_split=folder,
            context_size=1,
            start_window=first,
            max_windows=count,
            layers=[_QUERY, _DOWN],
        )

    full = capture(0, 32)
    left, middle, right = capture(0, 1), capture(1, 2), capture(3, 32)
    digest = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    assert right[_QUERY].origin == ProfileOrigin(split.sha256, 1, ((3, 4),), digest)
    partial = merge_input_profiles([right, left])
    assert partial[_QUERY].origin.window_ranges == ((0, 1), (3, 4))
    merged = merge_input_profiles([partial, middle])
    assert merged.keys() == full.keys()
    for key, expected in full.items():
        assert (
            expected.origin
            == merged[key].origin
            == ProfileOrigin(split.sha256, 1, ((0, 4),), digest)
        )
        assert expected.calls == merged[key].calls == 4
        assert torch.equal(merged[key].peaks, expected.peaks)
        torch.testing.assert_close(
            merged[key].square_sums, expected.square_sums, atol=0, rtol=1e-14
        )
    with pytest.raises(ValueError, match="overlap"):
        merge_input_profiles([left, capture(0, 2)])
    with pytest.raises(ValueError, match="at least one batch"):
        capture(4, 5)


@pytest.mark.parametrize("start", [-1, False, 1.5, 1 << 63, (1 << 63) - 1])
def test_bad_profile_offset_never_loads_model(start):
    with pytest.raises(ValueError, match="window (start|stop)"):
        profile_stock_inputs("missing", "absent", context_size=4, start_window=start)


def test_calibration_checks_embedding_changes_outside_the_profiled_projection(
    decoder, corpus, tmp_path
):
    pin = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    stats = profile_stock_inputs(decoder, corpus, context_size=4, layers=[_DOWN])
    origin = ProfileOrigin("a" * 64, 4, ((0, 3),), pin)
    captured = {_DOWN: replace(stats[_DOWN], origin=origin)}
    options = dict(
        context_size=4, layers={_DOWN: LayerCalibrationOptions(group_size=8, keep=2)}
    )
    expected = tmp_path / "original.qmc"
    packed = pack_stock_checkpoint(
        decoder,
        corpus,
        expected,
        input_profiles=captured,
        expected_model_sha256=pin,
        **options,
    )
    assert packed["input_profiles"]["model_sha256"] == pin
    wrong = tmp_path / "wrong.qmc"
    with pytest.raises(ValueError, match="profile and requested model"):
        pack_stock_checkpoint(
            tmp_path / "absent",
            corpus,
            wrong,
            input_profiles=captured,
            expected_model_sha256="f" * 64,
            **options,
        )

    safetensors = pytest.importorskip("safetensors.torch")
    source = decoder / "model.safetensors"
    data = {name: val.clone() for name, val in safetensors.load_file(source).items()}
    data["model.embed_tokens.weight"][1, 0] += 1
    safetensors.save_file(data, source)
    updated = profile_stock_inputs(decoder, corpus, context_size=4, layers=[_DOWN])
    assert stats[_DOWN].parameter_sha256 == updated[_DOWN].parameter_sha256
    assert stats[_DOWN].statistics_sha256 != updated[_DOWN].statistics_sha256
    for params in ({"input_profiles": captured}, {"expected_model_sha256": pin}):
        with pytest.raises(ValueError, match="Stock model SHA-256"):
            pack_stock_checkpoint(
                decoder, tmp_path / "absent", wrong, **params, **options
            )
        assert not wrong.exists()


def test_bound_windows_cannot_merge_after_an_unprofiled_decoder_change(
    decoder, corpus, tmp_path
):
    corpus.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    split = tmp_path / "parts"
    split_token_documents(
        corpus,
        split,
        split=TokenSplit(fit=9, ranking=0, seed=23313),
        vocabulary_size=61,
    )

    def collect(offset, expected=None):
        return profile_stock_inputs(
            decoder,
            token_split=split,
            context_size=2,
            start_window=offset,
            max_windows=1,
            layers=[_DOWN],
            expected_model_sha256=expected,
        )

    pin = inspect_stock_model(decoder, verify_weights=True)["model_sha256"]
    first = collect(0, pin)
    original = load_stock_model(decoder)
    with torch.no_grad():
        original.model.norm.weight[0].add_(0.5)
    original.save_pretrained(decoder, safe_serialization=True)
    second = collect(1)
    assert second[_DOWN].parameter_sha256 == first[_DOWN].parameter_sha256
    assert second[_DOWN].origin.model_sha256 != pin
    with pytest.raises(ValueError, match="different source model"):
        merge_input_profiles([first, second])
    with pytest.raises(ValueError, match="Stock model SHA-256"):
        collect(1, pin)
    with pytest.raises(ValueError, match="Stock model SHA-256"):
        profile_stock_inputs(decoder, corpus, context_size=2, expected_model_sha256=pin)
