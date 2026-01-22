"""Validate profile fingerprints while pricing models without dense storage."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import pytest
import torch

from slatequant import (
    LayerCalibrationOptions,
    estimate_precision_budget,
    estimate_stock_budget,
    inspect_stock_model,
    profile_model_inputs,
    stock_import,
)
from slatequant.profiles import _layer_digest
from slatequant.stock_import import _stream_tensor, _Tensor


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("buffer_values", [1, 4, 11])
def test_layer_hash_tracks_widened_values_independently_of_wire_bytes(
    dtype, buffer_values
):
    digest = sha256()
    reference = sha256()
    for name, values in (
        ("weight", torch.tensor([0.0, -0.0, 1 / 3, -2, 6.125, 0.5])),
        ("bias", torch.tensor([1.625, -0.875])),
    ):
        stored = values.to(dtype)
        width = stored.element_size()
        raw = stored.view(torch.uint8).numpy().tobytes()
        tensor = _Tensor(name, dtype, width, tuple(stored.shape), 0, len(raw))
        scratch = memoryview(bytearray(buffer_values * width))
        result = _stream_tensor(
            BytesIO(raw), tensor, None, scratch, True, layer_digest=digest
        )
        assert result == sha256(raw).digest()
        reference.update(stored.float().numpy().astype("<f4").tobytes())
    assert digest.hexdigest() == reference.hexdigest()


def _save_gpt2(path, dtype, sharded):
    tr = pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    config = tr.GPT2Config(
        vocab_size=17,
        n_positions=16,
        n_layer=1,
        n_embd=16,
        n_head=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(98984)
        model = tr.GPT2LMHeadModel(config).eval().to(dtype)
    model.save_pretrained(
        path,
        safe_serialization=True,
        max_shard_size="1KB" if sharded else "1MB",
    )
    return model.float()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sharded", [False, True])
def test_stream_orders_registered_weights_before_bias_and_verifies_each_record_once(
    tmp_path, monkeypatch, dtype, sharded
):
    dense = _save_gpt2(tmp_path, dtype, sharded)
    reference = inspect_stock_model(tmp_path, verify_weights=True)
    assert (reference["safetensors"]["shards"] > 1) == sharded
    names = ("transformer.h.0.attn.c_attn", "transformer.h.0.mlp.c_proj")
    expected = {name: _layer_digest(dense.get_submodule(name)) for name in names}
    visits = []
    original = stock_import._stream_tensor

    def observe(stream, tensor, target, scratch, checksum, **options):
        visits.append(tensor.name)
        assert target is None
        return original(stream, tensor, target, scratch, checksum, **options)

    monkeypatch.setattr(stock_import, "_stream_tensor", observe)
    monkeypatch.setattr(stock_import, "_IO_BYTES", 64)
    with stock_import._open_stock_template(
        tmp_path, max_template_bytes=1 << 20, max_tensor_bytes=1 << 20
    ) as (directory, source, model, state, counts):
        checks = {
            name: (model.get_submodule(name), pin) for name, pin in expected.items()
        }
        result, _ = stock_import._load_weights(
            directory, source, state, counts, fingerprint=True, profile_checks=checks
        )
        assert result == reference["model_sha256"]
        assert sorted(visits) == sorted(source.records)
        for name in names:
            assert visits.index(name + ".weight") < visits.index(name + ".bias")
        stale = {names[0]: (model.get_submodule(names[0]), "0" * 64)}
        with pytest.raises(ValueError, match="does not match projection"):
            stock_import._load_weights(
                directory, source, state, counts, profile_checks=stale
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_profiled_pricing_verifies_bound_parameters_without_a_dense_decoder(
    tmp_path, dtype, monkeypatch
):
    model = _save_gpt2(tmp_path, dtype, True)
    name = "transformer.h.0.attn.c_attn"
    profiles = profile_model_inputs(model, [name], [torch.arange(8).reshape(1, 8)])
    choices = {
        name: {
            "baseline": None,
            "few": LayerCalibrationOptions(keep=2),
            "many": LayerCalibrationOptions(keep_fraction=0.25),
            "fixed": LayerCalibrationOptions(residual_columns=(2, 6)),
        }
    }
    expected = estimate_precision_budget(model, choices, max_rows=32)
    identity = inspect_stock_model(tmp_path, verify_weights=True)["model_sha256"]

    def fail(*args, **kwargs):
        pytest.fail("Budget scan materialized the decoder")

    monkeypatch.setattr(stock_import, "_build_template", fail)
    for metric in ("peak", "rms", "weighted-peak", "weighted-rms"):
        price = estimate_stock_budget(
            tmp_path,
            layers=choices,
            max_rows=32,
            profile_metric=metric,
            input_profiles=profiles,
            expected_model_sha256=identity,
        )
        assert price == expected
    stale = {name: replace(profiles[name], parameter_sha256="f" * 64)}
    with pytest.raises(ValueError, match="does not match projection"):
        estimate_stock_budget(tmp_path, layers=choices, input_profiles=stale)
    with pytest.raises(ValueError, match="weighted-rms"):
        estimate_stock_budget(
            tmp_path, layers=choices, input_profiles=profiles, profile_metric="unknown"
        )


def test_preflight_with_profiles_reports_only_the_bindings_consumed_by_the_menu(
    tmp_path,
):
    model = _save_gpt2(tmp_path, torch.float16, True)
    names = ("transformer.h.0.attn.c_proj", "transformer.h.0.mlp.c_fc")
    profiles = profile_model_inputs(model, names, [torch.arange(8).reshape(1, 8)])
    choices = {
        names[0]: {"auto": LayerCalibrationOptions(keep=2)},
        names[1]: {"fixed": LayerCalibrationOptions(residual_columns=(1, 3))},
    }
    with pytest.raises(ValueError, match="precision plan"):
        inspect_stock_model(tmp_path, input_profiles=profiles)
    with pytest.raises(ValueError, match="requires input profiles"):
        inspect_stock_model(tmp_path, precision_plan=choices, profile_metric="peak")
    result = inspect_stock_model(
        tmp_path, precision_plan=choices, input_profiles=profiles
    )
    assert result["payload_verified"]
    assert (
        result["model_sha256"]
        == inspect_stock_model(tmp_path, verify_weights=True)["model_sha256"]
    )
    assert result["precision"] == estimate_precision_budget(model, choices).report()
    assert result["input_profiles"] == {
        "metric": "weighted-peak",
        "layers": {
            names[0]: {
                "calls": 1,
                "rows": 8,
                "parameter_sha256": profiles[names[0]].parameter_sha256,
            }
        },
    }
    changed = {
        **profiles,
        names[0]: replace(profiles[names[0]], parameter_sha256="0" * 64),
    }
    with pytest.raises(ValueError, match="does not match projection"):
        inspect_stock_model(tmp_path, precision_plan=choices, input_profiles=changed)
