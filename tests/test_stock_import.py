import json
import os
import struct
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from slatequant import (
    CheckpointBudget,
    LayerCalibrationOptions,
    PackedProjection,
    StockPrecisionPlan,
    estimate_precision_budget,
    estimate_stock_budget,
    inspect_stock_model,
    load_verified_stock_model,
    plan_projection_bindings,
    profile_model_inputs,
    save_model_checkpoint,
    stock_import,
)
from slatequant.cli import main
from slatequant.stock_import import load_stock_model

_SINGLE = "model.safetensors"
_INDEX = "model.safetensors.index.json"
_EMBEDDING = "transformer.wte.weight"
_HEAD = "lm_head.weight"
_BIAS = "transformer.ln_f.bias"


def _model(family):
    transformers = pytest.importorskip("transformers")
    common = {
        "vocab_size": 31,
        "hidden_size": 24,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "max_position_embeddings": 24,
        "tie_word_embeddings": True,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if family == "gpt2":
        config = transformers.GPT2Config(
            vocab_size=31,
            n_embd=24,
            n_layer=1,
            n_head=4,
            n_positions=24,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        return transformers.GPT2LMHeadModel(config).eval()
    if family == "llama":
        config = transformers.LlamaConfig(
            intermediate_size=48, num_key_value_heads=2, **common
        )
        return transformers.LlamaForCausalLM(config).eval()
    if family == "opt":
        config = transformers.OPTConfig(word_embed_proj_dim=16, ffn_dim=48, **common)
        return transformers.OPTForCausalLM(config).eval()
    if family == "falcon":
        config = transformers.FalconConfig(multi_query=True, num_kv_heads=1, **common)
        return transformers.FalconForCausalLM(config).eval()
    config = transformers.MistralConfig(
        intermediate_size=48, num_key_value_heads=2, sliding_window=8, **common
    )
    return transformers.MistralForCausalLM(config).eval()


def _save(model, path, **options):
    pytest.importorskip("safetensors.torch")
    model.save_pretrained(path, safe_serialization=True, **options)


def _assert_same(reference, loaded):
    assert not loaded.training
    assert all(tensor.device.type == "cpu" for tensor in loaded.state_dict().values())
    assert loaded.get_input_embeddings().weight is loaded.get_output_embeddings().weight
    assert set(reference.state_dict()) == set(loaded.state_dict())
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, reference.state_dict()[name], atol=0, rtol=0)
    tokens = torch.tensor([[1, 3, 5, 8]])
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(tokens, use_cache=False).logits,
            reference(tokens, use_cache=False).logits,
            atol=0,
            rtol=0,
        )


@pytest.mark.parametrize("family", ("gpt2", "llama", "opt", "falcon", "mistral"))
def test_real_single_file_save_pretrained_loads_stock_family(tmp_path, family):
    reference = _model(family)
    _save(reference, tmp_path)
    if family == "gpt2":
        safetensors = pytest.importorskip("safetensors")
        with safetensors.safe_open(tmp_path / _SINGLE, framework="pt") as weights:
            assert len(set(weights.keys()) & {_EMBEDDING, _HEAD}) == 1
    _assert_same(reference, load_stock_model(tmp_path))


def test_real_sharded_model_reads_renamed_local_members(tmp_path):
    reference = _model("gpt2")
    _save(reference, tmp_path, max_shard_size=1024)
    index = tmp_path / _INDEX
    data = json.loads(index.read_text(encoding="utf-8"))
    weight_map = data["weight_map"]
    members = sorted(set(weight_map.values()))
    assert len(members) > 1
    assert len(set(weight_map) & {_EMBEDDING, _HEAD}) == 1
    renamed = {
        name: f"weights-{number}.safetensors" for number, name in enumerate(members)
    }
    for name, replacement in renamed.items():
        (tmp_path / name).rename(tmp_path / replacement)
    data["weight_map"] = {
        name: renamed[filename] for name, filename in weight_map.items()
    }
    index.write_text(json.dumps(data), encoding="utf-8")
    _assert_same(reference, load_stock_model(tmp_path))


def test_real_sharded_model_checks_index_membership_and_total_payload(tmp_path):
    reference = _model("gpt2")
    _save(reference, tmp_path, max_shard_size=1024)
    index = tmp_path / _INDEX
    data = json.loads(index.read_text(encoding="utf-8"))
    total = data["metadata"]["total_size"]
    _assert_same(reference, load_stock_model(tmp_path, max_tensor_bytes=total))
    with pytest.raises(ValueError, match="payload exceeds its byte limit"):
        load_stock_model(tmp_path, max_tensor_bytes=total - 1)

    data["metadata"]["total_size"] = total - 1
    index.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="total_size disagrees"):
        load_stock_model(tmp_path)

    data["metadata"]["total_size"] = total
    members = data["weight_map"]
    name = next(iter(members))
    members[name] = next(other for other in members.values() if other != members[name])
    index.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys do not match its index"):
        load_stock_model(tmp_path)


@pytest.fixture
def gpt2_checkpoint(tmp_path):
    reference = _model("gpt2")
    _save(reference, tmp_path)
    return tmp_path, reference


def _write_raw(path, header, payload):
    encoded = (
        header if isinstance(header, bytes) else json.dumps(header).encode("utf-8")
    )
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def _entry(start, stop, *, dtype="U8", shape=None):
    return {
        "dtype": dtype,
        "shape": [stop - start] if shape is None else shape,
        "data_offsets": [start, stop],
    }


@pytest.mark.parametrize(
    ("header", "payload", "message"),
    (
        ({"x": _entry(1, 2)}, b"aa", "gap or overlap"),
        ({"x": _entry(0, 2), "y": _entry(1, 3)}, b"abc", "gap or overlap"),
        ({"x": _entry(0, 1)}, b"abc", "trailing bytes"),
        ({"x": _entry(0, 4)}, b"abc", "offsets or byte size"),
        ({"x": _entry(0, 1, shape=[True])}, b"a", "Invalid Safetensors shape"),
        ({"x": _entry(0, 1, dtype="F8_E8M0")}, b"a", "Unsupported Safetensors dtype"),
        ({"x": _entry(0, 1, dtype="F32")}, b"a", "offsets or byte size"),
        ({"__metadata__": {"format": 1}}, b"", "Invalid Safetensors metadata"),
        (b'{"x":{},"x":{}}', b"", "duplicate"),
    ),
)
def test_bad_wire_header_fails_before_template_construction(
    gpt2_checkpoint, monkeypatch, header, payload, message
):
    path, _ = gpt2_checkpoint
    _write_raw(path / _SINGLE, header, payload)

    def unexpected(*args):
        pytest.fail("Invalid wire data reached template construction")

    monkeypatch.setattr(stock_import, "_build_template", unexpected)
    with pytest.raises(ValueError, match=message):
        load_stock_model(path)


@pytest.mark.parametrize("problem", ("missing", "extra", "shape", "dtype"))
def test_binding_errors_stop_before_cpu_allocation(
    gpt2_checkpoint, monkeypatch, problem
):
    path, reference = gpt2_checkpoint
    tensors = {
        name: value.detach().clone() for name, value in reference.state_dict().items()
    }
    if problem == "missing":
        del tensors[_BIAS]
        message = "Missing Safetensors tensor"
    elif problem == "extra":
        tensors["unexpected"] = torch.zeros(1)
        message = "Unexpected Safetensors tensor"
    elif problem == "shape":
        tensors[_BIAS] = tensors[_BIAS].reshape(1, -1)
        message = "shape or layout"
    else:
        tensors[_BIAS] = tensors[_BIAS].to(torch.int32)
        message = "dtype does not match"
    pytest.importorskip("safetensors.torch").save_file(tensors, path / _SINGLE)
    stock_config = stock_import._stock_config
    built = []

    def observe(data):
        constructor, config = stock_config(data)

        def build(settings):
            template = constructor(settings)
            built.append(next(template.parameters()).device.type)
            return template

        return build, config

    monkeypatch.setattr(stock_import, "_stock_config", observe)
    with pytest.raises(ValueError, match=message):
        load_stock_model(path)
    assert built == ["meta"]


@pytest.mark.parametrize("problem", ("equal", "conflict", "nonfinite"))
def test_tied_names_in_two_shards_require_identical_finite_values(
    gpt2_checkpoint, problem
):
    path, reference = gpt2_checkpoint
    tensors = {
        name: value.detach().clone() for name, value in reference.state_dict().items()
    }
    second = {_HEAD: tensors.pop(_HEAD)}
    if problem == "conflict":
        second[_HEAD][0, 0] += 1
    elif problem == "nonfinite":
        second[_HEAD][0, 0] = float("inf")
    savers = pytest.importorskip("safetensors.torch")
    (path / _SINGLE).unlink()
    savers.save_file(tensors, path / "first.safetensors")
    savers.save_file(second, path / "second.safetensors")
    weight_map = dict.fromkeys(tensors, "first.safetensors")
    weight_map[_HEAD] = "second.safetensors"
    (path / _INDEX).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    menu = StockPrecisionPlan({"packed": LayerCalibrationOptions(group_size=8)})
    if problem == "equal":
        _assert_same(reference, load_stock_model(path))
        assert inspect_stock_model(path, verify_weights=True)["payload_verified"]
        assert estimate_stock_budget(path, layers=menu) == estimate_precision_budget(
            reference, menu.expand(reference.config)
        )
    else:
        message = (
            "Conflicting Safetensors values" if problem == "conflict" else "non-finite"
        )
        with pytest.raises(ValueError, match=message):
            load_stock_model(path)
        with pytest.raises(ValueError, match=message):
            inspect_stock_model(path, verify_weights=True)
        with pytest.raises(ValueError, match=message):
            estimate_stock_budget(path, layers=menu)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_narrow_floating_weights_widen_losslessly(tmp_path, dtype):
    reference = _model("gpt2").to(dtype=dtype)
    _save(reference, tmp_path)
    _assert_same(reference.to(dtype=torch.float32), load_stock_model(tmp_path))
    menu = StockPrecisionPlan(
        {"dense": None, "w4": LayerCalibrationOptions(group_size=8)}
    )
    assert estimate_stock_budget(tmp_path, layers=menu) == estimate_precision_budget(
        reference, menu.expand(reference.config)
    )


@pytest.mark.parametrize(
    "filename",
    (
        "../outside.safetensors",
        "/outside.safetensors",
        "sub\\outside.safetensors",
        "C:outside.safetensors",
    ),
)
def test_sharded_index_rejects_path_escape(gpt2_checkpoint, filename):
    path, _ = gpt2_checkpoint
    (path / _SINGLE).unlink()
    (path / _INDEX).write_text(
        json.dumps({"weight_map": {_EMBEDDING: filename}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unsafe Safetensors shard path"):
        load_stock_model(path)


@pytest.mark.skipif(os.name != "posix", reason="requires local symlink support")
def test_safetensors_symlink_and_remote_path_are_rejected(gpt2_checkpoint):
    path, _ = gpt2_checkpoint
    member = path / _SINGLE
    outside = path.with_suffix(".safetensors")
    member.rename(outside)
    member.symlink_to(outside)
    with pytest.raises(ValueError, match="Cannot open local stock model file"):
        load_stock_model(path)
    with pytest.raises(ValueError, match="real local directory"):
        load_stock_model("https://invalid.example/model")


def test_replaced_shard_is_not_loaded_after_successful_preflight(
    gpt2_checkpoint, monkeypatch
):
    path, _ = gpt2_checkpoint
    member = path / _SINGLE
    alternate = path / "replacement.safetensors"
    alternate.write_bytes(member.read_bytes())
    template = stock_import._build_template

    def replace_after_check(*args):
        model = template(*args)
        alternate.replace(member)
        return model

    monkeypatch.setattr(stock_import, "_build_template", replace_after_check)
    with pytest.raises(ValueError, match="changed before loading"):
        load_stock_model(path)


def test_source_and_template_byte_limits(gpt2_checkpoint):
    path, reference = gpt2_checkpoint
    weights = (path / _SINGLE).read_bytes()
    data_bytes = len(weights) - 8 - struct.unpack_from("<Q", weights)[0]
    template_bytes = sum(
        value.numel() * value.element_size()
        for value in (*reference.parameters(), *reference.buffers())
    )
    _assert_same(
        reference,
        load_stock_model(
            path, max_tensor_bytes=data_bytes, max_template_bytes=template_bytes
        ),
    )
    with pytest.raises(ValueError, match="payload exceeds its byte limit"):
        load_stock_model(path, max_tensor_bytes=data_bytes - 1)
    with pytest.raises(ValueError, match="template tensor byte limit"):
        load_stock_model(path, max_template_bytes=template_bytes - 1)


def test_reads_tensor_payload_in_bounded_chunks(gpt2_checkpoint, monkeypatch):
    path, reference = gpt2_checkpoint
    original = torch.frombuffer
    widths = []

    def observe(buffer, *args, **kwargs):
        widths.append(len(buffer))
        return original(buffer, *args, **kwargs)

    monkeypatch.setattr(stock_import, "_IO_BYTES", 64)
    monkeypatch.setattr(torch, "frombuffer", observe)
    _assert_same(reference, load_stock_model(path))
    assert max(widths) == 64
    assert len(widths) > len(reference.state_dict())


@pytest.mark.parametrize("problem", ("nonfinite", "layer_count"))
def test_invalid_config_fails_before_template_allocation(
    gpt2_checkpoint, monkeypatch, problem
):
    path, _ = gpt2_checkpoint
    config = path / "config.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    if problem == "nonfinite":
        data["layer_norm_epsilon"] = "overflow-placeholder"
        encoded = json.dumps(data).replace('"overflow-placeholder"', "1e999")
        message = "non-finite value"
    else:
        data["n_layer"] = 100_000
        encoded = json.dumps(data)
        message = "cannot cover the configured model layers"

    def unexpected(*args):
        pytest.fail("Invalid configuration reached template construction")

    config.write_text(encoded, encoding="utf-8")
    monkeypatch.setattr(stock_import, "_build_template", unexpected)
    with pytest.raises(ValueError, match=message):
        load_stock_model(path)


def test_model_loading_never_uses_pickle_or_auto_model_and_ignores_generation_config(
    gpt2_checkpoint, monkeypatch
):
    path, reference = gpt2_checkpoint
    config = path / "config.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    data.update(
        {"trust_remote_code": True, "auto_map": {"AutoModelForCausalLM": "custom.Run"}}
    )
    config.write_text(json.dumps(data), encoding="utf-8")
    (path / "custom.py").write_text(
        "raise AssertionError('untrusted code executed')", encoding="utf-8"
    )
    (path / "generation_config.json").write_text("invalid json", encoding="utf-8")
    transformers = pytest.importorskip("transformers")

    def unexpected(*args, **kwargs):
        pytest.fail("Stock loading attempted an unsafe checkpoint loader")

    monkeypatch.setattr(torch, "load", unexpected)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", unexpected
    )
    _assert_same(reference, load_stock_model(path))
    (path / _SINGLE).rename(path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="requires exactly one"):
        load_stock_model(path)


def test_module_imports_with_transformers_and_safetensors_absent():
    script = """
import importlib.abc
import sys

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'transformers', 'safetensors'}:
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, BlockOptional())
from slatequant.stock_import import load_stock_model
assert callable(load_stock_model)
assert 'transformers' not in sys.modules and 'safetensors' not in sys.modules
"""
    repo = Path(stock_import.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("family", ("gpt2", "llama", "opt", "falcon", "mistral"))
@pytest.mark.parametrize("cap", [None, 11000])
def test_export_can_be_loaded_by_stock_transformers_and_local_reader(
    tmp_path, family, cap
):
    from slatequant import save_stock_model

    pytest.importorskip("safetensors.torch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        reference = _model(family)
    destination = tmp_path / family
    report = save_stock_model(destination, reference, max_shard_bytes=cap)
    assert report.model_type == family
    assert (report.shards > 1) == (cap is not None)
    if cap is not None:
        assert (
            max(f.size for f in report.files if f.name.endswith(".safetensors")) <= cap
        )
    restored = type(reference).from_pretrained(
        destination, local_files_only=True, use_safetensors=True
    )
    _assert_same(reference, restored)
    _assert_same(reference, load_stock_model(destination))


@pytest.mark.parametrize("family", ["gpt2", "llama", "mistral", "opt", "falcon"])
def test_meta_template_sizes_match_the_actual_decoder_without_allocating_weights(
    family,
):
    from slatequant.transformers_cli import _meta_template, _template_bytes

    actual = _model(family)
    expected = sum(t.nbytes for t in actual.parameters()) + sum(
        t.nbytes for t in actual.buffers()
    )
    assert _template_bytes(actual) == expected
    before = torch.random.get_rng_state()
    metadata = _meta_template(type(actual), actual.config, expected)
    assert not metadata.training
    assert all(p.is_meta for p in metadata.parameters())
    assert _template_bytes(metadata) == expected
    assert (
        metadata.get_input_embeddings().weight
        is metadata.get_output_embeddings().weight
    )
    assert torch.equal(before, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="template tensor byte limit"):
        _meta_template(type(actual), actual.config, expected - 1)


@pytest.mark.parametrize("sharded", [False, True])
def test_source_preflight_tracks_payload_and_header_lengths(
    tmp_path, sharded, monkeypatch
):
    original = _model("gpt2")
    _save(original, tmp_path, max_shard_size=1024 if sharded else 1 << 20)

    def unexpected(*args, **kwargs):
        pytest.fail("Header inspection read tensor values or built a CPU decoder")

    monkeypatch.setattr(stock_import, "_stream_tensor", unexpected)
    monkeypatch.setattr(stock_import, "_build_template", unexpected)
    with stock_import._model_directory(tmp_path) as root:
        source = stock_import._source(root, 1 << 20)
    raw = json.loads((tmp_path / "config.json").read_bytes())
    encoded = json.dumps(raw, separators=(",", ":"), sort_keys=True).encode()
    assert source.config_sha256 == sha256(encoded).hexdigest()
    assert len(source.shards) > 1 if sharded else len(source.shards) == 1
    for file in source.shards:
        total = sum(value.stop - value.start for value in file.tensors)
        assert file.data_offset + total == (tmp_path / file.name).stat().st_size
        assert all(source.records[value.name] is value for value in file.tensors)


@pytest.mark.parametrize("family", ["gpt2", "llama", "mistral", "opt", "falcon"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_header_preflight_accounts_for_disk_aliases_and_widening(
    tmp_path, family, dtype
):
    model = _model(family)
    if family == "mistral":
        model.config.sliding_window = 8
    expected = {
        "parameter_bytes": sum(p.nbytes for p in model.parameters()),
        "buffer_bytes": sum(b.nbytes for b in model.buffers()),
    }
    _save(model.to(dtype), tmp_path, max_shard_size=2048)
    before = torch.random.get_rng_state()
    report = inspect_stock_model(tmp_path)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert report["model_type"] == family
    assert report["payload_verified"] is False
    info = report["safetensors"]
    files = list(tmp_path.glob("*.safetensors"))
    headers = []
    for path in files:
        with path.open("rb") as stream:
            headers.append(int.from_bytes(stream.read(8), "little") + 8)
    assert info["shards"] == len(files) > 1
    assert info["file_bytes"] == sum(p.stat().st_size for p in files)
    assert info["largest_file_bytes"] == max(p.stat().st_size for p in files)
    assert info["header_bytes"] == sum(headers)
    assert info["tensor_bytes"] == info["file_bytes"] - sum(headers)
    kind = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32"}[dtype]
    assert info["tensor_bytes_by_dtype"] == {kind: info["tensor_bytes"]}
    stock = report["template"]
    assert stock["parameter_bytes"] == expected["parameter_bytes"]
    assert stock["buffer_bytes"] == expected["buffer_bytes"]
    assert stock["registered_bytes"] == sum(expected.values())
    assert stock["state_bytes"] == expected["parameter_bytes"]
    assert stock["state_names"] == stock["state_objects"] + 1
    assert len(stock["aliases"]) == 1 and "lm_head.weight" in stock["aliases"][0]
    geometry = report["geometry"]
    assert geometry["context_size"] == 24 and geometry["decoder_layers"] == 1
    heads = {"gpt2": 4, "opt": 4, "falcon": 1, "llama": 2, "mistral": 2}[family]
    assert geometry["key_value_bytes_per_token"] == 2 * heads * 6 * 4
    assert geometry["max_retained_key_value_bytes"] == 2 * heads * 6 * 4 * (
        7 if family == "mistral" else 24
    )
    json.dumps(report, allow_nan=False)


def test_inspection_separates_header_validation_from_payload_checks(
    gpt2_checkpoint, monkeypatch
):
    path, _ = gpt2_checkpoint

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected payload access")

    monkeypatch.setattr(stock_import, "_stream_tensor", unexpected)
    raw = path / _SINGLE
    with raw.open("r+b") as stream:
        stream.seek(-4, 2)
        stream.write(struct.pack("<f", float("nan")))
    report = inspect_stock_model(path)
    assert not report["payload_verified"]
    limits = {
        "max_template_bytes": report["template"]["registered_bytes"],
        "max_tensor_bytes": report["safetensors"]["tensor_bytes"],
    }
    assert inspect_stock_model(path, **limits) == report
    for name, bound in limits.items():
        with pytest.raises(ValueError, match="limit"):
            inspect_stock_model(path, **{name: bound - 1})


def test_inspection_binds_original_nested_settings(gpt2_checkpoint, monkeypatch):
    path, _ = gpt2_checkpoint
    config = path / "config.json"
    raw = json.loads(config.read_bytes())
    raw["training_record"] = {"language": "日本語", "run": 1}
    config.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    constructor = stock_import._stock_config

    def normalized(data):
        data["training_record"]["run"] = 2
        return constructor(data)

    monkeypatch.setattr(stock_import, "_stock_config", normalized)
    expected = sha256(
        json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert inspect_stock_model(path)["config_sha256"] == expected
    raw["training_record"]["run"] = 3
    config.write_text(json.dumps(raw), encoding="utf-8")
    assert inspect_stock_model(path)["config_sha256"] != expected


def test_verified_inventory_streams_without_copying_or_rereading(
    gpt2_checkpoint, monkeypatch
):
    path, _ = gpt2_checkpoint
    scan = stock_import._stream_tensor
    seen = {}

    def observe(stream, record, target, scratch, checksum):
        assert target is None and checksum
        assert len(scratch) <= 64 and record.name not in seen
        seen[record.name] = record.stop - record.start
        return scan(stream, record, target, scratch, checksum)

    def no_cpu(*args):
        pytest.fail("Verification built a CPU template")

    monkeypatch.setattr(stock_import, "_stream_tensor", observe)
    monkeypatch.setattr(stock_import, "_build_template", no_cpu)
    monkeypatch.setattr(stock_import, "_IO_BYTES", 64)
    header = inspect_stock_model(path)
    assert not seen and "model_sha256" not in header
    report = inspect_stock_model(path, verify_weights=True)
    assert report.pop("payload_verified") and not header.pop("payload_verified")
    assert len(bytes.fromhex(report.pop("model_sha256"))) == 32
    assert report == header
    assert report["safetensors"]["tensor_count"] == len(seen)
    assert report["safetensors"]["tensor_bytes"] == sum(seen.values())


@pytest.mark.parametrize("flag", [0, 1, None, "off", []])
def test_verification_requires_an_explicit_boolean(tmp_path, flag):
    with pytest.raises(ValueError, match="verify_weights"):
        inspect_stock_model(tmp_path, verify_weights=flag)


@pytest.mark.parametrize(
    ("dtype", "code"),
    [(torch.float32, "F32"), (torch.float16, "F16"), (torch.bfloat16, "BF16")],
)
def test_logical_fingerprint_survives_resharding_and_tied_name_storage(
    tmp_path, dtype, code
):
    safetensors = pytest.importorskip("safetensors.torch")
    model = _model("gpt2").to(dtype)
    solo, parts = tmp_path / "single", tmp_path / "parts"
    _save(model, solo)
    _save(model, parts, max_shard_size=1024)
    tensors = {name: value.clone() for name, value in model.state_dict().items()}

    def digest(obj):
        encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii")
        return sha256(encoded).hexdigest()

    entries = []
    for name, value in sorted(tensors.items()):
        if name == _EMBEDDING:
            continue
        wire = value.view(torch.uint8).reshape(-1, value.element_size())
        if sys.byteorder != "little":
            wire = wire.flip(1)
        entries.append(
            {
                "names": [_HEAD, _EMBEDDING] if name == _HEAD else [name],
                "dtype": code,
                "shape": list(value.shape),
                "sha256": sha256(wire.numpy().tobytes()).hexdigest(),
            }
        )
    config = json.loads((solo / "config.json").read_bytes())
    expected = digest(
        {
            "schema": "slatequant-stock-source/1",
            "config_sha256": digest(config),
            "tensors": entries,
        }
    )

    def read(directory):
        return inspect_stock_model(directory, verify_weights=True)["model_sha256"]

    assert len(list(parts.glob("*.safetensors"))) > 1
    assert read(solo) == read(parts) == expected
    (solo / "config.json").write_text(
        json.dumps(dict(reversed(config.items()))), encoding="utf-8"
    )
    for missing in (None, _HEAD, _EMBEDDING):
        values = {key: value for key, value in tensors.items() if key != missing}
        safetensors.save_file(values, solo / _SINGLE, metadata={"origin": "training"})
        assert read(solo) == expected
    tensors[_BIAS][0] = -0.0
    safetensors.save_file(tensors, solo / _SINGLE)
    assert read(solo) != expected
    tensors[_BIAS][0] = 0.0
    safetensors.save_file(tensors, solo / _SINGLE)
    assert read(solo) == expected


@pytest.mark.parametrize("operation", [load_stock_model, inspect_stock_model])
@pytest.mark.parametrize(
    "invalid", ["", False, 1, "f" * 63, "F" * 64, "g" * 64, "0" * 65, ["0" * 64]]
)
def test_stock_pin_is_checked_before_path_access(tmp_path, operation, invalid):
    with pytest.raises(ValueError, match="lowercase stock model SHA-256"):
        operation(tmp_path / "absent", expected_model_sha256=invalid)


@pytest.mark.parametrize("change", ["config", "weight", "dtype"])
def test_stock_pin_fails_on_settings_or_payload_drift(gpt2_checkpoint, change):
    path, reference = gpt2_checkpoint
    inventory = inspect_stock_model(path, verify_weights=True)
    pin = inventory["model_sha256"]
    assert inspect_stock_model(path, expected_model_sha256=pin) == inventory
    _assert_same(reference, load_stock_model(path, expected_model_sha256=pin))
    if change == "config":
        config = path / "config.json"
        data = json.loads(config.read_bytes())
        data["activation_function"] = "relu"
        config.write_text(json.dumps(data), encoding="utf-8")
    else:
        savers = pytest.importorskip("safetensors.torch")
        file = path / _SINGLE
        params = {key: value.clone() for key, value in savers.load_file(file).items()}
        if change == "weight":
            params[_BIAS][0] += 1.0
        else:
            params[_BIAS] = params[_BIAS].half()
        savers.save_file(params, file)
    assert inspect_stock_model(path, verify_weights=True)["model_sha256"] != pin
    for operation in (inspect_stock_model, load_stock_model):
        with pytest.raises(ValueError, match="Stock model SHA-256 does not match"):
            operation(path, expected_model_sha256=pin)


def test_pinned_copy_visits_each_stored_record_once(gpt2_checkpoint, monkeypatch):
    path, reference = gpt2_checkpoint
    inventory = inspect_stock_model(path, verify_weights=True)
    visit = stock_import._stream_tensor
    names = set()

    def wrapped(stream, record, target, scratch, checksum):
        assert target is not None and not target.is_meta and checksum
        assert record.name not in names
        names.add(record.name)
        return visit(stream, record, target, scratch, checksum)

    monkeypatch.setattr(stock_import, "_stream_tensor", wrapped)
    _assert_same(
        reference,
        load_stock_model(path, expected_model_sha256=inventory["model_sha256"]),
    )
    assert len(names) == inventory["safetensors"]["tensor_count"]


def test_stock_inspection_cli_never_prints_partial_reports(gpt2_checkpoint, capsys):
    path, _ = gpt2_checkpoint
    args = ["inspect-stock", str(path)]
    assert main(args) == 0
    header = json.loads(capsys.readouterr().out)
    assert header == inspect_stock_model(path)
    assert main([*args, "--verify-weights"]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified == inspect_stock_model(path, verify_weights=True)
    pin = verified["model_sha256"]
    assert main([*args, "--expect-model-sha256", pin]) == 0
    assert json.loads(capsys.readouterr().out) == verified
    for flag, value, diagnostic in (
        (
            "--max-template-bytes",
            header["template"]["registered_bytes"] - 1,
            "template tensor byte limit",
        ),
        (
            "--max-tensor-bytes",
            header["safetensors"]["tensor_bytes"] - 1,
            "tensor payload",
        ),
        ("--expect-model-sha256", "0" * 64, "does not match"),
        ("--expect-model-sha256", "NaN", "lowercase"),
    ):
        with pytest.raises(SystemExit) as error:
            main([*args, flag, str(value)])
        output = capsys.readouterr()
        assert error.value.code == 2
        assert not output.out and diagnostic in output.err


@pytest.mark.parametrize("layout", ["single", "indexed", "redundant"])
@pytest.mark.parametrize("verify", [False, True])
def test_inventory_locates_every_stored_tensor_with_absolute_byte_offsets(
    tmp_path, layout, verify, capsys
):
    model = _model("gpt2").to(torch.bfloat16)
    _save(model, tmp_path, max_shard_size=1024 if layout == "indexed" else 1 << 20)
    if layout == "redundant":
        savers = pytest.importorskip("safetensors.torch")
        savers.save_file(
            {name: value.clone() for name, value in model.state_dict().items()},
            tmp_path / _SINGLE,
        )
    options = ["--verify-weights"] if verify else []
    main(["inspect-stock", str(tmp_path), "--details", *options])
    result = json.loads(capsys.readouterr().out)
    assert inspect_stock_model(tmp_path, verify_weights=verify, details=True) == result
    rows = result.pop("tensors")
    assert result == inspect_stock_model(tmp_path, verify_weights=verify)
    assert len(rows) == result["template"]["state_objects"]
    assert (
        sum(row["template_bytes"] for row in rows) == result["template"]["state_bytes"]
    )
    names = [row["names"] for row in rows]
    assert names == sorted(names)
    assert sorted(name for group in names for name in group) == sorted(
        model.state_dict()
    )
    count, total = 0, 0
    for row in rows:
        assert row["dtype"] == "BF16" and row["template_dtype"] == "F32"
        aliases = row["names"]
        assert len(row["locations"]) == (len(aliases) if layout == "redundant" else 1)
        for location in row["locations"]:
            assert location["name"] in aliases
            assert row["template_bytes"] == 2 * location["bytes"]
            with (tmp_path / location["file"]).open("rb") as stream:
                stream.seek(location["offset"])
                data = stream.read(location["bytes"])
            if verify:
                assert sha256(data).hexdigest() == row["sha256"]
            else:
                assert "sha256" not in row
            count += 1
            total += len(data)
    assert count == result["safetensors"]["tensor_count"]
    assert total == result["safetensors"]["tensor_bytes"]


def test_inspection_rejects_ambiguous_detail_flag_before_loading(tmp_path):
    with pytest.raises(ValueError, match="details must be"):
        inspect_stock_model(tmp_path, details="False")


@pytest.mark.parametrize("family", ["gpt2", "llama", "mistral", "opt", "falcon"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loader_returns_the_exact_serialized_identity_in_its_copy_pass(
    tmp_path, monkeypatch, family, dtype
):
    reference = _model(family).to(dtype)
    _save(reference, tmp_path, max_shard_size=1536)
    report = inspect_stock_model(tmp_path, verify_weights=True)
    visit = stock_import._stream_tensor
    names = []

    def observe(stream, record, target, scratch, checksum):
        assert checksum
        names.append(record.name)
        return visit(stream, record, target, scratch, checksum)

    monkeypatch.setattr(stock_import, "_stream_tensor", observe)
    actual, digest = load_verified_stock_model(tmp_path)
    assert digest == report["model_sha256"]
    assert len(names) == len(set(names)) == report["safetensors"]["tensor_count"]
    for key, value in actual.state_dict().items():
        assert torch.equal(value, reference.state_dict()[key].float())
    assert not actual.training
    with pytest.raises(ValueError, match="Stock model SHA-256"):
        load_verified_stock_model(tmp_path, expected_model_sha256="1" * 64)


def test_unpinned_load_only_hashes_duplicated_weights(gpt2_checkpoint, monkeypatch):
    path, _ = gpt2_checkpoint
    visit = stock_import._stream_tensor
    checks = []

    def observe(stream, record, target, scratch, checksum):
        checks.append(checksum)
        return visit(stream, record, target, scratch, checksum)

    monkeypatch.setattr(stock_import, "_stream_tensor", observe)
    load_stock_model(path)
    assert checks and not any(checks)


@pytest.mark.parametrize("family", ["gpt2", "llama", "mistral", "opt", "falcon"])
def test_stock_pricing_streams_weights_and_matches_materialized_layout(
    family, tmp_path, monkeypatch
):
    _save(_model(family), tmp_path, max_shard_size="2KB")
    dense, digest = load_verified_stock_model(tmp_path)
    plan = StockPrecisionPlan(
        {
            "full": None,
            "int4": LayerCalibrationOptions(group_size=16, keep=2),
            "int8": LayerCalibrationOptions(bits=8, group_size=8, sparsity="2:4"),
        }
    )
    expected = estimate_precision_budget(dense, plan.expand(dense.config), max_rows=9)
    visited = []
    stream = stock_import._stream_tensor

    def record(source, tensor, target, scratch, checksum):
        assert target is None
        visited.append(tensor.name)
        return stream(source, tensor, target, scratch, checksum)

    def unexpected(*args, **kwargs):
        pytest.fail("Precision estimation allocated CPU model weights")

    monkeypatch.setattr(stock_import, "_stream_tensor", record)
    monkeypatch.setattr(stock_import, "_build_template", unexpected)
    before = torch.random.get_rng_state()
    with torch.inference_mode():
        actual = estimate_stock_budget(
            tmp_path, layers=plan, max_rows=9, expected_model_sha256=digest
        )
    assert torch.equal(before, torch.random.get_rng_state())
    assert actual == expected
    assert sorted(visited) == sorted(
        json.loads((tmp_path / _INDEX).read_bytes())["weight_map"]
    )


@pytest.mark.parametrize("family", ["gpt2", "llama", "mistral", "opt", "falcon"])
def test_checkpoint_price_matches_real_mixed_precision_model(tmp_path, family):
    source = tmp_path / "source"
    dense = _model(family)
    _save(dense, source)
    choices = {
        "dense": None,
        "narrow": LayerCalibrationOptions(
            bits=4, group_size=8, keep=2, activation_bits=4
        ),
        "wide": LayerCalibrationOptions(bits=8, group_size=16, sparsity="2:4"),
    }
    plan = StockPrecisionPlan(choices)
    names = list(plan.expand(dense.config))
    selected = {name: tuple(choices)[i % 3] for i, name in enumerate(names)}
    predicted = inspect_stock_model(
        source, precision_plan=plan, checkpoint_allocation=selected
    )
    assert not predicted["payload_verified"]
    prices = predicted["precision"]
    cost = prices["checkpoint"]
    packed = {}
    for name, label in selected.items():
        option = choices[label]
        if option is not None:
            packed[name] = PackedProjection.from_linear(
                dense.get_submodule(name),
                bits=option.bits,
                group_size=option.group_size,
                activation_bits=option.activation_bits,
                sparsity=option.sparsity,
                residual_columns=(0, 1) if option.keep else (),
            )
    plan_projection_bindings(dense, packed).apply()
    target = tmp_path / "saved"
    save_model_checkpoint(target, dense)
    wire = target.read_bytes()
    metadata = int.from_bytes(wire[8:16], "little")
    assert cost["manifest_bytes"] == metadata
    assert cost["tensor_bytes"] == len(wire) - 48 - metadata
    assert (
        prices["minimum_model_bytes"]
        <= cost["tensor_bytes"]
        <= prices["maximum_model_bytes"]
    )
    assert cost["checkpoint_bytes"] == len(wire)
    assert cost["packed_projections"] == len(packed)
    assert cost["manifest_within_limit"] is True


def test_checkpoint_allocation_needs_a_menu_before_opening_the_source():
    with pytest.raises(ValueError, match="requires a precision plan"):
        inspect_stock_model("missing", checkpoint_allocation={})


def _store_generation(path):
    index = path / _INDEX
    data = json.loads(index.read_text(encoding="utf-8"))
    names = sorted(set(data["weight_map"].values()))
    assert len(names) > 1
    manifest = sha256()
    for name in names:
        manifest.update(sha256((path / name).read_bytes()).digest())
    folder = path / f"model-shards-{manifest.hexdigest()}"
    folder.mkdir()
    for name in names:
        (path / name).rename(folder / name)
    data["weight_map"] = {
        key: f"{folder.name}/{member}" for key, member in data["weight_map"].items()
    }
    index.write_text(json.dumps(data), encoding="utf-8")
    return folder


def test_content_addressed_shards_preserve_stock_identity_and_budget(tmp_path):
    reference = _model("gpt2")
    _save(reference, tmp_path, max_shard_size=1024)
    before = inspect_stock_model(tmp_path, verify_weights=True)
    folder = _store_generation(tmp_path)
    assert "shard_generation" not in before
    generation = folder.name.removeprefix("model-shards-")
    summary = inspect_stock_model(tmp_path)
    assert summary["shard_generation"] == {"sha256": generation, "verified": False}
    after = inspect_stock_model(
        tmp_path, expected_model_sha256=before["model_sha256"], details=True
    )
    assert before["safetensors"] == after["safetensors"]
    assert after["model_sha256"] == before["model_sha256"]
    assert after["shard_generation"] == {"sha256": generation, "verified": True}
    assert folder.is_dir()
    reader, digest = load_verified_stock_model(tmp_path)
    assert digest == before["model_sha256"]
    _assert_same(reference, reader)
    plan = StockPrecisionPlan({"w4": LayerCalibrationOptions(group_size=8)})
    assert estimate_stock_budget(tmp_path, layers=plan) == estimate_precision_budget(
        reference, plan.expand(reference.config)
    )
    with pytest.raises(ValueError, match="byte limit"):
        inspect_stock_model(
            tmp_path, max_tensor_bytes=before["safetensors"]["tensor_bytes"] - 1
        )


@pytest.mark.parametrize(
    "change",
    ["mixed", "partial", "extra", "traversal", "prefix", "folder", "ordinal", "escape"],
)
def test_generation_has_one_root_and_complete_ordinal_range(tmp_path, change):
    folder = "model-shards-" + "a" * 64
    first = f"{folder}/model-00001-of-00002.safetensors"
    second = f"{folder}/model-00002-of-00002.safetensors"
    wrong = {
        "mixed": second.split("/")[-1],
        "partial": first,
        "extra": second.replace("of-00002", "of-00003"),
        "traversal": f"{folder}/../{second}",
        "prefix": second[1:],
        "folder": second.replace("a" * 64, "f" * 64),
        "ordinal": second.replace("model-00002", "model-00000"),
        "escape": "/" + second,
    }[change]
    (tmp_path / _INDEX).write_text(
        json.dumps({"weight_map": {"x": first, "y": wrong}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unsafe Safetensors shard path"):
        stock_import._index(tmp_path, 8192)


@pytest.mark.skipif(os.name != "posix", reason="requires local symlink support")
def test_generation_directory_cannot_be_a_symlink(tmp_path):
    _save(_model("llama"), tmp_path, max_shard_size=1024)
    folder = _store_generation(tmp_path)
    actual = folder.rename(tmp_path / "other")
    folder.symlink_to(actual, target_is_directory=True)
    with pytest.raises(ValueError, match="Cannot open local stock model file"):
        inspect_stock_model(tmp_path)


@pytest.mark.parametrize("change", ["metadata", "payload", "root"])
def test_scan_checks_exact_generation_bytes_even_without_a_model_pin(tmp_path, change):
    _save(_model("gpt2"), tmp_path, max_shard_size=1024)
    folder = _store_generation(tmp_path)
    file = next(folder.glob("*.safetensors"))
    if change == "root":
        other = folder.rename(tmp_path / ("model-shards-" + "a" * 64))
        index = tmp_path / _INDEX
        index.write_text(
            index.read_text(encoding="utf-8").replace(folder.name, other.name),
            encoding="utf-8",
        )
    elif change == "payload":
        data = bytearray(file.read_bytes())
        data[-4] ^= 1
        file.write_bytes(data)
    else:
        data = file.read_bytes()
        header_size = struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8 : 8 + header_size])
        header["__metadata__"]["note"] = "one more field"
        encoded = json.dumps(header).encode()
        file.write_bytes(
            struct.pack("<Q", len(encoded)) + encoded + data[8 + header_size :]
        )
    assert not inspect_stock_model(tmp_path)["payload_verified"]
    with pytest.raises(ValueError, match="generation SHA-256"):
        inspect_stock_model(tmp_path, verify_weights=True)
    with pytest.raises(ValueError, match="generation SHA-256"):
        load_stock_model(tmp_path)


def test_generation_stream_handles_tiny_tiles_and_index_reordering(
    tmp_path, monkeypatch
):
    reference = _model("llama")
    _save(reference, tmp_path, max_shard_size=1024)
    folder = _store_generation(tmp_path)
    index = tmp_path / _INDEX
    manifest = json.loads(index.read_bytes())
    manifest["weight_map"] = dict(reversed(manifest["weight_map"].items()))
    index.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(stock_import, "_IO_BYTES", 32)
    report = inspect_stock_model(tmp_path, details=True, verify_weights=True)
    assert report["safetensors"]["shards"] == len(list(folder.iterdir()))
    _assert_same(reference, load_stock_model(tmp_path))


def test_profile_pricing_distinguishes_binding_counts_from_checkpoint_counts(
    tmp_path, monkeypatch
):
    model = _model("gpt2")
    _save(model, tmp_path, max_shard_size=2048)
    _store_generation(tmp_path)
    names = ("transformer.h.0.attn.c_attn", "transformer.h.0.mlp.c_proj")
    profiles = profile_model_inputs(model, names, [torch.arange(8).reshape(1, 8)])
    menu = {
        name: {"f": None, "i": LayerCalibrationOptions(group_size=8, keep=1)}
        for name in names
    }
    actual = stock_import._load_weights
    observations = []

    def bound(directory, source, state, counts, **options):
        bindings = {id(state[name]) for name in source.records}
        assert set(counts) == bindings
        assert sum(counts.values()) == len(source.records)
        observations.append(set(options["profile_checks"]))
        return actual(directory, source, state, counts, **options)

    from slatequant import stock_inspection

    monkeypatch.setattr(stock_import, "_IO_BYTES", 16)
    monkeypatch.setattr(stock_inspection, "_load_weights", bound)
    report = inspect_stock_model(
        tmp_path,
        precision_plan=menu,
        input_profiles=profiles,
        checkpoint_budget=CheckpointBudget(),
        checkpoint_prices=True,
    )
    assert observations == [set(names)]
    assert report["payload_verified"]
    assert report["precision"]["checkpoint_counts"]["menu_sha256"]
    assert report["model_sha256"] == load_verified_stock_model(tmp_path)[1]
