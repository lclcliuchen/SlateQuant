"""Export local dense weights in the same byte order consumed by the stock loader."""

import json
import struct
from hashlib import sha256

import pytest
import torch

import slatequant.stock_export as export


@pytest.mark.parametrize(
    ("dtype", "label", "code"),
    [
        (torch.bool, "BOOL", "?"),
        (torch.uint8, "U8", "B"),
        (torch.int8, "I8", "b"),
        (torch.int16, "I16", "h"),
        (torch.int32, "I32", "i"),
        (torch.int64, "I64", "q"),
        (torch.float16, "F16", "e"),
        (torch.float32, "F32", "f"),
        (torch.float64, "F64", "d"),
    ],
)
def test_tensor_bytes_are_little_endian_and_bounded(dtype, label, code, monkeypatch):
    monkeypatch.setattr(export, "_IO_BYTES", 13)
    tensor = torch.arange(27).to(dtype).reshape(3, 3, 3)
    (field,) = export._export_fields({"first": tensor, "alias": tensor})
    assert field.name == "first" and field.dtype == label
    chunks = list(field.chunks())
    assert max(map(len, chunks)) <= 13
    expected = struct.pack("<27" + code, *tensor.flatten().tolist())
    assert b"".join(chunks) == expected
    assert field.size == len(expected)


def test_scalar_bfloat_and_empty_fields_preserve_exact_bits():
    scalar = torch.tensor(-1.0, dtype=torch.bfloat16)
    fields = export._export_fields(
        {"x": scalar, "empty": torch.empty(0, 5), "copy": scalar.clone()}
    )
    assert [f.size for f in fields] == [2, 0, 2]
    assert fields[0].dtype == "BF16"
    assert b"".join(fields[0].chunks()) == bytes([0x80, 0xBF])
    assert not list(fields[1].chunks())


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"": torch.tensor(1)},
        {"__metadata__": torch.empty(2)},
        {"x": object()},
        {"x": torch.empty(2, device="meta")},
        {"x": torch.nn.parameter.UninitializedParameter()},
        {"x": torch.ones(3, 2).T},
        {"x": torch.ones(2, dtype=torch.complex64)},
    ],
)
def test_invalid_state_has_no_tensor_stream(state):
    with pytest.raises(ValueError):
        export._export_fields(state)


@pytest.mark.parametrize(
    "tensor",
    [
        torch.tensor([1.0, float("inf")]),
        torch.tensor([0, 2], dtype=torch.uint8).view(torch.bool),
    ],
)
def test_tensor_stream_rejects_invalid_scalar_values(tensor):
    (field,) = export._export_fields({"important": tensor})
    with pytest.raises(ValueError, match="important"):
        list(field.chunks())


def test_shard_boundaries_account_for_escaped_names_offsets_and_alignment():
    read = pytest.importorskip("safetensors.torch").load
    state = {
        'left"part': torch.arange(24).float(),
        "β": torch.tensor(1.0),
        "end": torch.zeros(0),
        "next": torch.arange(100).half(),
        "final": torch.tensor([-2, 1, 3], dtype=torch.int32),
    }
    fields = export._export_fields(state)
    (one,) = export._partition(fields, None, 4096)
    assert export._partition(fields, one.size, one.payload) == (one,)
    parts = export._partition(fields, one.size - 1, one.payload)
    assert len(parts) == 2
    assert sum(part.payload for part in parts) == one.payload
    recovered = {}
    for part in parts:
        assert len(part.header) % 8 == 0
        header = json.loads(part.header)
        assert header["__metadata__"] == {"format": "pt"}
        data = (
            struct.pack("<Q", len(part.header))
            + part.header
            + b"".join(chunk for item in part.fields for chunk in item.chunks())
        )
        assert len(data) == part.size < one.size
        recovered.update(read(data))
    assert recovered.keys() == state.keys()
    for name, expected in state.items():
        assert torch.equal(recovered[name], expected)


def test_single_tensor_must_fit_even_when_payload_alone_fits():
    fields = export._export_fields({"a": torch.arange(11)})
    (part,) = export._partition(fields, None, 100)
    with pytest.raises(ValueError, match="header exceed"):
        export._partition(fields, part.size - 1, 100)
    with pytest.raises(ValueError, match="payload exceeds"):
        export._partition(fields, part.size, part.payload - 1)
    for cap in (False, 0, -1):
        with pytest.raises(ValueError):
            export._partition(fields, cap, 100)


def test_archive_limits_cover_all_headers_and_part_count(monkeypatch):
    fields = export._export_fields({"a": torch.ones(100), "b": torch.ones(100)})
    parts = export._partition(fields, 550, 800)
    assert len(parts) == 2
    with monkeypatch.context() as limit:
        limit.setattr(export, "_MAX_SHARDS", 1)
        with pytest.raises(ValueError, match="shard count"):
            export._partition(fields, 550, 800)
    header_bytes = sum(len(part.header) for part in parts)
    monkeypatch.setattr(export, "_HEADER_LIMIT", header_bytes - 1)
    with pytest.raises(ValueError, match="header byte"):
        export._partition(fields, 550, 800)


def test_index_uses_canonical_shard_names_and_counts_only_distinct_payloads(
    monkeypatch,
):
    shared = torch.arange(100)
    fields = export._export_fields({"α": shared, "β": shared.clone(), "alias": shared})
    files, index = export._weight_files(export._partition(fields, None, 1600))
    assert list(files) == ["model.safetensors"]
    assert index is None
    parts = export._partition(fields, 1000, 1600)
    files, index = export._weight_files(parts)
    expected = {
        "α": "model-00001-of-00002.safetensors",
        "β": "model-00002-of-00002.safetensors",
    }
    assert list(files) == list(expected.values())
    assert json.loads(index) == {
        "metadata": {"total_size": 1600},
        "weight_map": expected,
    }
    monkeypatch.setattr(export, "_INDEX_LIMIT", len(index))
    assert export._weight_files(parts)[1] == index
    monkeypatch.setattr(export, "_INDEX_LIMIT", len(index) - 1)
    with pytest.raises(ValueError, match="index byte limit"):
        export._weight_files(parts)
    with pytest.raises(ValueError, match="No Safetensors"):
        export._weight_files(())


@pytest.mark.parametrize("limit", [None, 4096])
def test_official_reader_loads_streamed_files_with_exact_receipts(
    tmp_path, limit, monkeypatch
):
    read = pytest.importorskip("safetensors.torch").load_file
    state = {
        "embed.weight": torch.arange(900).float().reshape(100, 9),
        "scale": torch.tensor(5.0),
        "proj.weight": torch.arange(1040).bfloat16().reshape(10, 104),
        "indices": torch.arange(100).long(),
    }
    monkeypatch.setattr(export, "_IO_BYTES", 35)
    parts = export._partition(export._export_fields(state), limit, 7000)
    receipts = export._write_weights(tmp_path, parts)
    assert len(receipts) == (1 if limit is None else 3)
    assert {f.name for f in receipts} == {p.name for p in tmp_path.iterdir()}
    found = {}
    for f in receipts:
        path = tmp_path / f.name
        assert path.stat().st_size == f.size
        assert sha256(path.read_bytes()).hexdigest() == f.sha256
        if path.suffix == ".safetensors":
            assert limit is None or f.size <= limit
            found.update(read(path))
    assert state.keys() == found.keys()
    for name, tensor in state.items():
        assert torch.equal(tensor, found[name]) and tensor.dtype == found[name].dtype


def test_output_file_cannot_be_replaced_or_sealed_at_wrong_length(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        export._write_file(path, [b"new"], 3)
    assert path.read_bytes() == b"original"
    with pytest.raises(ValueError, match="size changed"):
        export._write_file(tmp_path / "short", [b"one", b"two"], 7)


def test_export_description_keeps_stock_geometry_and_omits_loader_hints(decoder):
    from slatequant import load_stock_model

    model = load_stock_model(decoder)
    original = model.config
    original._name_or_path = "/local/checkpoint"
    original.tokenizer_class = "LocalTokenizer"
    original.trust_remote_code = True
    original.auto_map = {"AutoConfig": "other.Configuration"}
    original.experiment_note = "training directory"
    original.architectures = ["Other"]
    original.dtype = torch.bfloat16
    original._attn_implementation = "eager"
    original.rope_theta = 7301.0
    encoded, constructor, config = export._stock_description(model)
    settings = json.loads(encoded)
    assert not settings.keys() & {
        "_name_or_path",
        "tokenizer_class",
        "trust_remote_code",
        "auto_map",
        "experiment_note",
    }
    assert constructor is type(model) and type(config) is type(original)
    assert settings["architectures"] == [type(model).__name__]
    assert settings["dtype"] == "float32"
    assert config.rope_theta == 7301 and config._attn_implementation == "eager"
    assert original.dtype is torch.bfloat16 and original.architectures == ["Other"]
    assert original._name_or_path == "/local/checkpoint"


def test_export_rejects_unknown_model_and_nonlocal_attention(decoder, monkeypatch):
    from slatequant import load_stock_model

    model = load_stock_model(decoder)
    wrapper = torch.nn.Module()
    wrapper.config = model.config
    with pytest.raises(ValueError, match="unwrapped"):
        export._stock_description(wrapper)
    with pytest.raises(ValueError, match="stock"):
        export._stock_description(torch.nn.Linear(1, 2))
    model.config._attn_implementation = "custom"
    with pytest.raises(ValueError, match="attention"):
        export._stock_description(model)
    model.config._attn_implementation = "sdpa"
    monkeypatch.setattr(export, "_CONFIG_LIMIT", 10)
    with pytest.raises(ValueError, match="JSON byte limit"):
        export._stock_description(model)


def test_export_checks_the_stock_schema_without_allocating_a_second_decoder(decoder):
    from slatequant import load_stock_model

    model = load_stock_model(decoder)
    _, constructor, config = export._stock_description(model)
    seen = []

    def record(config):
        template = constructor(config)
        seen.append({p.device.type for p in template.parameters()})
        return template

    fields = export._checked_fields(model, record, config)
    assert seen == [{"meta"}]
    assert len(fields) == len(model.state_dict()) - 1
    assert "lm_head.weight" not in {f.name for f in fields}
    by_name = model.state_dict(keep_vars=True)
    assert all(f.tensor is by_name[f.name] for f in fields)


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("untied", "ties"),
        ("tied", "ties"),
        ("extra", "keys"),
        ("resized", "shape"),
        ("dtype", "FP32"),
        ("changed", "layers"),
        ("layer_count", "layer count"),
    ],
)
def test_export_requires_exact_state_topology(decoder, fault, reason):
    from slatequant import load_stock_model

    model = load_stock_model(decoder)
    block = model.model.layers[0]
    if fault == "untied":
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
    if fault == "tied":
        block.self_attn.v_proj.weight = block.self_attn.k_proj.weight
    if fault == "extra":
        model.register_buffer("unrelated", torch.ones(1))
    if fault == "resized":
        block.mlp.down_proj.weight = torch.nn.Parameter(torch.randn(1, 2))
    if fault == "dtype":
        model.half()
    if fault == "changed":
        block.mlp.act_fn = torch.nn.ReLU()
    if fault == "layer_count":
        model.config.num_hidden_layers = 10000
    _, constructor, config = export._stock_description(model)
    with pytest.raises(ValueError, match=reason):
        export._checked_fields(model, constructor, config)


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("missing", "missing files"),
        ("stray", "Unexpected"),
        ("truncated", "Truncated"),
        ("long", "integrity"),
        ("config", "integrity"),
        ("payload", "integrity"),
        ("index", "integrity"),
        ("size", "total size"),
    ],
)
def test_verifier_detects_late_writes_and_inventory_mismatch(
    tmp_path, monkeypatch, fault, reason
):
    monkeypatch.setattr(export, "_IO_BYTES", 16)
    fields = export._export_fields({"a": torch.arange(100), "b": torch.arange(100)})
    parts = export._partition(fields, 1000, 1600)
    files = export._write_weights(tmp_path, parts)
    config = tmp_path / "config.json"
    files += (export._write_file(config, [b"{}"], 2),)
    export._verify_stage(tmp_path, files, 1600)
    last = tmp_path / files[1].name
    if fault == "missing":
        last.unlink()
    elif fault == "stray":
        (tmp_path / "extra").touch()
    elif fault == "truncated":
        last.write_bytes(last.read_bytes()[:-1])
    elif fault == "long":
        last.write_bytes(last.read_bytes() + b"!")
    elif fault == "config":
        config.write_bytes(b"[]")
    elif fault in {"payload", "index"}:
        file = last if fault == "payload" else tmp_path / files[-2].name
        data = bytearray(file.read_bytes())
        data[-1] ^= 1
        file.write_bytes(data)
    with pytest.raises(ValueError, match=reason):
        export._verify_stage(tmp_path, files, 1600 + (fault == "size"))


@pytest.mark.parametrize("limit", [None, 4200])
def test_public_export_round_trip_preserves_ties_and_receipts(decoder, tmp_path, limit):
    from slatequant import StockExport, StockFile, load_stock_model, save_stock_model

    model = load_stock_model(decoder)
    path = tmp_path / "export"
    payload = sum(p.numel() * p.element_size() for p in model.parameters())
    report = save_stock_model(
        path, model, max_shard_bytes=limit, max_tensor_bytes=payload
    )
    assert isinstance(report, StockExport)
    assert report.shards == len(list(path.glob("*.safetensors")))
    assert (report.shards == 1) == (limit is None)
    assert report.model_type == "llama" and report.tensor_bytes == payload
    assert report.tensors == len(list(model.parameters()))
    assert report.file_bytes == sum(p.stat().st_size for p in path.iterdir())
    assert all(isinstance(f, StockFile) for f in report.files)
    assert save_stock_model(tmp_path / "again", model, max_shard_bytes=limit) == report
    loaded = load_stock_model(path)
    assert loaded.lm_head.weight is loaded.get_input_embeddings().weight
    for name, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[name])
    with pytest.raises(ValueError, match="payload"):
        save_stock_model(tmp_path / "limited", model, max_tensor_bytes=payload - 1)
    assert not (tmp_path / "limited").exists()


@pytest.mark.parametrize("fault", ["invalid", "full", "corruption", "sync"])
def test_late_abort_cleans_staging_without_touching_the_input(
    decoder, tmp_path, monkeypatch, fault
):
    from slatequant import load_stock_model, save_stock_model

    model = load_stock_model(decoder)
    destination = tmp_path / "output"
    original = {path: path.read_bytes() for path in decoder.iterdir()}

    def fail(*args):
        raise OSError("storage error")

    if fault == "invalid":
        model.model.norm.weight.detach()[-1] = torch.nan
    elif fault == "sync":
        monkeypatch.setattr(export, "_sync_directory", fail)
    else:
        write = export._write_weights

        def after_writes(stage, parts):
            files = write(stage, parts)
            if fault == "full":
                fail()
            with (stage / files[-2].name).open("ab") as stream:
                stream.write(b"x")
            return files

        monkeypatch.setattr(export, "_write_weights", after_writes)

    with pytest.raises(
        (OSError, ValueError), match="Non-finite|integrity|storage error"
    ):
        save_stock_model(destination, model, max_shard_bytes=4400)
    assert list(tmp_path.iterdir()) == [decoder]
    assert {path: path.read_bytes() for path in decoder.iterdir()} == original


def test_publication_preserves_concurrent_creator_and_preexisting_paths(
    decoder, tmp_path, monkeypatch
):
    from slatequant import load_stock_model, save_stock_model

    model = load_stock_model(decoder)
    destination = tmp_path / "new"
    finish = export._publish_new_directory

    def conflict(stage, target):
        target.mkdir()
        finish(stage, target)

    monkeypatch.setattr(export, "_publish_new_directory", conflict)
    with pytest.raises(FileExistsError):
        save_stock_model(destination, model)
    assert list(destination.iterdir()) == []
    destination.rmdir()
    destination.write_bytes(b"owned")
    with pytest.raises(FileExistsError):
        save_stock_model(destination, model)
    assert destination.read_bytes() == b"owned"
    assert set(tmp_path.iterdir()) == {decoder, destination}
