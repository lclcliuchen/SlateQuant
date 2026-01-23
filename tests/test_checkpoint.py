import errno
from copy import deepcopy
from hashlib import sha256

import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    checkpoint,
    load_bundle,
    plan_projection_bindings,
    save_bundle,
)


class TiedNetwork(nn.Module):
    def __init__(self, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(17, 8)
        self.hidden = nn.Linear(8, 8)
        self.shared = self.hidden
        self.head = nn.Linear(8, 17, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer("temperature", torch.tensor(0.75))
        self.register_buffer("empty", torch.empty((4, 0), dtype=torch.float64))
        self.register_buffer("half_table", torch.arange(8, dtype=torch.bfloat16))
        self.register_buffer("enabled", torch.tensor([True, False]), persistent=False)
        self.register_buffer("alias_flag", self.enabled, persistent=False)
        self.register_buffer("indices", torch.tensor([0, 2], dtype=torch.int16))
        with torch.no_grad():
            for value in self.parameters():
                value.uniform_(-1, 1, generator=generator)

    def forward(self, input_ids):
        inputs = self.embed(input_ids)
        features = self.shared(self.hidden(inputs).tanh()) + inputs
        return self.head(features) * self.temperature


def _bound(model, **options):
    quant = PackedProjection.from_weight(
        model.hidden.weight,
        bias=model.hidden.bias,
        group_size=8,
        **options,
    )
    plan_projection_bindings(model, {"hidden": quant}).apply()
    return model


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "bits": 8,
            "activation_mode": "affine",
            "activation_bits": 4,
            "residual_columns": [4],
        },
        {"bits": 4, "activation_mode": "min-offset", "activation_dtype": "bfloat16"},
        {"sparsity": "2:4", "residual_columns": [0, 1, 2, 3]},
    ],
)
def test_checkpoint_reloads_tied_parameters_shared_modules_and_typed_buffers(
    tmp_path, options
):
    source = _bound(TiedNetwork(61).eval(), **options)
    source.temperature.fill_(0.125)
    source.enabled.logical_not_()
    template = TiedNetwork(99)
    before = {
        key: value.detach().clone() for key, value in template.state_dict().items()
    }
    path = tmp_path / "causal.qmc"
    checkpoint.save_model_checkpoint(path, source)
    restored = checkpoint.load_model_checkpoint(path, template)
    assert restored is not template
    assert restored.hidden is restored.shared and source.hidden is source.shared
    assert restored.embed.weight is restored.head.weight
    assert restored.embed.weight is not template.embed.weight
    assert restored.alias_flag is restored.enabled
    assert "enabled" not in restored.state_dict()
    assert restored.half_table.dtype == torch.bfloat16
    assert restored.empty.shape == (4, 0) and restored.indices.dtype == torch.int16
    assert not restored.training and template.training
    assert isinstance(template.hidden, nn.Linear) and template.hidden is template.shared
    for name, expected in before.items():
        torch.testing.assert_close(
            template.state_dict()[name], expected, rtol=0, atol=0
        )
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(
            restored.state_dict()[name], expected, rtol=0, atol=0
        )
    assert restored.hidden.shape == source.hidden.shape
    assert restored.enabled.tolist() == [False, True]
    tokens = torch.tensor([[1, 8, 3], [6, 5, 4]])
    torch.testing.assert_close(restored(tokens), source(tokens), rtol=0, atol=0)

    legacy = tmp_path / "layer.sqpack"
    save_bundle(legacy, {"hidden": source.hidden})
    assert load_bundle(legacy)["hidden"].shape == source.hidden.shape
    with pytest.raises(ValueError, match="checkpoint header"):
        checkpoint.load_model_checkpoint(legacy, template)


def _wire(path):
    data = path.read_bytes()
    (length,) = checkpoint._LENGTH.unpack(data[8:16])
    return checkpoint.json.loads(data[16 : 16 + length]), data[16 + length : -32]


def _wire_write(path, manifest, payload, *, encode=True):
    encoded = checkpoint._metadata(manifest) if encode else manifest
    content = (
        checkpoint._MAGIC + checkpoint._LENGTH.pack(len(encoded)) + encoded + payload
    )
    path.write_bytes(content + sha256(content).digest())


@pytest.mark.parametrize(
    "issue", ["untie", "split module", "dtype", "shape", "persistent"]
)
def test_template_inventory_rejects_mismatched_graph_or_tensors(tmp_path, issue):
    path = tmp_path / "causal.qmc"
    checkpoint.save_model_checkpoint(path, _bound(TiedNetwork(61).eval()))
    target = TiedNetwork(92)
    if issue == "untie":
        target.head.weight = nn.Parameter(target.embed.weight.detach().clone())
    elif issue == "split module":
        target.shared = deepcopy(target.hidden)
    elif issue == "dtype":
        target.indices = target.indices.long()
    elif issue == "shape":
        target.half_table = torch.zeros(1, dtype=torch.bfloat16)
    else:
        target._non_persistent_buffers_set.remove("enabled")
    snapshot = {name: tensor.clone() for name, tensor in target.state_dict().items()}
    with pytest.raises(
        ValueError, match="registered module topology|registered tensors"
    ):
        checkpoint.load_model_checkpoint(path, target)
    assert target.training and isinstance(target.hidden, nn.Linear)
    for name, expected in snapshot.items():
        torch.testing.assert_close(target.state_dict()[name], expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "issue", ["extra field", "duplicate keys", "array shape", "bad projection"]
)
def test_checkpoint_rejects_malformed_manifest_before_loading(tmp_path, issue):
    path = tmp_path / "causal.qmc"
    checkpoint.save_model_checkpoint(path, _bound(TiedNetwork(61).eval()))
    manifest, payload = _wire(path)
    if issue == "extra field":
        manifest["executable"] = "__main__"
    elif issue == "duplicate keys":
        duplicate = (
            b'{"schema":"slatequant-model/1",' + checkpoint._metadata(manifest)[1:]
        )
        _wire_write(path, duplicate, payload, encode=False)
    elif issue == "array shape":
        manifest["tensors"][0]["shape"] = [True]
    else:
        manifest["projections"][0]["shape"]["group_size"] = 0
    if issue != "duplicate keys":
        _wire_write(path, manifest, payload)
    with pytest.raises(ValueError, match="schema|JSON|registered tensors|Group size"):
        checkpoint.load_model_checkpoint(path, TiedNetwork(92))


def test_payload_integrity_and_byte_limits_preserve_the_caller_and_old_file(
    tmp_path, monkeypatch
):
    path = tmp_path / "causal.qmc"
    source = _bound(TiedNetwork(61).eval())
    checkpoint.save_model_checkpoint(path, source)
    data = path.read_bytes()
    template = TiedNetwork(92)
    kept = template.embed.weight.detach().clone()
    with pytest.raises(ValueError, match="byte limit"):
        checkpoint.save_model_checkpoint(path, source, max_tensor_bytes=1)
    with pytest.raises(ValueError, match="byte limit"):
        checkpoint.load_model_checkpoint(path, template, max_tensor_bytes=1)

    def broken_writer(stream, tensor, digest):
        stream.write(b"partial")
        raise OSError(errno.EIO, "Checkpoint tensor write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_write_tensor", broken_writer)
        with pytest.raises(OSError) as failure:
            checkpoint.save_model_checkpoint(path, source)
        assert failure.value.errno == errno.EIO
        fresh = tmp_path / "first.qmc"
        with pytest.raises(OSError) as failure:
            checkpoint.save_model_checkpoint(fresh, source, overwrite=False)
        assert failure.value.errno == errno.EIO
        assert not fresh.exists()
    assert path.read_bytes() == data
    assert sorted(tmp_path.iterdir()) == [path]
    _, payload = _wire(path)
    first_payload = len(data) - len(payload) - 32
    corrupt = bytearray(data)
    corrupt[first_payload] ^= 1
    for modified, message in (
        (data[:-1], "size"),
        (data + b"x", "size"),
        (corrupt, "checksum"),
    ):
        path.write_bytes(modified)
        with pytest.raises(ValueError, match=message):
            checkpoint.load_model_checkpoint(path, template)
        assert template.training and template.head.weight is template.embed.weight
        torch.testing.assert_close(template.embed.weight, kept, rtol=0, atol=0)


def test_checkpoint_rejects_unsupported_registered_storage_relationships(tmp_path):
    source = _bound(TiedNetwork(61).eval())
    path = tmp_path / "causal.qmc"
    source.register_buffer("view", source.embed.weight.detach().view(-1))
    with pytest.raises(ValueError, match="share storage"):
        checkpoint.save_model_checkpoint(path, source)
    del source.view
    source.register_buffer("bytes_of_projection", source.hidden.codes)
    with pytest.raises(ValueError, match="share storage"):
        checkpoint.save_model_checkpoint(path, source)
    del source.bytes_of_projection
    source.register_buffer(
        "left_array", torch.from_numpy(source.temperature.numpy().reshape(-1))
    )
    with pytest.raises(ValueError, match="share storage"):
        checkpoint.save_model_checkpoint(path, source)
    del source.left_array
    source.register_buffer("strided", torch.zeros((2, 4)).T)
    with pytest.raises(ValueError, match="contiguous CPU"):
        checkpoint.save_model_checkpoint(path, source)
    assert not path.exists()


def test_checkpoint_rejects_hooks_on_replaced_layers(tmp_path):
    source = _bound(TiedNetwork(61).eval())
    path = tmp_path / "causal.qmc"
    with source.hidden.register_forward_hook(
        lambda module, args, value: value.square()
    ):
        with pytest.raises(ValueError, match="unhooked PackedProjection"):
            checkpoint.save_model_checkpoint(path, source)
    assert not path.exists()


def test_retained_tensor_payload_is_chunked_and_little_endian(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_CHUNK_SIZE", 16)
    source = _bound(TiedNetwork(61).eval())
    source.indices[:] = torch.tensor([0x1234, -2], dtype=torch.int16)
    path = tmp_path / "causal.qmc"
    checkpoint.save_model_checkpoint(path, source)
    restored = checkpoint.load_model_checkpoint(path, TiedNetwork(92))
    torch.testing.assert_close(restored.indices, source.indices, rtol=0, atol=0)
    manifest, payload = _wire(path)
    offset = 0
    for record in manifest["tensors"]:
        module, key, _, _ = record["aliases"][0]
        tensor = getattr(source.get_submodule(module), key)
        width = tensor.numel() * tensor.element_size()
        if key == "indices":
            assert payload[offset : offset + width] == bytes.fromhex("3412feff")
            break
        offset += width
    else:
        raise AssertionError("Missing registered index tensor")
