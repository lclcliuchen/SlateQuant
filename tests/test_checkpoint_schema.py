"""Check checkpoint graphs before allocating any destination tensors."""

import json
from hashlib import sha256

import pytest
import torch
from torch import nn

from slatequant import PackedProjection, checkpoint, plan_projection_bindings


def _shared(tmp_path):
    block = nn.Sequential(nn.Linear(9, 7), nn.Linear(7, 3))
    model = nn.ModuleDict({"left": block, "right": block}).eval()
    block.register_buffer("position", torch.arange(7))
    projection = PackedProjection.from_linear(block[0], group_size=4)
    plan_projection_bindings(model, {"left.0": projection}).apply()
    source = tmp_path / "network.qmc"
    checkpoint.save_model_checkpoint(source, model)
    return source


def _replace(source, change):
    raw = source.read_bytes()
    size = checkpoint._LENGTH.unpack(raw[8:16])[0]
    manifest = json.loads(raw[16 : 16 + size])
    change(manifest)
    encoded = checkpoint._metadata(manifest)
    content = (
        raw[:8] + checkpoint._LENGTH.pack(len(encoded)) + encoded + raw[16 + size : -32]
    )
    source.write_bytes(content + sha256(content).digest())


def _reject(path, match):
    def unexpected():
        pytest.fail("Invalid graph reached the template factory")

    with pytest.raises(ValueError, match=match):
        checkpoint._load_owned_model_checkpoint(
            path, unexpected, max_tensor_bytes=10**6, max_shard_bytes=None
        )
    out = path.with_suffix(".parts")
    with pytest.raises(ValueError, match=match):
        checkpoint.shard_model_checkpoint(path, out, max_shard_bytes=79)
    assert not out.exists()


def test_shared_parents_keep_complete_children_across_shards(tmp_path):
    source = _shared(tmp_path)
    digest = checkpoint.shard_model_checkpoint(
        source, tmp_path / "parts", max_shard_bytes=79
    )
    assert digest == sha256(source.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.clear(),
        lambda m: m[0].update(type=[]),
        lambda m: m[1].update(paths=[[]]),
        lambda m: m[2].update(unknown=True),
        lambda m: m[1]["paths"].reverse(),
        lambda m: m[0]["paths"].append("root-alias"),
        lambda m: m[1]["paths"].append("right"),
        lambda m: m[2].update(paths=["left.0", "right..0"]),
        lambda m: m[2].update(type="other"),
        lambda m: m[2]["paths"].pop(),
        lambda m: m[2].update(paths=["left.0", "unknown.0"]),
        lambda m: m[3].update(paths=["left.0.child", "right.0.child"]),
        lambda m: m.append({"paths": [m[2]["paths"].pop()], "type": m[2]["type"]}),
    ],
)
def test_bad_modules_rejected_even_with_fresh_internal_checksum(tmp_path, change):
    path = _shared(tmp_path)
    _replace(path, lambda data: change(data["modules"]))
    _reject(path, "registered module topology")


_LEFT = ["left", "position", "buffer", True]
_RIGHT = ["right", "position", "buffer", True]


@pytest.mark.parametrize(
    "aliases",
    [
        [],
        [_RIGHT, _LEFT],
        [_LEFT],
        [_LEFT, _LEFT, _RIGHT],
        [[], _RIGHT],
        [[[], "position", "buffer", True], _RIGHT],
        [["unregistered", "position", "buffer", True], _RIGHT],
        [["left.0", "position", "buffer", True], _RIGHT],
        [["left", "0", "buffer", True], _RIGHT],
        [["left", "slot.name", "buffer", True], _RIGHT],
        [["left", "position", "other", True], _RIGHT],
        [["left", "position", "buffer", 0], _RIGHT],
        [["left", "position", "buffer", False], _RIGHT],
        [["left", "position", "parameter", False], _RIGHT],
    ],
)
def test_broken_tensor_aliases_never_reach_template_or_shards(tmp_path, aliases):
    path = _shared(tmp_path)

    def edit(manifest):
        tensor = manifest["tensors"][0]
        assert tensor["aliases"] == [_LEFT, _RIGHT]
        tensor["aliases"] = aliases

    _replace(path, edit)
    _reject(path, "registered tensors")


def test_reordered_tensors_cannot_reassign_weight_bytes_to_another_binding(tmp_path):
    path = _shared(tmp_path)
    _replace(path, lambda manifest: manifest["tensors"].reverse())
    _reject(path, "alias order")


@pytest.mark.parametrize(
    "issue",
    ["unknown", "missing", "extra", "negative", "Boolean", "tying", "nonfinite"],
)
def test_stock_signature_validation_precedes_template_creation(tmp_path, issue):
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    with torch.random.fork_rng(devices=[]):
        dense = GPT2LMHeadModel(
            GPT2Config(n_layer=1, n_embd=8, n_head=1, n_positions=16, vocab_size=23)
        ).eval()
    data = checkpoint._model_architecture(dense)
    checkpoint._validate_architecture(data)
    if issue == "unknown":
        data["name"] = []
    elif issue == "missing":
        del data["n_inner"]
    elif issue == "extra":
        data["undeclared"] = 0
    elif issue == "negative":
        data["vocab_size"] = -1
    elif issue == "Boolean":
        data["hidden_size"] = True
    elif issue == "tying":
        data["tie_word_embeddings"] = 1
    else:
        data["layer_norm_epsilon"] = float("inf")
        with pytest.raises(ValueError, match="architecture metadata"):
            checkpoint._validate_architecture(data)
        return
    path = _shared(tmp_path)
    _replace(
        path,
        lambda manifest: manifest.update(
            schema="slatequant-model/2", architecture=data
        ),
    )
    _reject(path, "architecture metadata")


def test_writer_checks_stock_signature_before_publishing(tmp_path, monkeypatch):
    destination = _shared(tmp_path)
    previous = destination.read_bytes()
    graph = nn.Sequential(nn.Linear(5, 3)).eval()
    layer = PackedProjection.from_linear(graph[0], group_size=4)
    plan_projection_bindings(graph, {"0": layer}).apply()
    monkeypatch.setattr(checkpoint, "_model_architecture", lambda _: {"name": "gpt2"})
    with pytest.raises(ValueError, match="architecture metadata"):
        checkpoint.save_model_checkpoint(destination, graph)
    assert list(tmp_path.iterdir()) == [destination]
    assert destination.read_bytes() == previous
