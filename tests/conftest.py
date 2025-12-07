"""Offline stock decoder assets shared by calibration and inference tests."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from quik import inspect_stock_model


@pytest.fixture
def decoder(tmp_path):
    tr = pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(318)
        model = tr.LlamaForCausalLM(
            tr.LlamaConfig(
                num_hidden_layers=1,
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
                vocab_size=61,
                max_position_embeddings=32,
                tie_word_embeddings=True,
            )
        ).eval()
    folder = tmp_path / "decoder"
    model.save_pretrained(folder, safe_serialization=True)
    return folder


@pytest.fixture
def byte_examples(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(directory))
    return directory


@pytest.fixture
def byte_decoder(tmp_path):
    tr = pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(681)
        model = tr.GPT2LMHeadModel(
            tr.GPT2Config(
                vocab_size=256,
                n_embd=16,
                n_layer=2,
                n_head=2,
                n_positions=64,
                bos_token_id=None,
                eos_token_id=None,
                use_cache=False,
            )
        ).eval()
    training = tmp_path / "corpus"
    training.mkdir()
    folder = training / "gpt2"
    model.save_pretrained(folder, safe_serialization=True)
    identity = inspect_stock_model(folder, verify_weights=True)["model_sha256"]
    spans = {
        "train": b"evening " * 100,
        "validation": b"test" * 64,
        "fit": b"fit " * 64,
        "ranking": b"rank" * 64,
        "heldout": b"held" * 128,
    }
    receipt = {
        "schema": "quik-byte-decoders/1",
        "context": 64,
        "tokenizer_sha256": "d" * 64,
        "corpus_sha256": sha256(b"".join(spans.values())).hexdigest(),
        "decoders": {"gpt2": {"model_sha256": identity}},
        "regions": {
            role: {"tokens": len(data), "sha256": sha256(data).hexdigest()}
            for role, data in spans.items()
        },
    }
    for role, data in spans.items():
        value = (
            {"text": data.decode()} if role in ("train", "validation") else list(data)
        )
        (training / f"{role}.jsonl").write_text(json.dumps(value) + "\n")
    (training / "training.json").write_text(json.dumps(receipt) + "\n")
    return training
