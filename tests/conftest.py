"""Offline stock decoder assets shared by calibration and inference tests."""

import pytest
import torch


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
