"""Inspect decoder sensitivity on local weight files and separate ranking data."""

import json
from copy import deepcopy

import pytest
import torch

from quik import (
    PackedProjection,
    analyze_stock_sensitivity,
    plan_projection_bindings,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
    save_stock_model,
    score_stock_checkpoint,
)

_LAYERS = (
    "transformer.h.0.attn.c_attn",
    "transformer.h.0.mlp.c_proj",
    "transformer.h.1.mlp.c_fc",
)


def _inputs(tmp_path, *, shards=False):
    stock = pytest.importorskip("transformers")
    torch.manual_seed(31044)
    config = stock.GPT2Config(
        n_embd=16, n_layer=2, n_head=2, n_positions=24, vocab_size=37
    )
    dense = stock.GPT2LMHeadModel(config).eval()
    packed = deepcopy(dense)
    plan_projection_bindings(
        packed,
        {
            name: PackedProjection.from_linear(
                dense.get_submodule(name),
                bits=4,
                group_size=8,
                activation_bits=4,
                residual_columns=(2, 4),
            )
            for name in _LAYERS
        },
    ).apply()
    reference = tmp_path / "dense"
    save_stock_model(reference, dense)
    archive = tmp_path / "packed"
    if shards:
        save_sharded_model_checkpoint(archive, packed, max_shard_bytes=1024)
    else:
        save_model_checkpoint(archive, packed)
    documents = tmp_path / "ranking.jsonl"
    documents.write_bytes(b"[1,3,4,5,2,9,8,7]\n[2,1,5,6]\n")
    options = dict(
        reference=reference, workload="sensitivity", context_size=5, stride=2
    )
    return (archive, reference / "config.json", documents), options


@pytest.mark.parametrize("shards", [False, True])
def test_sensitivity_starts_at_deployed_model_and_can_restore_all(tmp_path, shards):
    files, options = _inputs(tmp_path, shards=shards)
    reference = score_stock_checkpoint(*files, **options, compare_distributions=True)
    pinned = {
        f"expected_{key}": reference[key]
        for key in ("reference_sha256", "checkpoint_sha256")
    }
    result = analyze_stock_sensitivity(*files, **options, **pinned)
    for name in (
        "model_type",
        "attention_implementation",
        "reference_sha256",
        "checkpoint_sha256",
    ):
        assert result[name] == reference.pop(name)
    assert result["baseline"] == reference
    assert [t["layers"] for t in result["trials"]] == [[name] for name in _LAYERS]
    assert result["baseline"]["scored_tokens"] == 10
    assert (
        len(analyze_stock_sensitivity(*files, **options, group_by="block")["trials"])
        == 2
    )
    (restored,) = analyze_stock_sensitivity(*files, **options, group_by="joint")[
        "trials"
    ]
    assert restored["distribution"]["total_variation"]["maximum"] == 0.0
    assert restored["restored"] == reference["dense"]
    assert (
        restored["storage"]["logical_tensor_bytes"]
        == reference["storage"]["dense_model"]["logical_tensor_bytes"]
    )
    json.dumps(result, allow_nan=False)
