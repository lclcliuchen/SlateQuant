"""Full-stream activation statistics for local decoder layers."""

import json

import pytest
import torch

from quik import load_stock_model, profile_stock_inputs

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
