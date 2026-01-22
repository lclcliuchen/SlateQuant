"""Architecture selection can be inspected without importing model packages."""

from types import SimpleNamespace

import pytest

from slatequant import StockBlockPlan


@pytest.mark.parametrize("family", ["gpt2", "llama", "mistral", "opt", "falcon"])
def test_validated_block_indices_match_projection_order(family):
    config = SimpleNamespace(num_hidden_layers=5, model_type=family)
    assert StockBlockPlan().indices(config) == tuple(range(5))
    plan = StockBlockPlan(blocks=(4, 1, 0))
    assert plan.indices(config) == (0, 1, 4)
    assert plan.blocks == (4, 1, 0)
    for block, mapping in zip(plan.indices(config), plan.groups(config), strict=True):
        assert all(f".{block}." in path for path in mapping)
    with pytest.raises(ValueError, match="last index"):
        StockBlockPlan(blocks=(5,)).indices(config)


@pytest.mark.parametrize(
    "family, depth", [("custom", 1), ("opt", 0), ("falcon", False)]
)
def test_invalid_layout_has_no_selectable_indices(family, depth):
    config = SimpleNamespace(model_type=family, num_hidden_layers=depth)
    with pytest.raises(ValueError):
        StockBlockPlan().indices(config)
