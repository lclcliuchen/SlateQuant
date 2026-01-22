"""Decoder sensitivity grouping and resource limits."""

from types import SimpleNamespace

import pytest

from slatequant import StockBlockPlan
from slatequant._sensitivity import _trial_layers, _trial_options


def _groups(config, names, group_by="block", layers=None, limit=16):
    return _trial_layers(
        config, names, group_by=group_by, layers=layers, max_trials=limit
    )


@pytest.mark.parametrize("family", ["gpt2", "llama", "mistral", "opt", "falcon"])
def test_partial_block_selection_uses_numeric_order_and_only_requested_layers(family):
    config = SimpleNamespace(model_type=family, num_hidden_layers=12)
    groups = [tuple(block) for block in StockBlockPlan().groups(config)]
    a, b, c, d = groups[2][0], groups[2][-1], groups[10][1], groups[9][1]
    available = [c, b, a, d]
    assert _groups(config, available, layers=(c, b, a)) == ((a, b), (c,))
    assert _groups(config, available) == ((a, b), (d,), (c,))
    assert _groups(config, available, "joint", layers=(c, a, b)) == (
        tuple(sorted((c, b, a))),
    )
    assert _groups(config, available, "layer") == tuple((x,) for x in sorted(available))


@pytest.mark.parametrize(
    "args, message",
    [
        (("invalid", None, 3), "Group restorations"),
        (("joint", ["layer"], 1), "nonempty tuple"),
        (("block", (), 1), "nonempty tuple"),
        (("layer", (" ",), 1), "nonempty tuple"),
        (("layer", (1,), 1), "nonempty tuple"),
        (("layer", ("l", "l"), 1), "distinct"),
        (("layer", None, False), "trial limit"),
        (("block", None, 0), "trial limit"),
    ],
)
def test_malformed_filter_rejected_before_loading_config(args, message):
    with pytest.raises(ValueError, match=message):
        _trial_options(*args)


def test_requested_selection_cannot_be_silently_truncated():
    config = SimpleNamespace(model_type="llama", num_hidden_layers=1)
    block = tuple(StockBlockPlan().groups(config)[0])
    with pytest.raises(ValueError, match="7 restoration trials"):
        _groups(config, block, "layer", limit=6)
    assert _groups(config, block, "block", limit=1) == (block,)
    with pytest.raises(ValueError, match="unexpected names"):
        _groups(config, block, layers=(block[1], "missing"))
    with pytest.raises(ValueError, match="No decoder block"):
        _groups(config, [*block, "outside"])
    with pytest.raises(ValueError, match="Expected packed layers"):
        _groups(config, [])
