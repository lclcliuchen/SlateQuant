"""Local decoder precision menus, fit data and ranking contracts."""

from types import SimpleNamespace

import pytest

from quik import LayerCalibrationOptions, StockPrecisionPlan


def test_block_choices_are_frozen_on_input_and_independent_on_expansion():
    options = LayerCalibrationOptions(group_size=32)
    menu = {"w4": options, "float": None}
    plan = StockPrecisionPlan(menu, blocks=(2, 0))
    menu.clear()
    config = SimpleNamespace(model_type="gpt2", num_hidden_layers=3)
    choices = plan.expand(config)
    assert list(choices)[0] == "transformer.h.0.attn.c_attn"
    assert list(choices)[-1] == "transformer.h.2.mlp.c_proj"
    assert len(choices) == 8
    assert len({id(item) for item in choices.values()}) == 8
    choices["transformer.h.0.attn.c_attn"].clear()
    assert all(
        row == {"w4": options, "float": None} for row in plan.expand(config).values()
    )
    with pytest.raises(TypeError):
        plan.choices["float"] = options


@pytest.mark.parametrize("choices", [{}, None, {"  ": None}, {False: None}])
def test_block_choices_require_nonempty_named_menus(choices):
    with pytest.raises(ValueError, match="precision choices"):
        StockPrecisionPlan(choices)


def test_block_choices_refuse_invalid_labels_and_bounds():
    with pytest.raises(TypeError, match="LayerCalibrationOptions"):
        StockPrecisionPlan({"misconfigured": 8})
    with pytest.raises(ValueError, match="distinct"):
        StockPrecisionPlan({"full": None}, blocks=(0, 0))
    plan = StockPrecisionPlan({"full": None}, blocks=(2,))
    with pytest.raises(ValueError, match="exceeds"):
        plan.expand(SimpleNamespace(model_type="gpt2", num_hidden_layers=2))
