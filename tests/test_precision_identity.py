"""Verify canonical budget menu identities across allocation and search."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from slatequant import (
    CheckpointBudget,
    LayerCalibrationOptions,
    StockPrecisionPlan,
    inspect_stock_model,
)

_TARGET = "model.layers.0.mlp.down_proj"


def identity(decoder, choices, *, verified=False):
    return inspect_stock_model(
        decoder,
        precision_plan=choices,
        verify_weights=verified,
        checkpoint_budget=CheckpointBudget(),
    )["precision"]["checkpoint_counts"]["menu_sha256"]


def test_expanded_order_and_effective_option_defaults(decoder):
    implicit = LayerCalibrationOptions(
        bits=np.int64(4),
        weight_method="gptq",
        group_size=np.int32(8),
        keep_fraction=Fraction(1, 8),
        gptq_damping=Fraction(1, 32),
    )
    explicit = LayerCalibrationOptions(
        bits=4,
        weight_method="gptq",
        group_size=8,
        activation_bits=8,
        keep=4,
        gptq_damping=0.03125,
    )
    first = {_TARGET: {"半": implicit, "dense": None}}
    second = {_TARGET: {"dense": None, "半": explicit}}
    header = identity(decoder, first)
    assert header == identity(decoder, second, verified=True)
    assert len(header) == 64 and int(header, 16) > 0


@pytest.mark.parametrize(
    "replacement",
    [
        {"activation_bits": 4},
        {"activation_mode": "affine"},
        {"keep": 0, "residual_columns": [5, 7]},
        {"residual_selection": "activation-peak"},
        {"weight_method": "gptq"},
        {"gptq_block_size": 32},
        {"gptq_damping": 0.25},
        {"sparsity": "2:4"},
        {"bits": 8},
        {"group_size": 32},
    ],
)
def test_changed_settings_are_distinct_even_at_identical_tensor_cost(
    decoder, replacement
):
    option = LayerCalibrationOptions(keep=2, group_size=16)
    if any(key.startswith("gptq_") for key in replacement):
        option = replace(option, weight_method="gptq")
    assert identity(decoder, {_TARGET: {"same": option}}) != identity(
        decoder, {_TARGET: {"same": replace(option, **replacement)}}
    )


def test_block_plan_and_explicit_bindings_have_identical_hashes(decoder):
    menu = {"fp": None, "small": LayerCalibrationOptions(group_size=8)}
    plan = StockPrecisionPlan(menu, blocks=(0,))
    report = inspect_stock_model(decoder, precision_plan=plan)
    layers = report["precision"]["layer_bytes"]
    explicit = dict.fromkeys(reversed(layers), menu)
    assert identity(decoder, plan) == identity(decoder, explicit)
    assert identity(decoder, {_TARGET: menu}) != identity(decoder, explicit)
    assert identity(decoder, {_TARGET: menu}) != identity(
        decoder, {_TARGET: {"other": None, "small": menu["small"]}}
    )
