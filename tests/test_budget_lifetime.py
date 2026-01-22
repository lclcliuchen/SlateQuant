"""Check when the planner drops models as it evaluates competing assignments."""

import gc
from weakref import ref

import pytest
import torch
from torch import nn

from slatequant import LayerCalibrationOptions, checkpoint, plan_precision_budget


@pytest.mark.parametrize("metric", ["mse", "logit_kl"])
def test_discard_trial_module_before_binding_the_final_checkpoint(monkeypatch, metric):
    size = checkpoint._model_checkpoint_bytes
    measured = []

    def observe(model):
        gc.collect()
        # The selected allocation needs only its price and statistics.
        # No earlier bound trial may keep its parameters alive here.
        assert all(previous() is None for previous in measured)
        measured.append(ref(model))
        return size(model)

    monkeypatch.setattr(checkpoint, "_model_checkpoint_bytes", observe)
    model = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 7))
    options = {
        "four": LayerCalibrationOptions(group_size=4),
        "eight": LayerCalibrationOptions(group_size=4, bits=8),
    }
    result = plan_precision_budget(
        model,
        {"0": options},
        [torch.arange(40.0).reshape(-1, 8)],
        [torch.arange(32.0).reshape(-1, 8) - 4],
        max_model_bytes=1000,
        workload="checkpoint lifetimes",
        search="joint",
        ranking_metric=metric,
        require_checkpoint=True,
    )
    assert len(measured) == len(result.trials) + 1 == 3
    assert measured[-1]() is result.model
