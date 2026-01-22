"""Verify exact checkpoint pruning against exhaustive labeled competitors."""

from itertools import product

import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    plan_precision_budget,
    save_model_checkpoint,
)
from slatequant.budget import PrecisionCandidate, _joint_allocations
from slatequant.checkpoint_pricing import _CheckpointMenu, _Choice


def _candidates(menu):
    return [
        [
            PrecisionCandidate(
                label, (name,), cost.tensor_bytes, i / 4, 0.0 if cost.packed else None
            )
            for i, (label, cost) in enumerate(row.items())
        ]
        for name, row in menu.choices.items()
    ]


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("limit", [0, 6, 11, 16, 21])
def test_checkpoint_pruning_preserves_joint_order_for_every_wire_bound(fixed, limit):
    menu = _CheckpointMenu(
        2,
        75,
        fixed,
        {
            "q": {
                "dense": _Choice(False, 4, 21),
                "narrow": _Choice(True, 1, 25),
                "fast": _Choice(True, 3, 12),
            },
            "k": {
                "dense": _Choice(False, 3, 11),
                "fast": _Choice(True, 2, 12),
                "second": _Choice(True, 2, 12),
            },
            "v": {"dense": _Choice(False, 5, 12), "alt": _Choice(True, 1, 30)},
        },
    )
    groups = _candidates(menu)
    prices = {
        picks: menu.measure(dict(zip(menu.choices, picks, strict=True)))
        for picks in product(*menu.choices.values())
    }
    caps = {0, None}
    for price in prices.values():
        if price["packed_projections"]:
            size = price["checkpoint_bytes"]
            caps.update((size - 1, size))
    raw = list(_joint_allocations(groups, 2, limit, 64, require_packed=True))
    for cap in caps:
        expected = [
            state.picks
            for state in raw
            if cap is None or prices[state.picks]["checkpoint_bytes"] <= cap
        ]
        states = list(
            _joint_allocations(
                groups, 2, limit, 64, checkpoint_menu=menu, max_checkpoint_bytes=cap
            )
        )
        assert [state.picks for state in states] == expected
        for state in states:
            assert state.bytes == prices[state.picks]["tensor_bytes"]
            assert (
                state.entry_bytes - int(state.registered) - 1
                == prices[state.picks]["manifest_bytes"]
            )


def test_prune_large_headers_before_the_queue_can_fill():
    # Every tensor price is identical. Exactly one prefix can fit the file.
    row = {"a": _Choice(True, 1, 30), "b": _Choice(True, 1, 5)}
    menu = _CheckpointMenu(0, 77, False, {str(i): row for i in range(70)})
    groups = _candidates(menu)
    cap = 77 + 70 * 6 - 1 + 48
    viable = list(
        _joint_allocations(
            groups, 0, 70, 1, checkpoint_menu=menu, max_checkpoint_bytes=cap
        )
    )
    assert len(viable) == 1
    assert viable[0].picks == ("b",) * 70
    assert not list(
        _joint_allocations(
            groups, 0, 70, 1, checkpoint_menu=menu, max_checkpoint_bytes=cap - 1
        )
    )
    with pytest.raises(ValueError, match="requires a checkpoint menu"):
        next(_joint_allocations(groups, 0, 70, 1, max_checkpoint_bytes=cap))


def _precision_run(search, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(504)
        model = nn.Sequential(nn.Linear(16, 16)).eval()
        choices = {
            "large": LayerCalibrationOptions(group_size=16, bits=8, activation_bits=8),
            "small": LayerCalibrationOptions(group_size=16, bits=4, activation_bits=8),
            "dense": None,
        }
        return plan_precision_budget(
            model,
            {"0": choices},
            [torch.randn(21, 16)],
            [torch.randn(23, 16)],
            held_out_batches=[torch.randn(9, 16)],
            max_model_bytes=1500,
            workload="size-constrained projection",
            search=search,
            **kwargs,
        )


@pytest.mark.parametrize("ranking_metric", ["mse", "logit_kl"])
def test_only_exportable_assignments_consume_a_checkpoint_trial(
    ranking_metric, tmp_path
):
    full = _precision_run(
        "joint", require_checkpoint=True, ranking_metric=ranking_metric
    )
    assert [t.allocation["0"] for t in full.trials] == ["large", "small"]
    small = full.trials[-1]
    assert small.checkpoint_bytes < full.trials[0].checkpoint_bytes
    kwargs = dict(
        max_checkpoint_bytes=small.checkpoint_bytes, ranking_metric=ranking_metric
    )
    assert _precision_run("joint", max_trials=1, **kwargs).status == "search_exhausted"
    chosen = _precision_run("checkpoint", max_trials=1, **kwargs)
    assert chosen.feasible and chosen.search_complete
    assert chosen.trials == (small,)
    assert chosen.allocations_considered == 1
    assert chosen.held_out_report == _precision_run("joint", **kwargs).held_out_report
    save_model_checkpoint(tmp_path / "selected", chosen.model)
    assert (tmp_path / "selected").stat().st_size == small.checkpoint_bytes
    rejected = _precision_run(
        "checkpoint", max_checkpoint_bytes=small.checkpoint_bytes - 1
    )
    assert rejected.status == "checkpoint_infeasible"
    assert rejected.search_complete and rejected.allocations_considered == 0
    assert rejected.model is rejected.held_out_report is None


def test_checkpoint_search_excludes_dense_without_a_cap():
    chosen = _precision_run("checkpoint", max_trials=1)
    assert chosen.require_checkpoint and chosen.measured_checkpoint_bytes > 0
    assert not chosen.search_complete
    assert chosen.allocation == {"0": "large"}


def test_abort_if_measured_checkpoint_size_diverges(monkeypatch):
    from slatequant import checkpoint

    original = checkpoint._model_checkpoint_bytes
    monkeypatch.setattr(
        checkpoint, "_model_checkpoint_bytes", lambda model: original(model) + 1
    )
    with pytest.raises(RuntimeError, match="planned checkpoint price"):
        _precision_run("checkpoint")


@pytest.mark.parametrize(
    ("dense_only", "model_limit", "status"),
    [
        (False, 1, "infeasible"),
        (False, 1024, "checkpoint_infeasible"),
        (True, 1024, "checkpoint_infeasible"),
    ],
)
def test_reject_impossible_export_before_touching_batches(
    dense_only, model_limit, status
):
    def unread():
        raise AssertionError("invalid budget must skip input streams")
        yield

    option = None if dense_only else LayerCalibrationOptions(group_size=8)
    result = plan_precision_budget(
        nn.Sequential(nn.Linear(8, 4)),
        {"0": {"choice": option}},
        unread(),
        unread(),
        held_out_batches=unread(),
        workload="checkpoint preflight",
        max_model_bytes=model_limit,
        max_checkpoint_bytes=None if dense_only else 48,
        search="checkpoint",
    )
    assert result.status == status and result.search_complete
    assert not result.candidates and not result.trials
    assert result.search == "checkpoint" and result.require_checkpoint
