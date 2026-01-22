"""One-pass decoder restoration compared with independent full passes."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from slatequant import PackedProjection, plan_projection_bindings
from slatequant._distribution import _DistributionScorer
from slatequant._restoration import _RestorationPlan
from slatequant._sensitivity import _SensitivityScorer
from slatequant.causal import CausalDocument, _evaluate_windows


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(17, 8)
        self.layers = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8))
        self.calls = 0

    def forward(self, input_ids, **options):
        self.calls += 1
        value = self.layers(self.embedding(input_ids))
        return SimpleNamespace(last_hidden_state=value)


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = _Backbone()
        self.head = nn.Linear(8, 17)

    def get_output_embeddings(self):
        return self.head


_NAMES = ("base_model.layers.0", "base_model.layers.2")


def _pair():
    torch.manual_seed(41)
    dense = _Decoder().eval()
    packed = deepcopy(dense)
    plan_projection_bindings(
        packed,
        {
            name: PackedProjection.from_linear(
                dense.get_submodule(name), bits=4, group_size=4
            )
            for name in _NAMES
        },
    ).apply()
    return dense, packed


def _evaluate(dense, packed, scorer):
    documents = [
        CausalDocument(
            [1, 5, 6, 7, 3, 14, 4], [True, False, True, True, False, False, True]
        ),
        CausalDocument([8, 1, 2]),
    ]
    return _evaluate_windows(
        dense,
        None,
        iter(documents),
        workload="test",
        context_size=4,
        stride=2,
        max_windows=None,
        score_window=None,
        packed_model=packed,
        score_pair=scorer,
    )


@pytest.mark.parametrize("limit", [72, 4096])
def test_streamed_restorations_match_isolated_two_model_runs(limit):
    dense, packed = _pair()
    plan = _RestorationPlan(dense, packed)
    groups = [(_NAMES[0],), (_NAMES[1],), _NAMES]
    scorer = _SensitivityScorer(plan, groups, limit)
    baseline = _evaluate(dense, packed, scorer)
    reports = scorer.reports()
    assert baseline["scored_tokens"] == 5 and baseline["scored_windows"] == 3
    assert dense.base_model.calls == 3
    assert packed.base_model.calls == 12
    assert baseline == _evaluate(dense, packed, _DistributionScorer(limit))
    assert reports[-1]["distribution"]["total_variation"]["maximum"] == 0
    for names, entry in zip(groups, reports, strict=True):
        candidate = deepcopy(packed)
        for name in names:
            path, _, key = name.rpartition(".")
            setattr(
                candidate.get_submodule(path), key, deepcopy(dense.get_submodule(name))
            )
        independent = _DistributionScorer(limit)
        direct = _evaluate(dense, candidate, independent)
        assert entry["restored"] == direct["packed"]
        assert entry["comparison"] == direct["comparison"]
        assert entry["distribution"] == independent.summary.report()
        assert entry["layers"] == list(names)
        assert entry["logit_blocks"] == independent.heads.report()
        assert entry["storage"] == plan.price(names)
        assert all(
            isinstance(packed.get_submodule(name), PackedProjection) for name in names
        )


def test_trial_backbone_failure_rolls_back_before_caller_catches_it(monkeypatch):
    dense, packed = _pair()
    plan = _RestorationPlan(dense, packed)
    scorer = _SensitivityScorer(plan, [(_NAMES[0],), (_NAMES[1],)], 512)
    snapshots = [
        [(child, child.training) for child in model.modules()]
        for model in (dense, packed)
    ]
    forward = packed.base_model.forward

    def fail_on_second_trial(*args, **kwargs):
        if packed.base_model.layers[2] is dense.base_model.layers[2]:
            raise ArithmeticError("non-finite restoration")
        return forward(*args, **kwargs)

    with monkeypatch.context() as hooks:
        hooks.setattr(packed.base_model, "forward", fail_on_second_trial)
        with pytest.raises(
            RuntimeError,
            match="Restoration trial 2 decoder backbone forward failed at batch 1",
        ) as error:
            _evaluate(dense, packed, scorer)
        assert isinstance(error.value.__cause__, ArithmeticError)
        for model, snapshot in zip((dense, packed), snapshots):
            assert [(child, child.training) for child in model.modules()] == snapshot
    assert _evaluate(dense, packed, _DistributionScorer(512)) == _evaluate(
        *_pair(), _DistributionScorer(512)
    )


def test_changes_use_packed_baseline_and_keep_unfavorable_signs():
    from slatequant._sensitivity import _sensitivity_report

    dense, packed = _pair()
    plan = _RestorationPlan(dense, packed)
    scorer = _SensitivityScorer(plan, [(_NAMES[0],), (_NAMES[1],), _NAMES], 384)
    initial = _evaluate(dense, packed, scorer)
    summary = _sensitivity_report(initial, scorer)
    baseline = summary["baseline"]
    assert summary["decoder_passes"] == {"dense": 3, "packed": 3, "restored": 9}
    assert "distribution" not in initial and "logit_blocks" not in initial
    assert summary == _sensitivity_report(initial, scorer)
    for trial in summary["trials"]:
        delta = trial["change_from_packed"]
        for name in ("top1_correct", "mean_negative_log_likelihood"):
            assert delta[name] + baseline["packed"][name] == pytest.approx(
                trial["restored"][name]
            )
        for name, metric in delta["distribution"].items():
            for field, value in metric.items():
                assert value + baseline["distribution"][name][field] == pytest.approx(
                    trial["distribution"][name][field]
                )
    final = summary["trials"][-1]
    assert (
        final["storage"]["logical_tensor_bytes"]
        == baseline["storage"]["dense_model"]["logical_tensor_bytes"]
    )
    assert final["change_from_packed"]["distribution"]["total_variation"]["mean"] < 0
    assert (
        final["change_from_packed"]["top1_agreement_count"]
        == 5 - baseline["comparison"]["top1_agreement_count"]
    )
    with pytest.raises(ValueError, match="trial coverage"):
        _sensitivity_report({**initial, "scored_tokens": 4}, scorer)
