"""Compare local precision changes on the same decoder inputs."""

from ._distribution import _decoder_states, _DistributionScorer
from .causal import _CausalComparison
from .model_calibration import _positive_integer
from .stock_blocks import StockBlockPlan


def _trial_options(group_by, layers, max_trials):
    if group_by not in ("layer", "block", "joint"):
        raise ValueError("Group restorations by layer, block or joint selection")
    if layers is not None:
        if (
            not isinstance(layers, tuple)
            or not layers
            or any(not isinstance(name, str) or not name.strip() for name in layers)
        ):
            raise ValueError("Select a nonempty tuple of packed layer names")
        if len(set(layers)) != len(layers):
            raise ValueError("Select distinct packed layer names")
    return _positive_integer(max_trials, "Restoration trial limit")


def _trial_layers(config, packed_names, *, group_by, layers, max_trials):
    """A trial uses the selected intersection with a block, never its other layers."""
    limit = _trial_options(group_by, layers, max_trials)
    available = set(packed_names)
    selected = available if layers is None else set(layers)
    if not selected or selected - available:
        raise ValueError(
            f"Expected packed layers, unexpected names {sorted(selected - available)!r}"
        )
    if group_by == "joint":
        groups = [tuple(sorted(selected))]
    elif group_by == "layer":
        groups = [(name,) for name in sorted(selected)]
    else:
        groups = []
        uncovered = selected.copy()
        for block in StockBlockPlan().groups(config):
            paths = tuple(name for name in block if name in selected)
            if paths:
                groups.append(paths)
                uncovered.difference_update(paths)
        if uncovered:
            raise ValueError(f"No decoder block for {sorted(uncovered)!r}")
    if len(groups) > limit:
        raise ValueError(
            f"Requested {len(groups)} restoration trials, above the limit of {limit}"
        )
    return tuple(groups)


class _Trial:
    def __init__(self, names, max_logit_bytes):
        self.names = names
        self.probabilities = _DistributionScorer(max_logit_bytes)
        self.metrics = _CausalComparison(paired=True)

    def report(self):
        summary = self.probabilities.summary.report()
        scores = self.metrics.report(summary["scored_tokens"])
        return {
            "layers": list(self.names),
            "distribution": summary,
            "logit_blocks": self.probabilities.heads.report(),
            "restored": scores["packed"],
            "comparison": scores["comparison"],
        }


class _SensitivityScorer:
    """Score all variants before advancing the document stream."""

    def __init__(self, plan, groups, max_logit_bytes):
        self.plan = plan
        self.baseline = _DistributionScorer(max_logit_bytes)
        self.trials = [_Trial(group, max_logit_bytes) for group in groups]

    def __call__(self, dense, packed, window, positions, labels, index, document):
        source = _decoder_states(dense, window, "Dense", index)

        def score(scorer, name):
            return scorer.compare(
                source,
                _decoder_states(packed, window, name, index),
                positions,
                labels,
                document=document,
                start=window.start,
            )

        baseline = score(self.baseline, "Packed")
        for number, trial in enumerate(self.trials, 1):
            with self.plan.restore(trial.names):
                result = score(trial.probabilities, f"Restoration trial {number}")
            trial.metrics.update(*result, labels)
        return baseline

    def reports(self):
        return [
            {**trial.report(), "storage": self.plan.price(trial.names)}
            for trial in self.trials
        ]


def _changes(baseline, trial):
    """Report restored minus deployed. Preserve penalties as well as improvements."""
    before = baseline["packed"]
    after = trial["restored"]
    deltas = {
        metric: after[metric] - before[metric]
        for metric in ("mean_negative_log_likelihood", "top1_correct")
    }
    deltas["top1_agreement_count"] = (
        trial["comparison"]["top1_agreement_count"]
        - baseline["comparison"]["top1_agreement_count"]
    )
    deltas["distribution"] = {
        name: {
            field: metric[field] - baseline["distribution"][name][field]
            for field in ("mean", "maximum")
        }
        for name, metric in trial["distribution"].items()
        if name != "scored_tokens"
    }
    return deltas


def _sensitivity_report(result, scorer):
    """Use one paired baseline for every trial, including joint restorations."""
    baseline = {
        **result,
        "logit_blocks": scorer.baseline.heads.report(),
        "distribution": scorer.baseline.summary.report(),
    }
    deployed_bytes = baseline["storage"]["packed_model"]["logical_tensor_bytes"]
    original_price = scorer.plan.checkpoint_price(())
    if original_price["tensor_bytes"] != deployed_bytes:
        raise ValueError("Baseline price differs from registered storage")
    trials = scorer.reports()
    for trial in trials:
        if trial["distribution"]["scored_tokens"] != baseline["scored_tokens"]:
            raise ValueError("Restoration trial coverage differs from the baseline")
        storage = trial["storage"]
        storage["logical_tensor_bytes"] = deployed_bytes + storage["tensor_byte_delta"]
        price = scorer.plan.checkpoint_price(trial["layers"])
        if price["tensor_bytes"] != storage["logical_tensor_bytes"]:
            raise ValueError("Restoration price differs from registered storage")
        trial["checkpoint"] = price
        trial["change_from_packed"] = _changes(baseline, trial)
    return {
        "baseline": baseline,
        "baseline_checkpoint": original_price,
        "trials": trials,
        "decoder_passes": {
            "dense": baseline["scored_windows"],
            "packed": baseline["scored_windows"],
            "restored": baseline["scored_windows"] * len(trials),
        },
    }
