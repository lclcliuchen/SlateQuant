"""Choose a deployable precision change among measured alternatives."""

from dataclasses import dataclass
from math import isfinite

from .model_calibration import _positive_integer

_OBJECTIVES = ("mean_kl", "peak_kl", "mean_tv", "mean_nll")


def _score(report, metric, model):
    if metric == "mean_nll":
        value = report[model]["mean_negative_log_likelihood"]
    elif metric == "mean_tv":
        value = report["distribution"]["total_variation"]["mean"]
    else:
        field = "mean" if metric == "mean_kl" else "maximum"
        value = report["distribution"]["dense_to_packed_kl"][field]
    if not isfinite(value):
        raise ValueError("Restoration scores must be finite")
    return value


@dataclass(frozen=True)
class _Selection:
    metric: str
    max_model_bytes: int | None
    max_checkpoint_bytes: int | None

    def __post_init__(self):
        if self.metric not in _OBJECTIVES:
            raise ValueError(f"Unknown restoration objective {self.metric!r}")
        for name in ("max_model_bytes", "max_checkpoint_bytes"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _positive_integer(value, name))

    def _exclusion(self, price):
        if price["packed_projections"] == 0:
            return "fully_dense"
        if not price["manifest_within_limit"]:
            return "manifest_limit"
        if (
            self.max_model_bytes is not None
            and price["tensor_bytes"] > self.max_model_bytes
        ):
            return "model_limit"
        if (
            self.max_checkpoint_bytes is not None
            and price["checkpoint_bytes"] > self.max_checkpoint_bytes
        ):
            return "checkpoint_limit"
        return None

    def choose(self, result):
        """Trial zero means keep the packed baseline. The rest are one-based."""
        rows = [(result["baseline"], result["baseline_checkpoint"], "packed")]
        rows.extend(
            (trial, trial["checkpoint"], "restored") for trial in result["trials"]
        )
        choices = []
        excluded = []
        for index, (row, price, model) in enumerate(rows):
            reason = self._exclusion(price)
            if reason:
                excluded.append({"trial": index, "reason": reason})
                continue
            names = tuple(row["layers"]) if index else ()
            choices.append(
                (
                    _score(row, self.metric, model),
                    price["tensor_bytes"],
                    price["checkpoint_bytes"],
                    names,
                    index,
                )
            )
        winner = None
        if choices:
            score, size, length, names, number = min(choices)
            winner = {
                "trial": number,
                "layers": list(names),
                "score": score,
                "tensor_bytes": size,
                "checkpoint_bytes": length,
            }
        return {
            "objective": self.metric,
            "max_model_bytes": self.max_model_bytes,
            "max_checkpoint_bytes": self.max_checkpoint_bytes,
            "eligible": len(choices),
            "excluded": excluded,
            "winner": winner,
        }
