"""Bind full-stream profile statistics to calibration and precision menus."""

from collections.abc import Mapping
from dataclasses import replace

import torch

from .model import _resolve_targets
from .model_calibration import (
    LayerCalibrationOptions,
    _evaluation_mode,
    _packing_options,
)
from .profiles import _PROFILE_METRICS, _profile_order, _profile_set
from .stock_import import _check_model_pin


def _profile_source(profiles, expected):
    """Snapshot a single profile scope before checking its decoder source."""
    _check_model_pin(expected)
    checked = _profile_set(profiles, float("inf"))
    origin = next(iter(checked.values())).origin
    stored = origin.model_sha256 if origin else None
    if stored is not None and expected is not None and stored != expected:
        raise ValueError("Input profile and requested model digests differ")
    return checked, stored or expected


def _profile_pin(summary, expected):
    """Preserve a stored partition identity when reusing input statistics."""
    digest = summary.get("token_split_sha256") if summary else None
    if digest is not None and expected is not None and digest != expected:
        raise ValueError("Input profile and requested token split digests differ")
    return digest or expected


def _profile_metric(metric):
    if metric is None:
        return "weighted-peak"
    if metric not in _PROFILE_METRICS:
        raise ValueError("Expected peak, rms, weighted-peak or weighted-rms")
    return metric


def _profile_requirements(targets, groups, checked):
    """Identify layers and labels that need automatic residual selection."""
    needed = []
    for binding, layer in targets:
        name = binding.name
        widths = {}
        for label, setting in groups[name].items():
            if setting is None:
                continue
            keep, _ = _packing_options(binding, setting)
            if not keep or setting.residual_columns:
                continue
            if setting.residual_selection != "weighted-peak":
                raise ValueError(f"Choose one residual selection method for {name!r}")
            widths[label] = keep
        if not widths:
            continue
        if name not in checked:
            raise ValueError(f"Missing input profile for {name!r}")
        item = checked[name]
        if item.binding != binding:
            raise ValueError(f"Input profile does not match projection {name!r}")
        needed.append((binding, layer, item, widths))
    if not needed:
        raise ValueError(
            "Input profiles require at least one automatically selected residual column"
        )
    return needed


def _profile_report(profiles, names, metric):
    """Share the exact projection scope between estimation and fitting."""
    layers = {}
    for name in names:
        item = profiles[name]
        layers[name] = {
            "calls": item.calls,
            "rows": item.rows,
            "parameter_sha256": item.parameter_sha256,
        }
    origin = next(iter(profiles.values())).origin
    report = {"metric": _profile_metric(metric), "layers": layers}
    if origin is not None:
        report.update(origin.as_dict())
    return report


@torch.no_grad()
def _profile_choices(model, groups, profiles, metric):
    if profiles is None:
        if metric is not None:
            raise ValueError("A profile metric requires input profiles")
        return groups, None
    metric = _profile_metric(metric)
    checked = _profile_set(profiles, float("inf"))
    updated = {name: dict(row) for name, row in groups.items()}
    names = []
    with _evaluation_mode(model):
        _, targets = _resolve_targets(model, groups)
        for binding, layer, item, widths in _profile_requirements(
            targets, groups, checked
        ):
            name = binding.name
            order = _profile_order(binding, layer, item, metric)
            names.append(name)
            for label, keep in widths.items():
                updated[name][label] = replace(
                    groups[name][label],
                    keep=0,
                    keep_fraction=0.0,
                    residual_columns=order[:keep].tolist(),
                )
    return updated, _profile_report(checked, names, metric)


def _profile_layers(model, layers, profiles, metric):
    if profiles is None and metric is None:
        return layers, None
    if not isinstance(layers, Mapping) or not layers:
        raise ValueError("Select at least one layer for profile binding")
    if any(
        not isinstance(option, LayerCalibrationOptions) for option in layers.values()
    ):
        raise TypeError("Expected LayerCalibrationOptions for profile binding")
    groups = {name: {"pack": option} for name, option in layers.items()}
    updated, report = _profile_choices(model, groups, profiles, metric)
    return {name: row["pack"] for name, row in updated.items()}, report


def bind_input_profiles(model, layers, profiles, *, metric="weighted-peak"):
    """Resolve automatic keep counts to fixed columns without running a forward.

    The original options and profiles are left intact. A single archive may
    cover more layers than needed. Only layers with a positive automatic
    residual width need a matching profile. Existing fixed selections and
    zero-width layers remain unchanged.
    """
    if profiles is None:
        raise ValueError("Expected input profiles to bind")
    return _profile_layers(model, layers, profiles, metric)[0]
