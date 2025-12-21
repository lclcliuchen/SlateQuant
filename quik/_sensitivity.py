"""Compare local precision changes on the same decoder inputs."""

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
