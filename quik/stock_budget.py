"""Price mixed-precision choices across the backbone of a local decoder."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .budget import _option_mapping, estimate_precision_budget
from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .model_calibration import LayerCalibrationOptions
from .stock_blocks import StockBlockPlan
from .stock_import import load_stock_model
from .transformers_cli import _TEMPLATE_LIMIT


@dataclass(frozen=True)
class StockPrecisionPlan:
    """Apply a shared menu of named precisions to selected decoder blocks.

    The allocator can choose independently for each projection. Use None as
    the value of a dense option. Leave blocks unset to cover all blocks.
    """

    choices: Mapping[str, LayerCalibrationOptions | None]
    blocks: tuple[int, ...] | None = None

    def __post_init__(self):
        StockBlockPlan(blocks=self.blocks)
        choices = _option_mapping({"backbone": self.choices})["backbone"]
        if any(
            option is not None and not isinstance(option, LayerCalibrationOptions)
            for option in choices.values()
        ):
            raise TypeError("Stock choices must be LayerCalibrationOptions or None")
        object.__setattr__(self, "choices", MappingProxyType(choices))

    def expand(self, config):
        """Return a separate named choice mapping for each backbone projection."""
        groups = StockBlockPlan(blocks=self.blocks).groups(config)
        return {name: dict(self.choices) for group in groups for name in group}


def _backbone_choices(model, layers):
    if isinstance(layers, StockPrecisionPlan):
        return layers.expand(model.config)
    groups = _option_mapping(layers)
    prefix = model.base_model_prefix + "."
    if any(not name.startswith(prefix) for name in groups):
        raise ValueError(
            f"Precision selection requires backbone layers under {prefix!r}"
        )
    return groups


def estimate_stock_budget(
    source,
    *,
    layers,
    max_rows=128,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
):
    """Inspect a local stock model and price each choice without calibration.

    Pass a StockPrecisionPlan or a mapping from layer paths to named choices.
    The loader validates the actual checkpoint, including sharded weights.
    No token documents are needed.
    """
    model = load_stock_model(
        source, max_template_bytes=max_template_bytes, max_tensor_bytes=max_tensor_bytes
    )
    return estimate_precision_budget(
        model, _backbone_choices(model, layers), max_rows=max_rows
    )
