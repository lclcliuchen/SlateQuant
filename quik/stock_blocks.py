"""Explicit projection layouts for the supported decoder families."""

from dataclasses import dataclass, replace

from .model_calibration import LayerCalibrationOptions, _positive_integer
from .projection import _integer

# Each layout ends at the feed-forward output. Embeddings, OPT's optional
# input/output adapters and the prediction head deliberately stay dense.
_GATED = (
    "model.layers",
    (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ),
)
_LAYOUTS = {
    "llama": _GATED,
    "mistral": _GATED,
    "gpt2": ("transformer.h", ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")),
    "opt": (
        "model.decoder.layers",
        (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "fc1",
            "fc2",
        ),
    ),
    "falcon": (
        "transformer.h",
        (
            "self_attention.query_key_value",
            "self_attention.dense",
            "mlp.dense_h_to_4h",
            "mlp.dense_4h_to_h",
        ),
    ),
}


@dataclass(frozen=True)
class StockBlockPlan:
    """Select complete decoder blocks and optionally keep their MLP outputs at W8A8.

    Block indices are zero-based and visited in model order. Omit `blocks` to
    pack every block. All projection names are checked against the loaded model
    before the calibration input is read.
    """

    options: LayerCalibrationOptions = LayerCalibrationOptions()
    blocks: tuple[int, ...] | None = None
    int8_down: bool = False

    def __post_init__(self):
        if not isinstance(self.options, LayerCalibrationOptions):
            raise TypeError("Expected LayerCalibrationOptions for decoder blocks")
        if not isinstance(self.int8_down, bool):
            raise TypeError("int8_down must be a boolean")
        if self.blocks is not None:
            if not isinstance(self.blocks, tuple) or not self.blocks:
                raise ValueError("Select a nonempty tuple of decoder blocks")
            for index in self.blocks:
                if _integer(index, "Decoder block") < 0:
                    raise ValueError("Decoder block indices must be nonnegative")
            if len(set(self.blocks)) != len(self.blocks):
                raise ValueError("Decoder block indices must be distinct")

    def indices(self, config):
        """Validate a block selection and return immutable indices in execution order."""
        family = getattr(config, "model_type", None)
        if family not in _LAYOUTS:
            raise ValueError(f"Unsupported decoder architecture {family!r}")
        count = _positive_integer(config.num_hidden_layers, "Model layer count")
        selected = range(count) if self.blocks is None else sorted(self.blocks)
        if selected[-1] >= count:
            raise ValueError(
                f"Decoder block {selected[-1]} exceeds the last index {count - 1}"
            )
        return tuple(selected)

    def groups(self, config):
        """Return one name-to-options mapping per selected block."""
        selected = self.indices(config)
        prefix, paths = _LAYOUTS[config.model_type]
        output = (
            replace(self.options, bits=8, activation_bits=8)
            if self.int8_down
            else self.options
        )
        return tuple(
            {
                f"{prefix}.{index}.{suffix}": output
                if suffix == paths[-1]
                else self.options
                for suffix in paths
            }
            for index in selected
        )
