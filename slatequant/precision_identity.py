"""Canonical identities for expanded decoder precision choices."""

import json
from dataclasses import asdict
from hashlib import sha256

from .model_calibration import _packing_spec


def _resolved(binding, options):
    if options is None:
        return None
    shape, width, fitting = _packing_spec(binding, options)
    return {
        "shape": asdict(shape),
        "residual_count": width,
        "residual_columns": list(options.residual_columns),
        "residual_selection": fitting["residual_selection"],
        "sparsity_selection": fitting["sparsity_selection"],
        "weight_method": fitting["weight_method"],
        "gptq_block_size": fitting["gptq_block_size"],
        "gptq_damping": fitting["gptq_damping"].hex(),
    }


def _menu_sha256(targets, choices):
    """Hash selected bindings and effective options in canonical name order.

    Automatic residual selection is recorded before binding profile columns.
    Model weights, profile values and the fit stream have independent identities.
    """
    digest = sha256(b"slatequant-precision-menu/1\n")
    ordered = sorted((binding for binding, _ in targets), key=lambda b: b.name)
    for binding in ordered:
        options = choices[binding.name]
        row = {
            "binding": asdict(binding),
            "options": {
                label: _resolved(binding, setting) for label, setting in options.items()
            },
        }
        digest.update(
            json.dumps(
                row,
                ensure_ascii=True,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        )
        digest.update(b"\n")
    return digest.hexdigest()
