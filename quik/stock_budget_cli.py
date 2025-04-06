"""CLI support for per-projection precision menus on local decoders."""

import json
from dataclasses import asdict
from pathlib import Path

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .model_calibration import LayerCalibrationOptions
from .stock_budget import StockPrecisionPlan, estimate_stock_budget
from .transformers_cli import _TEMPLATE_LIMIT, _json_file

_MENU_BYTES = 64 << 10


def _read_menu(path):
    if path is None:
        return {
            f"w{bits}a{bits}": LayerCalibrationOptions(bits=bits, activation_bits=bits)
            for bits in (4, 8)
        }
    data = _json_file(path, _MENU_BYTES, "precision menu")
    if not isinstance(data, dict) or not data:
        raise ValueError("A precision menu must be a nonempty JSON object")
    choices = {}
    for name, options in data.items():
        if not name.strip():
            raise ValueError("A precision option needs a nonempty label")
        if options is None:
            choices[name] = None
        elif isinstance(options, dict):
            try:
                choices[name] = LayerCalibrationOptions(**options)
            except TypeError as error:
                raise ValueError(
                    f"Invalid precision choice {name!r}: {error}"
                ) from error
        else:
            raise ValueError(f"Precision choice {name!r} must be an object or null")
    return choices


def _plan_args(args):
    choices = _read_menu(args.menu)
    if args.layer:
        if len(set(args.layer)) != len(args.layer):
            raise ValueError("Each --layer path must be distinct")
        layers = dict.fromkeys(args.layer, choices)
    else:
        layers = StockPrecisionPlan(
            choices, None if args.all_blocks else tuple(args.block)
        )
    return dict(
        layers=layers,
        max_rows=args.max_rows,
        max_template_bytes=args.max_template_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
    )


def _estimate(args):
    estimate = estimate_stock_budget(args.source, **_plan_args(args))
    report = asdict(estimate)
    report["sample_capacity_bytes"] = estimate.sample_capacity_bytes
    print(json.dumps(report, indent=2, allow_nan=False))


def _menu_arguments(parser):
    parser.add_argument("source", type=Path, help="Local Safetensors model directory.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--layer",
        action="append",
        help="Backbone projection path. Repeat for more layers.",
    )
    selection.add_argument(
        "--block",
        type=int,
        action="append",
        help="Decoder block index. Repeat for more blocks.",
    )
    selection.add_argument(
        "--all-blocks", action="store_true", help="Select every decoder block."
    )
    parser.add_argument(
        "--menu",
        type=Path,
        help="JSON object mapping labels to packing options or null for dense. Defaults to W4A4 and W8A8.",
    )
    parser.add_argument(
        "--max-rows", type=int, default=128, help="Activation reservoir rows per layer."
    )
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)


def add_stock_budget_commands(commands):
    estimate = commands.add_parser(
        "estimate-stock",
        help="Price a precision menu without reading calibration examples.",
    )
    _menu_arguments(estimate)
    estimate.set_defaults(handler=_estimate)
