"""Inspect decoder input sharing and fold calibration scales into dense weights."""

import json
from dataclasses import asdict
from pathlib import Path

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .stock_smoothing import inspect_stock_smoothing
from .transformers_cli import _TEMPLATE_LIMIT


def _limits(args):
    return {
        "blocks": args.block,
        "max_template_bytes": args.max_template_bytes,
        "max_tensor_bytes": args.max_tensor_bytes,
    }


def _inspect(args):
    plan = inspect_stock_smoothing(args.source, **_limits(args))
    print(
        json.dumps({**asdict(plan), "layers": plan.layers}, indent=2, allow_nan=False)
    )


def _model_options(parser):
    parser.add_argument("source", type=Path, help="Local dense Safetensors decoder.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--block", action="append", type=int, help="Repeat for each zero-based block."
    )
    selection.add_argument(
        "--all-blocks", action="store_true", help="Select every block."
    )
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)


def add_smoothing_commands(commands):
    inspect = commands.add_parser(
        "inspect-smoothing",
        help="Check decoder normalization consumers and price their profiles.",
    )
    _model_options(inspect)
    inspect.set_defaults(handler=_inspect)
