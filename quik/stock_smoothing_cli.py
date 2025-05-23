"""Inspect decoder input sharing and fold calibration scales into dense weights."""

import json
from dataclasses import asdict
from pathlib import Path

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .profile_archive import load_input_profiles
from .profiles import _DEFAULT_PROFILE_BYTES
from .smoothing import _DEFAULT_FACTOR
from .stock_export import save_stock_model
from .stock_smoothing import inspect_stock_smoothing, smooth_stock_model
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


def _scale_summary(scale):
    return {
        **asdict(scale.group),
        "rows": scale.rows,
        "statistics_sha256": scale.statistics_sha256,
        "channels": len(scale.factors),
        "adjusted": sum(factor != 1.0 for factor in scale.factors),
        "minimum": min(scale.factors),
        "maximum": max(scale.factors),
    }


def _smooth(args):
    path = args.destination
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Stock export path already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError("Stock export requires an existing parent directory")
    profiles = load_input_profiles(
        args.profile, max_profile_bytes=args.max_profile_bytes
    )
    result = smooth_stock_model(
        args.source,
        profiles,
        alpha=args.alpha,
        max_factor=args.max_factor,
        scale_mode=args.scale_mode,
        **_limits(args),
    )
    report = {
        "alpha": result.alpha,
        "max_factor": result.max_factor,
        "scale_mode": result.scale_mode,
        "groups": [_scale_summary(scale) for scale in result.scales],
    }
    receipt = save_stock_model(
        path,
        result.model,
        max_tensor_bytes=args.max_tensor_bytes,
        max_shard_bytes=args.max_shard_bytes,
    )
    report["export"] = {**asdict(receipt), "file_bytes": receipt.file_bytes}
    print(json.dumps(report, indent=2, allow_nan=False))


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

    smooth = commands.add_parser(
        "smooth-stock",
        help="Fold shared input scales and export a new dense Safetensors decoder.",
    )
    _model_options(smooth)
    smooth.add_argument("profile", type=Path, help="Original decoder input profiles.")
    smooth.add_argument("destination", type=Path, help="New output directory.")
    smooth.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Activation exponent between zero and one.",
    )
    smooth.add_argument(
        "--max-factor",
        type=float,
        default=_DEFAULT_FACTOR,
        help="Cap the scale and its reciprocal from 1 to 256.",
    )
    smooth.add_argument(
        "--scale-mode", choices=("power-of-two", "continuous"), default="power-of-two"
    )
    smooth.add_argument("--max-profile-bytes", type=int, default=_DEFAULT_PROFILE_BYTES)
    smooth.add_argument(
        "--max-shard-bytes", type=int, help="Byte cap per output weight file."
    )
    smooth.set_defaults(handler=_smooth)
