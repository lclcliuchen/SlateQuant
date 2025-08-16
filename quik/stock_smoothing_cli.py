"""Inspect decoder input sharing and fold calibration scales into dense weights."""

import json
from dataclasses import asdict
from pathlib import Path

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .profile_archive import load_input_profiles
from .profiles import _DEFAULT_PROFILE_BYTES
from .smoothing import _DEFAULT_FACTOR
from .stock_export import save_stock_model
from .stock_smoothing import (
    SmoothingValidationError,
    inspect_stock_smoothing,
    smooth_stock_model,
)
from .stock_validation import StockLogitCheck
from .text_cli import _split_arguments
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


def _validation(args):
    options = {
        name: getattr(args, name)
        for name in (
            "context_size",
            "stride",
            "max_windows",
            "max_reference_bytes",
            "max_line_bytes",
            "max_document_tokens",
            "atol",
            "rtol",
            "require_top1",
        )
        if getattr(args, name) is not None
    }
    if args.token_split is None:
        if args.expect_split_sha256 is not None or args.max_split_bytes is not None:
            raise ValueError("Split verification options require --token-split")
    elif args.validate is not None:
        raise ValueError("Choose either --token-split or --validate")
    if args.validate is None and args.token_split is None:
        if options:
            raise ValueError("Logit check options require --validate or --token-split")
        return None
    if "context_size" not in options:
        raise ValueError("Supply --context-size with --validate or --token-split")
    if args.token_split is not None:
        if args.max_split_bytes is not None:
            options["max_split_bytes"] = args.max_split_bytes
        return StockLogitCheck.from_split(
            args.token_split, expected_split_sha256=args.expect_split_sha256, **options
        )
    return StockLogitCheck(args.validate, **options)


def _validation_report(result):
    report = asdict(result)
    if result.token_split_sha256 is None:
        del report["token_split_sha256"]
    else:
        report["token_split_role"] = "held_out"
    return report


def _smooth(args):
    path = args.destination
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Stock export path already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError("Stock export requires an existing parent directory")
    check = _validation(args)
    profiles = load_input_profiles(
        args.profile, max_profile_bytes=args.max_profile_bytes
    )
    try:
        result = smooth_stock_model(
            args.source,
            profiles,
            alpha=args.alpha,
            max_factor=args.max_factor,
            scale_mode=args.scale_mode,
            validation=check,
            **_limits(args),
        )
    except SmoothingValidationError as error:
        report = {
            "status": "validation_failed",
            "validation": _validation_report(error.report),
        }
        print(json.dumps(report, indent=2, allow_nan=False))
        return 1
    report = {
        "status": "exported",
        "alpha": result.alpha,
        "max_factor": result.max_factor,
        "scale_mode": result.scale_mode,
        "groups": [_scale_summary(scale) for scale in result.scales],
    }
    if result.validation is not None:
        report["validation"] = _validation_report(result.validation)
    if result.profile_origin is not None:
        report["profile_origin"] = result.profile_origin.as_dict()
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
    _split_arguments(
        smooth,
        "Validate held-out logits from a verified token split before export.",
        max_bytes=None,
    )
    checks = smooth.add_argument_group("held-out next-token checks")
    checks.add_argument(
        "--validate", type=Path, help="JSONL tokens to check before export."
    )
    checks.add_argument(
        "--context-size", type=int, help="Tokens per validation window."
    )
    checks.add_argument("--stride", type=int, help="New tokens per following window.")
    checks.add_argument(
        "--max-windows", type=int, help="Check up to this many windows (default 32)."
    )
    checks.add_argument(
        "--max-reference-bytes",
        type=int,
        help="Cap retained tensors and each logits matrix (default 64 MiB).",
    )
    checks.add_argument("--max-line-bytes", type=int)
    checks.add_argument("--max-document-tokens", type=int)
    checks.add_argument(
        "--atol", type=float, help="Absolute tolerance per logit (default 0)."
    )
    checks.add_argument(
        "--rtol", type=float, help="Relative tolerance per logit (default 0)."
    )
    checks.add_argument(
        "--allow-top1-change",
        dest="require_top1",
        action="store_false",
        default=None,
        help="Report changed first choices without requiring agreement.",
    )
    smooth.set_defaults(handler=_smooth)
