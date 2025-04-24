"""Command-line workflow for reusable local activation profiles."""

import json
from pathlib import Path

from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .profile_archive import save_input_profiles
from .profiles import _DEFAULT_PROFILE_BYTES
from .stock_evaluation import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .stock_profiles import profile_stock_inputs
from .transformers_cli import _TEMPLATE_LIMIT


def _check_destination(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Input profile destination already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError("Input profile destination needs an existing parent directory")


def _summary(profiles):
    layers = {}
    for name, item in sorted(profiles.items()):
        layers[name] = {
            "inputs": item.binding.inputs,
            "calls": item.calls,
            "rows": item.rows,
            "max_peak": item.peaks.max().item(),
            "max_rms": item.rms.max().item(),
            "parameter_sha256": item.parameter_sha256,
        }
    return {
        "layers": layers,
        "payload_bytes": sum(item.payload_bytes for item in profiles.values()),
    }


def _publish(args, profiles):
    report = json.dumps(_summary(profiles), indent=2, allow_nan=False)
    save_input_profiles(
        args.destination, profiles, max_profile_bytes=args.max_profile_bytes
    )
    print(report)


def _capture(args):
    _check_destination(args.destination)
    profiles = profile_stock_inputs(
        args.source,
        args.documents,
        context_size=args.context_size,
        layers=args.layer,
        blocks=args.block,
        max_windows=args.max_windows,
        max_profile_bytes=args.max_profile_bytes,
        max_template_bytes=args.max_template_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
        max_line_bytes=args.max_line_bytes,
        max_document_tokens=args.max_document_tokens,
    )
    _publish(args, profiles)


def add_profile_commands(commands):
    parser = commands.add_parser(
        "profile-stock",
        help="Record per-column peaks and square sums for a local decoder.",
    )
    parser.add_argument("source", type=Path, help="Local Safetensors model directory.")
    parser.add_argument("documents", type=Path, help="JSONL token documents.")
    parser.add_argument("destination", type=Path, help="New input profile file.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--layer", action="append", help="Repeat for each backbone projection."
    )
    selection.add_argument(
        "--block", type=int, action="append", help="Repeat for each zero-based block."
    )
    selection.add_argument(
        "--all-blocks", action="store_true", help="Observe all decoder blocks."
    )
    parser.add_argument("--context-size", type=int, required=True)
    parser.add_argument("--max-windows", type=int, default=32)
    parser.add_argument("--max-profile-bytes", type=int, default=_DEFAULT_PROFILE_BYTES)
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    parser.add_argument("--max-line-bytes", type=int, default=_DEFAULT_LINE_BYTES)
    parser.add_argument(
        "--max-document-tokens", type=int, default=_DEFAULT_DOCUMENT_TOKENS
    )
    parser.set_defaults(handler=_capture)
