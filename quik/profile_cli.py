"""Command-line workflow for reusable local activation profiles."""

import json
from pathlib import Path

from ._token_records import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .checkpoint import _DEFAULT_TENSOR_LIMIT
from .profile_archive import load_input_profiles, save_input_profiles
from .profiles import _DEFAULT_PROFILE_BYTES, _PROFILE_METRICS, merge_input_profiles
from .stock_profiles import profile_stock_inputs
from .text_cli import _split_arguments
from .transformers_cli import _TEMPLATE_LIMIT


def add_profile_selection(parser):
    parser.add_argument(
        "--input-profile",
        type=Path,
        help="Fix floating columns from a saved dense input profile before calibration.",
    )
    parser.add_argument(
        "--profile-metric",
        choices=_PROFILE_METRICS,
        help="Rank profiled columns by this statistic (default: weighted-peak).",
    )
    parser.add_argument(
        "--max-profile-bytes",
        type=int,
        help="Limit the input profile vector bytes (default: 64 MiB).",
    )


def profile_arguments(args):
    if args.input_profile is None:
        if args.profile_metric is not None or args.max_profile_bytes is not None:
            raise ValueError(
                "--profile-metric and --max-profile-bytes require --input-profile"
            )
        return {}
    limit = (
        _DEFAULT_PROFILE_BYTES
        if args.max_profile_bytes is None
        else args.max_profile_bytes
    )
    return {
        "input_profiles": load_input_profiles(
            args.input_profile, max_profile_bytes=limit
        ),
        "profile_metric": args.profile_metric,
    }


def _check_destination(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Input profile destination already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError("Input profile destination needs an existing parent directory")


def _top_features(values, count):
    return [
        {"column": i, "value": values[i].item()}
        for i in values.argsort(descending=True, stable=True)[:count].tolist()
    ]


def _summary(profiles, top=0):
    layers = {}
    for name, item in sorted(profiles.items()):
        peaks, rms = item.peaks, item.rms
        layers[name] = {
            "inputs": item.binding.inputs,
            "calls": item.calls,
            "rows": item.rows,
            "max_peak": peaks.max().item(),
            "max_rms": rms.max().item(),
            "parameter_sha256": item.parameter_sha256,
        }
        if top:
            layers[name]["top_peak"] = _top_features(peaks, top)
            layers[name]["top_rms"] = _top_features(rms, top)
    origin = next(iter(profiles.values())).origin
    return {
        **(origin.as_dict() if origin else {}),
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
        token_split=args.token_split,
        expected_split_sha256=args.expect_split_sha256,
        max_split_bytes=args.max_split_bytes,
        max_line_bytes=args.max_line_bytes,
        max_document_tokens=args.max_document_tokens,
        start_window=args.start_window,
        context_size=args.context_size,
        layers=args.layer,
        blocks=args.block,
        smoothing_only=args.smoothing_only,
        max_windows=args.max_windows,
        max_profile_bytes=args.max_profile_bytes,
        max_template_bytes=args.max_template_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
    )
    _publish(args, profiles)


def _inspect(args):
    if not 0 <= args.top <= 128:
        raise ValueError("Top feature count must be between 0 and 128")
    profiles = load_input_profiles(
        args.profile, max_profile_bytes=args.max_profile_bytes
    )
    if args.layer:
        if len(set(args.layer)) != len(args.layer):
            raise ValueError("Profile layer paths must be distinct")
        missing = sorted(set(args.layer) - profiles.keys())
        if missing:
            raise ValueError(f"Unknown input profile layer {missing[0]!r}")
        profiles = {name: profiles[name] for name in args.layer}
    print(json.dumps(_summary(profiles, args.top), indent=2, allow_nan=False))


def _merge(args):
    _check_destination(args.destination)
    if len(args.parts) < 2:
        raise ValueError("Supply at least two input profile files")
    identities = set()
    for path in args.parts:
        info = path.stat()
        key = (info.st_dev, info.st_ino)
        if key in identities:
            raise ValueError(f"Repeated input profile file: {path}")
        identities.add(key)
    parts = (
        load_input_profiles(path, max_profile_bytes=args.max_profile_bytes)
        for path in args.parts
    )
    combined = merge_input_profiles(parts, max_profile_bytes=args.max_profile_bytes)
    _publish(args, combined)


def add_profile_commands(commands):
    parser = commands.add_parser(
        "profile-stock",
        help="Record per-column peaks and square sums for a local decoder.",
    )
    parser.add_argument("source", type=Path, help="Local Safetensors model directory.")
    parser.add_argument(
        "documents", type=Path, nargs="?", help="JSONL token documents."
    )
    parser.add_argument("destination", type=Path, help="New input profile file.")
    _split_arguments(parser, "Profile only the fit role of a verified split.")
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
    parser.add_argument(
        "--smoothing-only",
        action="store_true",
        help="With --block or --all-blocks, collect only direct normalization consumers.",
    )
    parser.add_argument("--context-size", type=int, required=True)
    parser.add_argument(
        "--start-window",
        type=int,
        default=0,
        help="Zero-based index of the first window to profile across all documents.",
    )
    parser.add_argument("--max-windows", type=int, default=32)
    parser.add_argument("--max-profile-bytes", type=int, default=_DEFAULT_PROFILE_BYTES)
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    parser.add_argument("--max-line-bytes", type=int, default=_DEFAULT_LINE_BYTES)
    parser.add_argument(
        "--max-document-tokens", type=int, default=_DEFAULT_DOCUMENT_TOKENS
    )
    parser.set_defaults(handler=_capture)

    inspect = commands.add_parser(
        "inspect-profiles",
        help="Verify a profile file and list the strongest input features.",
    )
    inspect.add_argument("profile", type=Path)
    inspect.add_argument(
        "--top", type=int, default=0, help="Show up to 128 columns per metric."
    )
    inspect.add_argument(
        "--layer", action="append", help="Restrict output to a named projection."
    )
    inspect.add_argument(
        "--max-profile-bytes", type=int, default=_DEFAULT_PROFILE_BYTES
    )
    inspect.set_defaults(handler=_inspect)

    merge = commands.add_parser(
        "merge-profiles",
        help="Pool statistics from disjoint token partitions in order.",
    )
    merge.add_argument(
        "destination", type=Path, help="New combined input profile file."
    )
    merge.add_argument(
        "parts", type=Path, nargs="+", help="At least two distinct profile files."
    )
    merge.add_argument("--max-profile-bytes", type=int, default=_DEFAULT_PROFILE_BYTES)
    merge.set_defaults(handler=_merge)
