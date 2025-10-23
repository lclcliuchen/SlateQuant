"""Inspect, verify and repartition complete model checkpoints."""

import json
from pathlib import Path

from ._shards import _DEFAULT_SHARD_BYTES
from .checkpoint import _DEFAULT_TENSOR_LIMIT, shard_model_checkpoint
from .checkpoint_inspection import inspect_model_checkpoint


def _checkpoint_digest_argument(parser):
    parser.add_argument(
        "--expect-checkpoint-sha256",
        help="Require the SHA-256 of the complete checkpoint, including its checksum.",
    )


def _inspect_checkpoint(args):
    report = inspect_model_checkpoint(
        args.checkpoint,
        details=args.details,
        expected_checkpoint_sha256=args.expect_checkpoint_sha256,
        max_tensor_bytes=args.max_tensor_bytes,
        max_shard_bytes=args.max_shard_bytes,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


def _shard_checkpoint(args):
    shard_model_checkpoint(
        args.checkpoint,
        args.directory,
        expected_checkpoint_sha256=args.expect_checkpoint_sha256,
        max_shard_bytes=args.max_shard_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
    )


def _checkpoint_limits(parser, *, shard_bytes=None):
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=shard_bytes,
        help="Upper bound in bytes for one checkpoint shard.",
    )
    parser.add_argument(
        "--max-tensor-bytes",
        type=int,
        default=_DEFAULT_TENSOR_LIMIT,
        help="Upper bound in bytes for each complete tensor payload.",
    )


def add_checkpoint_commands(commands):
    inventory = commands.add_parser(
        "inspect-checkpoint",
        help="Verify a model file or shard directory and report its storage layout.",
    )
    inventory.add_argument("checkpoint", type=Path)
    _checkpoint_digest_argument(inventory)
    _checkpoint_limits(inventory)
    inventory.add_argument(
        "--details",
        action="store_true",
        help="Include module bindings, field byte ranges and SHA-256 digests.",
    )
    inventory.set_defaults(handler=_inspect_checkpoint)

    shard = commands.add_parser(
        "shard-checkpoint",
        help="Stream a portable model checkpoint into a new shard directory.",
    )
    shard.add_argument("checkpoint", type=Path)
    shard.add_argument("directory", type=Path)
    _checkpoint_digest_argument(shard)
    _checkpoint_limits(shard, shard_bytes=_DEFAULT_SHARD_BYTES)
    shard.set_defaults(handler=_shard_checkpoint)
