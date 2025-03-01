"""Commands for packing, running and inspecting QUIK v2 projections."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from .archive import atomic_output, load_bundle, save_bundle
from .projection import PackedProjection, rank_residual_columns


def _array(path):
    with Path(path).open("rb") as stream:
        array = np.load(stream, allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError(f"{path} must be a single NumPy array in .npy format")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{path} must contain real floating-point values")
    return torch.from_numpy(array.astype(np.float32, copy=False))


def _pack(args):
    weight = _array(args.weight)
    bias = _array(args.bias) if args.bias is not None else None
    residual = ()
    if args.calibration is not None:
        residual = rank_residual_columns(weight, _array(args.calibration), args.keep)
    elif args.keep:
        raise ValueError("--keep requires representative input rows supplied with --calibration")
    layer = PackedProjection.from_weight(
        weight, bits=args.bits, group_size=args.group_size, residual_columns=residual, bias=bias,
    )
    save_bundle(args.bundle, {args.name: layer})


def _run(args):
    bundle = load_bundle(args.bundle)
    if args.name not in bundle:
        raise ValueError(f"Bundle does not contain projection {args.name!r}")
    output = bundle[args.name](_array(args.inputs))
    with atomic_output(args.output) as stream:
        np.save(stream, output.numpy(), allow_pickle=False)


def _inspect(args):
    properties = {
        name: {
            "inputs": layer.shape.inputs,
            "outputs": layer.shape.outputs,
            "bits": layer.shape.bits,
            "group_size": layer.shape.group_size,
            "packed_bytes": layer.codes.numel(),
            "residual_columns": layer.residual_columns.tolist(),
            "has_bias": layer.bias is not None,
        }
        for name, layer in load_bundle(args.bundle).items()
    }
    print(json.dumps(properties, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="quik", description="Run packed mixed-precision projections on CPU.")
    commands = parser.add_subparsers(dest="command", required=True)

    pack = commands.add_parser("pack", help="Calibrate and pack a floating-point NumPy weight matrix.")
    pack.add_argument("weight", type=Path)
    pack.add_argument("bundle", type=Path)
    pack.add_argument("--bits", type=int, choices=(4, 8), default=4)
    pack.add_argument("--group-size", type=int, default=128)
    pack.add_argument("--bias", type=Path)
    pack.add_argument("--calibration", type=Path)
    pack.add_argument("--keep", type=int, default=0)
    pack.add_argument("--name", default="projection")
    pack.set_defaults(handler=_pack)

    run = commands.add_parser("run", help="Apply a packed projection to a NumPy array.")
    run.add_argument("bundle", type=Path)
    run.add_argument("inputs", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--name", default="projection")
    run.set_defaults(handler=_run)

    inspect = commands.add_parser("inspect", help="Display the projection shapes and packing settings in a bundle.")
    inspect.add_argument("bundle", type=Path)
    inspect.set_defaults(handler=_inspect)

    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, TypeError, OSError, BadZipFile) as error:
        parser.error(str(error))
    return 0
