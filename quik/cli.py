"""Commands for packing, running, evaluating and inspecting QUIK v2 projections."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from ._activations import MIN_OFFSET_DTYPES
from ._cuda import require_cuda_device
from .archive import atomic_output, load_bundle, save_bundle
from .calibration import calibrate_projection
from .evaluation import evaluate_projection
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
    if args.calibration is None and args.keep:
        raise ValueError(
            "--keep requires representative input rows supplied with --calibration"
        )
    if args.calibration is None and args.fit_scales:
        raise ValueError(
            "--fit-scales requires representative input rows supplied with --calibration"
        )
    if args.calibration is None and args.weight_method == "gptq":
        raise ValueError(
            "GPTQ requires representative input rows supplied with --calibration"
        )
    if args.weight_method != "gptq" and (
        args.gptq_block_size is not None or args.gptq_damping is not None
    ):
        raise ValueError("GPTQ options require --weight-method gptq")
    samples = _array(args.calibration) if args.calibration is not None else None
    residual = (
        rank_residual_columns(weight, samples, args.keep) if samples is not None else ()
    )
    options = dict(
        bits=args.bits,
        group_size=args.group_size,
        residual_columns=residual,
        bias=bias,
        sparsity=args.sparsity,
        sparsity_selection=args.sparsity_selection,
        activation_mode=args.activation_mode,
        activation_dtype=args.activation_dtype,
    )
    if args.fit_scales or args.weight_method == "gptq":
        if args.gptq_block_size is not None:
            options["gptq_block_size"] = args.gptq_block_size
        if args.gptq_damping is not None:
            options["gptq_damping"] = args.gptq_damping
        layer = calibrate_projection(
            weight, samples, weight_method=args.weight_method, **options
        ).projection
    else:
        layer = PackedProjection.from_weight(weight, calibration=samples, **options)
    save_bundle(args.bundle, {args.name: layer})


def _load_projection(path, name):
    bundle = load_bundle(path)
    if name not in bundle:
        raise ValueError(f"Bundle does not contain projection {name!r}")
    return bundle[name]


def _execution_device(value):
    try:
        device = torch.device(value)
    except RuntimeError as error:
        raise ValueError(
            "Execution device must be cpu, cuda, or cuda:<index>"
        ) from error
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type != "cuda":
        raise ValueError("Execution device must be cpu, cuda, or cuda:<index>")
    return torch.device("cuda", require_cuda_device(device))


def _run(args):
    device = _execution_device(args.device)
    projection = _load_projection(args.bundle, args.name).to(device)
    output = projection(
        _array(args.inputs).to(device), fuse_cuda_epilogue=args.fuse_cuda_epilogue
    )
    with atomic_output(args.output) as stream:
        np.save(stream, output.cpu().numpy(), allow_pickle=False)


def _inspect(args):
    properties = {}
    for name, layer in load_bundle(args.bundle).items():
        mask_bytes = layer.masks.numel() if layer.masks is not None else 0
        properties[name] = {
            "inputs": layer.shape.inputs,
            "outputs": layer.shape.outputs,
            "bits": layer.shape.bits,
            "group_size": layer.shape.group_size,
            "sparsity": layer.shape.sparsity,
            "activation_mode": layer.shape.activation_mode,
            "packed_bytes": layer.codes.numel() + mask_bytes,
            "mask_bytes": mask_bytes,
            "residual_columns": layer.residual_columns.tolist(),
            "has_bias": layer.bias is not None,
        }
        if layer.shape.activation_dtype is not None:
            properties[name]["activation_dtype"] = layer.shape.activation_dtype
    print(json.dumps(properties, indent=2))


def _evaluate(args):
    projection = _load_projection(args.bundle, args.name).to(
        _execution_device(args.device)
    )
    report = evaluate_projection(
        projection,
        _array(args.weight),
        _array(args.inputs),
        workload=args.workload,
        bias=_array(args.bias) if args.bias is not None else None,
        atol=args.atol,
        rtol=args.rtol,
        batch_rows=args.batch_rows,
    )
    report["projection_name"] = args.name
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(
        args.require_within_tolerance and not report["error"]["within_tolerance"]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="quik", description="Run packed projections on CPU or NVIDIA CUDA."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    pack = commands.add_parser(
        "pack", help="Calibrate and pack a floating-point NumPy weight matrix."
    )
    pack.add_argument("weight", type=Path)
    pack.add_argument("bundle", type=Path)
    pack.add_argument("--bits", type=int, choices=(4, 8), default=4)
    pack.add_argument("--group-size", type=int, default=128)
    pack.add_argument(
        "--sparsity",
        choices=("dense", "2:4"),
        default="dense",
        help="Keep two weight positions per block of four when set to 2:4.",
    )
    pack.add_argument(
        "--sparsity-selection",
        choices=("magnitude", "activation"),
        default="magnitude",
        help="Select 2:4 survivors by magnitude or representative activation error.",
    )
    pack.add_argument(
        "--activation-mode",
        choices=("symmetric", "affine", "min-offset"),
        default="symmetric",
        help="Choose symmetric INT8, zero-anchored affine INT8, or minimum-offset activations.",
    )
    pack.add_argument(
        "--activation-dtype",
        choices=tuple(MIN_OFFSET_DTYPES),
        help="Arithmetic precision for minimum-offset activations (default: float16).",
    )
    pack.add_argument("--bias", type=Path)
    pack.add_argument("--calibration", type=Path)
    pack.add_argument("--keep", type=int, default=0)
    pack.add_argument(
        "--fit-scales",
        action="store_true",
        help="Fit weight clipping on calibration outputs.",
    )
    pack.add_argument(
        "--weight-method",
        choices=("clip", "gptq"),
        default="clip",
        help="Use GPTQ error feedback for dense weights and fit scales on calibration rows.",
    )
    pack.add_argument(
        "--gptq-block-size", type=int, help="Maximum Hessian block width."
    )
    pack.add_argument("--gptq-damping", type=float, help="Fractional Hessian damping.")
    pack.add_argument("--name", default="projection")
    pack.set_defaults(handler=_pack)

    run = commands.add_parser("run", help="Apply a packed projection to a NumPy array.")
    run.add_argument("bundle", type=Path)
    run.add_argument("inputs", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--name", default="projection")
    run.add_argument(
        "--device", default="cpu", help="Execution device (cpu, cuda, or cuda:<index>)."
    )
    run.add_argument(
        "--fuse-cuda-epilogue",
        action="store_true",
        help="Fuse supported residual and bias additions into the CUDA kernel.",
    )
    run.set_defaults(handler=_run)

    inspect = commands.add_parser(
        "inspect",
        help="Display the projection shapes and packing settings in a bundle.",
    )
    inspect.add_argument("bundle", type=Path)
    inspect.set_defaults(handler=_inspect)

    evaluate = commands.add_parser(
        "evaluate", help="Measure output error and stored tensor bytes."
    )
    evaluate.add_argument("bundle", type=Path)
    evaluate.add_argument("weight", type=Path)
    evaluate.add_argument("inputs", type=Path)
    evaluate.add_argument(
        "--workload", required=True, help="Name for the evaluation input set."
    )
    evaluate.add_argument("--name", default="projection")
    evaluate.add_argument(
        "--device", default="cpu", help="Execution device (cpu, cuda, or cuda:<index>)."
    )
    evaluate.add_argument(
        "--bias", type=Path, help="Use this bias for the dense reference."
    )
    evaluate.add_argument(
        "--atol", type=float, default=0.0, help="Absolute error tolerance (default: 0)."
    )
    evaluate.add_argument(
        "--rtol", type=float, default=0.0, help="Relative error tolerance (default: 0)."
    )
    evaluate.add_argument(
        "--batch-rows", type=int, default=256, help="Rows per evaluation batch."
    )
    evaluate.add_argument(
        "--require-within-tolerance",
        action="store_true",
        help="Exit with status 1 if any output exceeds tolerance.",
    )
    evaluate.set_defaults(handler=_evaluate)

    args = parser.parse_args(argv)
    try:
        return args.handler(args) or 0
    except (ValueError, TypeError, RuntimeError, OSError, BadZipFile) as error:
        parser.error(str(error))
