"""Commands for packing, running, evaluating and inspecting QUIK v2 projections."""

import argparse
import json
from math import prod
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch

from ._activations import MIN_OFFSET_DTYPES
from ._cuda import require_cuda_device
from ._shards import _DEFAULT_SHARD_BYTES, inspect_sharded_model_checkpoint
from ._token_records import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .archive import atomic_output, load_bundle, save_bundle
from .benchmark import benchmark_projection
from .cached_benchmark import add_cached_benchmark_command
from .calibration import calibrate_projection
from .checkpoint import _DEFAULT_TENSOR_LIMIT, shard_model_checkpoint
from .checkpoint_inspection import inspect_model_checkpoint
from .evaluation import evaluate_projection
from .model_calibration import LayerCalibrationOptions
from .profile_cli import add_profile_commands, add_profile_selection, profile_arguments
from .projection import PackedProjection, rank_residual_columns, run_projections
from .stock_blocks import StockBlockPlan
from .stock_budget_cli import add_stock_budget_commands
from .stock_calibration import _DEFAULT_SAMPLE_BYTES, pack_stock_checkpoint
from .stock_evaluation import add_stock_evaluation_command
from .stock_inspection import (
    _source_arguments,
    _source_options,
    add_stock_inspection_command,
)
from .stock_smoothing_cli import add_smoothing_commands
from .text_cli import _split_arguments, add_text_command
from .transformers_cli import _checkpoint_digest_argument, add_decode_command

# Larger outputs use the existing serial streaming path to bound host workspace.
_MAX_JOINT_OUTPUT_VALUES = 1 << 20


def _array(path):
    with Path(path).open("rb") as stream:
        array = np.load(stream, allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError(f"{path} must be a single NumPy array in .npy format")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{path} must contain real floating-point values")
    return torch.from_numpy(array.astype(np.float32, copy=False))


def _check_output_path(output, *inputs):
    resolved = output.resolve()
    for source in inputs:
        if source is None:
            continue
        if resolved == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            raise ValueError(f"Projection output must differ from input {source}")


def _pack(args):
    _check_output_path(args.bundle, args.weight, args.bias, args.calibration)
    weight = _array(args.weight)
    bias = _array(args.bias) if args.bias is not None else None
    if args.calibration is None and (args.keep or args.keep_fraction):
        raise ValueError(
            "--keep and --keep-fraction require representative rows supplied with --calibration"
        )
    if args.calibration is None and args.fit_scales:
        raise ValueError(
            "--fit-scales requires representative input rows supplied with --calibration"
        )
    use_feedback = args.weight_method != "clip"
    if args.calibration is None and use_feedback:
        raise ValueError(
            "Hessian weight fitting requires representative input rows supplied with --calibration"
        )
    if not use_feedback and (
        args.gptq_block_size is not None or args.gptq_damping is not None
    ):
        raise ValueError("Hessian options require --weight-method gptq or sparsegpt")
    samples = _array(args.calibration) if args.calibration is not None else None
    residual = (
        rank_residual_columns(
            weight,
            samples,
            args.keep,
            fraction=args.keep_fraction,
            method=args.residual_selection,
        )
        if samples is not None
        else ()
    )
    options = dict(
        bits=args.bits,
        group_size=args.group_size,
        residual_columns=residual,
        bias=bias,
        sparsity=args.sparsity,
        sparsity_selection=args.sparsity_selection,
        activation_mode=args.activation_mode,
        activation_bits=args.activation_bits,
        activation_dtype=args.activation_dtype,
    )
    if args.fit_scales or use_feedback:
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
    _check_output_path(args.output, args.bundle, args.inputs)
    device = _execution_device(args.device)
    options = _inference_options(device, args)
    projection = _load_projection(args.bundle, args.name).to(device)
    output = projection(_array(args.inputs).to(device), **options)
    with atomic_output(args.output) as stream:
        np.save(stream, output.cpu().numpy(), allow_pickle=False)


def _add_inference_options(command):
    command.add_argument(
        "--device", default="cpu", help="Execution device (cpu, cuda, or cuda:<index>)."
    )
    command.add_argument(
        "--fuse-cuda-epilogue",
        action="store_true",
        help="Fuse supported residual and bias additions into the CUDA kernel.",
    )
    command.add_argument(
        "--cuda-tiled",
        action="store_true",
        help="Use shared-memory CUDA kernels for eligible packed projections.",
    )
    command.add_argument(
        "--cuda-mma",
        action="store_true",
        help="Use CUDA warp MMA for eligible dense integer and structured 2:4 projections.",
    )
    command.add_argument(
        "--cuda-quantize",
        action="store_true",
        help="Quantize and pack symmetric, affine or minimum-offset activations on CUDA.",
    )


def _inference_options(device, args):
    options = {"fuse_cuda_epilogue": args.fuse_cuda_epilogue}
    for option in ("cuda_tiled", "cuda_mma", "cuda_quantize"):
        if getattr(args, option):
            if device.type != "cuda":
                flag = "--" + option.replace("_", "-")
                raise ValueError(f"{flag} requires a CUDA execution device")
            options[option] = True
    return options


def _many_outputs(bundle, names, inputs, device, options):
    if device.type == "cpu" and inputs.ndim and len(names) > 1:
        count = prod(inputs.shape[:-1]) * sum(
            bundle[name].shape.outputs for name in names
        )
        if count <= _MAX_JOINT_OUTPUT_VALUES:
            selected = {name: bundle[name] for name in names}
            yield from run_projections(selected, inputs, **options).values()
            return
    prepare_options = {"cuda_quantize": True} if options.get("cuda_quantize") else {}
    prepared = (
        bundle[names[0]].to(device).prepare_activations(inputs, **prepare_options)
    )
    for name in names:
        layer = bundle.pop(name).to(device)
        try:
            output = layer(prepared, **options).cpu()
        except ValueError as error:
            raise ValueError(f"Projection {name!r}: {error}") from error
        del layer
        yield output


def _run_many(args):
    _check_output_path(args.output, args.bundle, args.inputs)
    bundle = load_bundle(args.bundle)
    names = args.names or list(bundle)
    if len(names) != len(set(names)) or any(name not in bundle for name in names):
        raise ValueError(
            "Each selected projection must be distinct and present in the bundle"
        )
    device = _execution_device(args.device)
    options = _inference_options(device, args)
    inputs = _array(args.inputs).to(device)
    with atomic_output(args.output) as stream, ZipFile(stream, "w") as archive:
        with archive.open("names.npy", "w") as entry:
            np.save(entry, np.asarray(names, dtype=str), allow_pickle=False)
        outputs = _many_outputs(bundle, names, inputs, device, options)
        for index, values in enumerate(outputs):
            with archive.open(f"output_{index}.npy", "w", force_zip64=True) as entry:
                np.save(entry, values.numpy(), allow_pickle=False)


def _inspect(args):
    if args.bundle.is_dir():
        report = inspect_sharded_model_checkpoint(
            args.bundle, max_shard_bytes=args.max_shard_bytes
        )
        print(json.dumps(report, indent=2))
        return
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
            "activation_bits": layer.shape.activation_bits,
            "packed_bytes": layer.codes.numel() + mask_bytes,
            "mask_bytes": mask_bytes,
            "residual_columns": layer.residual_columns.tolist(),
            "has_bias": layer.bias is not None,
        }
        if layer.shape.activation_dtype is not None:
            properties[name]["activation_dtype"] = layer.shape.activation_dtype
    print(json.dumps(properties, indent=2))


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


def _measure_inputs(args):
    device = _execution_device(args.device)
    options = _inference_options(device, args)
    projection = _load_projection(args.bundle, args.name).to(device)
    return {
        "projection": projection,
        "weight": _array(args.weight),
        "inputs": _array(args.inputs),
        "workload": args.workload,
        "bias": _array(args.bias) if args.bias is not None else None,
        **options,
    }


def _benchmark(args):
    report = benchmark_projection(
        **_measure_inputs(args), warmup=args.warmup, repeats=args.repeats
    )
    report["projection_name"] = args.name
    print(json.dumps(report, indent=2, allow_nan=False))


def _evaluate(args):
    report = evaluate_projection(
        **_measure_inputs(args),
        atol=args.atol,
        rtol=args.rtol,
        batch_rows=args.batch_rows,
    )
    report["projection_name"] = args.name
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(
        args.require_within_tolerance and not report["error"]["within_tolerance"]
    )


def _add_packing_options(pack):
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
        help="Choose symmetric, zero-anchored affine, or minimum-offset activations.",
    )
    pack.add_argument(
        "--activation-bits",
        type=int,
        choices=(4, 8),
        help="Activation code width (default: 8, or the weight width in minimum-offset mode).",
    )
    pack.add_argument(
        "--activation-dtype",
        choices=tuple(MIN_OFFSET_DTYPES),
        help="Arithmetic precision for minimum-offset activations (default: float16).",
    )
    pack.add_argument(
        "--keep", type=int, default=0, help="Minimum floating input feature count."
    )
    pack.add_argument(
        "--keep-fraction",
        type=float,
        default=0.0,
        help="Keep at least floor(input width × fraction) floating input features.",
    )
    pack.add_argument(
        "--residual-selection",
        choices=("weighted-peak", "activation-peak"),
        default="weighted-peak",
        help="Rank floating features by weighted peaks or activation peaks alone.",
    )
    pack.add_argument(
        "--weight-method",
        choices=("clip", "gptq", "sparsegpt"),
        default="clip",
        help="Fit dense GPTQ or structured 2:4 SparseGPT with calibration rows.",
    )
    pack.add_argument(
        "--gptq-block-size", type=int, help="Maximum Hessian block width."
    )
    pack.add_argument("--gptq-damping", type=float, help="Fractional Hessian damping.")


def _pack_stock(args):
    if args.input_profile is not None:
        if args.residual_selection != "weighted-peak":
            raise ValueError("Use --profile-metric to select a saved profile statistic")
        if not args.keep and not args.keep_fraction:
            raise ValueError("--input-profile requires --keep or --keep-fraction")
    if args.layers and len(set(args.layers)) != len(args.layers):
        raise ValueError("Each --layer path must be distinct")
    if args.layers and args.int8_down:
        raise ValueError("--int8-down requires --block or --all-blocks")
    if args.layers and args.progressive:
        raise ValueError("--progressive requires --block or --all-blocks")
    if args.weight_method == "clip" and (
        args.gptq_block_size is not None or args.gptq_damping is not None
    ):
        raise ValueError("Hessian options require --weight-method gptq or sparsegpt")
    options = LayerCalibrationOptions(
        bits=args.bits,
        group_size=args.group_size,
        activation_bits=args.activation_bits,
        activation_mode=args.activation_mode,
        activation_dtype=args.activation_dtype,
        sparsity=args.sparsity,
        sparsity_selection=args.sparsity_selection,
        keep=args.keep,
        keep_fraction=args.keep_fraction,
        residual_selection=args.residual_selection,
        weight_method=args.weight_method,
        **{
            name: getattr(args, name)
            for name in ("gptq_block_size", "gptq_damping")
            if getattr(args, name) is not None
        },
    )
    summary = pack_stock_checkpoint(
        args.source,
        args.documents,
        args.destination,
        layers=(
            dict.fromkeys(args.layers, options)
            if args.layers
            else StockBlockPlan(
                options,
                blocks=None if args.all_blocks else tuple(args.block),
                int8_down=args.int8_down,
            )
        ),
        context_size=args.context_size,
        progressive=args.progressive,
        token_split=args.token_split,
        expected_split_sha256=args.expect_split_sha256,
        max_split_bytes=args.max_split_bytes,
        **profile_arguments(args),
        max_windows=args.max_windows,
        max_rows=args.max_rows,
        seed=args.seed,
        **_source_options(args),
        max_sample_bytes=args.max_sample_bytes,
        max_shard_bytes=args.max_shard_bytes,
        max_line_bytes=args.max_line_bytes,
        max_document_tokens=args.max_document_tokens,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


def _add_stock_packing(commands):
    parser = commands.add_parser(
        "pack-stock",
        help="Calibrate a local Safetensors model and save a packed checkpoint.",
    )
    parser.add_argument(
        "source", type=Path, help="Local model directory including config.json."
    )
    parser.add_argument(
        "documents", type=Path, nargs="?", help="Calibration JSONL token documents."
    )
    parser.add_argument(
        "destination",
        type=Path,
        help="New file, or new directory with --max-shard-bytes.",
    )
    _split_arguments(
        parser,
        "Calibrate from the fit role of a verified split instead of a JSONL file.",
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--layer",
        dest="layers",
        action="append",
        help="Named backbone projection. Repeat to pack more layers.",
    )
    selection.add_argument(
        "--block",
        type=int,
        action="append",
        help="Zero-based decoder block index. Repeat to pack more blocks.",
    )
    selection.add_argument(
        "--all-blocks",
        action="store_true",
        help="Pack the attention and MLP projections in every decoder block.",
    )
    parser.add_argument(
        "--int8-down",
        action="store_true",
        help="Set each selected block's MLP output to 8-bit weights and activations.",
    )
    parser.add_argument(
        "--progressive",
        action="store_true",
        help="Calibrate selected blocks in model order and measure packed-prefix drift.",
    )
    parser.add_argument(
        "--context-size",
        required=True,
        type=int,
        help="Maximum tokens in each disjoint calibration window.",
    )
    parser.add_argument("--max-windows", type=int, default=32)
    parser.add_argument(
        "--max-rows", type=int, default=128, help="Rows sampled per target projection."
    )
    parser.add_argument("--seed", type=int, default=0)
    _source_arguments(parser)
    parser.add_argument(
        "--max-sample-bytes",
        type=int,
        default=_DEFAULT_SAMPLE_BYTES,
        help="Upper bound on retained activation samples, peak profiles and token replay.",
    )
    parser.add_argument("--max-shard-bytes", type=int)
    parser.add_argument("--max-line-bytes", type=int, default=_DEFAULT_LINE_BYTES)
    parser.add_argument(
        "--max-document-tokens", type=int, default=_DEFAULT_DOCUMENT_TOKENS
    )
    _add_packing_options(parser)
    add_profile_selection(parser)
    parser.set_defaults(handler=_pack_stock)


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
    _add_packing_options(pack)
    pack.add_argument("--bias", type=Path)
    pack.add_argument("--calibration", type=Path)
    pack.add_argument(
        "--fit-scales",
        action="store_true",
        help="Fit weight clipping on calibration outputs.",
    )
    pack.add_argument("--name", default="projection")
    pack.set_defaults(handler=_pack)

    run = commands.add_parser("run", help="Apply a packed projection to a NumPy array.")
    run.add_argument("bundle", type=Path)
    run.add_argument("inputs", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--name", default="projection")
    _add_inference_options(run)
    run.set_defaults(handler=_run)

    many = commands.add_parser(
        "run-many", help="reuse prepared activations across compatible projections"
    )
    many.add_argument("bundle", type=Path)
    many.add_argument("inputs", type=Path)
    many.add_argument("output", type=Path, help="output NumPy archive")
    many.add_argument(
        "--name", dest="names", action="append", help="projection to include, in order"
    )
    _add_inference_options(many)
    many.set_defaults(handler=_run_many)

    inspect = commands.add_parser(
        "inspect",
        help="Display the projection shapes and packing settings in a bundle.",
    )
    inspect.add_argument("--max-shard-bytes", type=int)
    inspect.add_argument("bundle", type=Path)
    inspect.set_defaults(handler=_inspect)

    inventory = commands.add_parser(
        "inspect-checkpoint",
        help="Verify a model file or shard directory and report its storage layout.",
    )
    inventory.add_argument("checkpoint", type=Path)
    _checkpoint_digest_argument(inventory)
    inventory.add_argument("--max-shard-bytes", type=int)
    inventory.add_argument(
        "--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT
    )
    inventory.add_argument(
        "--details",
        action="store_true",
        help="Include module bindings, field byte ranges and SHA-256 digests.",
    )
    inventory.set_defaults(handler=_inspect_checkpoint)

    evaluate = commands.add_parser(
        "evaluate", help="Measure output error and stored tensor bytes."
    )
    benchmark = commands.add_parser(
        "benchmark",
        help="Time direct, prepared and dense projections on the same input.",
    )
    for command in (evaluate, benchmark):
        command.add_argument("bundle", type=Path)
        command.add_argument("weight", type=Path)
        command.add_argument("inputs", type=Path)
        command.add_argument(
            "--workload", required=True, help="Name for the evaluation input set."
        )
        command.add_argument("--name", default="projection")
        _add_inference_options(command)
        command.add_argument(
            "--bias", type=Path, help="Use this bias for the dense reference."
        )
    benchmark.add_argument(
        "--warmup", type=int, default=2, help="Untimed rounds after the first calls."
    )
    benchmark.add_argument(
        "--repeats", type=int, default=9, help="Recorded rounds per operation."
    )
    benchmark.set_defaults(handler=_benchmark)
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

    shard = commands.add_parser(
        "shard-checkpoint",
        help="Stream a portable model checkpoint into a new shard directory.",
    )
    shard.add_argument("checkpoint", type=Path)
    shard.add_argument("directory", type=Path)
    _checkpoint_digest_argument(shard)
    shard.add_argument("--max-shard-bytes", type=int, default=_DEFAULT_SHARD_BYTES)
    shard.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    shard.set_defaults(handler=_shard_checkpoint)
    add_decode_command(commands)
    add_cached_benchmark_command(commands)
    _add_stock_packing(commands)
    add_stock_inspection_command(commands)
    add_stock_budget_commands(commands)
    add_stock_evaluation_command(commands)
    add_profile_commands(commands)
    add_smoothing_commands(commands)
    add_text_command(commands)
    args = parser.parse_args(argv)
    try:
        return args.handler(args) or 0
    except (ValueError, TypeError, RuntimeError, OSError, BadZipFile) as error:
        parser.error(str(error))
