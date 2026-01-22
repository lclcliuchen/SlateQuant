import os
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    ProjectionShape,
    evaluate_projection,
    plan_projection_bindings,
    save_bundle,
)
from slatequant import _cuda as cuda_backend
from slatequant.cli import main
from slatequant.projection import _grouped_activation_codes, _row_quantize


@pytest.mark.parametrize(
    ("inputs", "group_size"), [(1, 128), (9, 3), (11, 5), (258, 129), (257, 129)]
)
def test_grouped_activation_codes_match_per_group_cpu_definition(inputs, group_size):
    geometry = ProjectionShape(inputs, 2, 4, group_size)
    values = torch.randn(4, inputs * 2, generator=torch.Generator().manual_seed(461))[
        :, ::2
    ]
    values[1].zero_()
    codes, scales, zeros, minimums = _grouped_activation_codes(values, geometry)

    assert zeros is None and minimums is None
    assert codes.shape == (4, geometry.groups, geometry.stored_width)
    assert scales.shape == (4, geometry.groups)
    assert codes.is_contiguous()
    assert scales.is_contiguous()
    for group in range(geometry.groups):
        part = values[:, geometry.span(group)]
        expected_codes, expected_scales = _row_quantize(part, 127)
        torch.testing.assert_close(
            codes[:, group, : part.shape[1]], expected_codes, atol=0, rtol=0
        )
        torch.testing.assert_close(
            scales[:, group], expected_scales.squeeze(-1), atol=0, rtol=0
        )
        assert not codes[:, group, part.shape[1] :].any()


def test_projection_rejects_buffers_on_an_unsupported_device():
    projection = PackedProjection.from_weight(torch.ones(1, 2)).to("meta")
    with pytest.raises(ValueError, match="CPU and NVIDIA CUDA"):
        projection(torch.ones(1, 2))


def test_run_rejects_invalid_device_before_writing(tmp_path, capsys):
    output = tmp_path / "output.npy"
    with pytest.raises(SystemExit) as error:
        main(["run", "missing.sqpack", "missing.npy", str(output), "--device", "mps"])
    assert error.value.code == 2
    assert (
        "Execution device must be cpu, cuda, or cuda:<index>" in capsys.readouterr().err
    )
    assert not output.exists()


@pytest.mark.parametrize("flag", ["--cuda-mma", "--cuda-quantize"])
def test_run_rejects_cuda_optimization_on_cpu_before_writing(tmp_path, capsys, flag):
    output = tmp_path / "output.npy"
    output.write_bytes(b"previous result")
    with pytest.raises(SystemExit) as error:
        main(["run", "missing.sqpack", "missing.npy", str(output), flag])
    assert error.value.code == 2
    assert f"{flag} requires a CUDA execution device" in capsys.readouterr().err
    assert output.read_bytes() == b"previous result"


def test_run_gives_a_clear_error_when_an_nvidia_device_is_unavailable(
    monkeypatch, capsys
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as error:
        main(["run", "missing.sqpack", "missing.npy", "output.npy", "--device", "cuda"])
    assert error.value.code == 2
    assert "available NVIDIA GPU" in capsys.readouterr().err


def test_cuda_device_selection_checks_index_and_capability_before_dispatch(
    monkeypatch, capsys
):
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (6, 0))
    for device, reason in (
        ("cuda:2", "device index 2 is unavailable"),
        ("cuda:0", "requires compute capability 6.1 or newer"),
    ):
        with pytest.raises(SystemExit) as error:
            main(
                [
                    "run",
                    "missing.sqpack",
                    "missing.npy",
                    "output.npy",
                    "--device",
                    device,
                ]
            )
        assert error.value.code == 2
        assert reason in capsys.readouterr().err


@pytest.mark.parametrize("gathered", [False, True])
@pytest.mark.parametrize(
    ("bits", "activation_bits", "mma", "sparse"),
    [
        (4, 4, False, False),
        (4, 8, False, False),
        (4, 4, True, False),
        (8, 8, True, False),
        (4, 4, True, True),
        (4, 8, True, True),
    ],
)
def test_fused_launch_uses_outlier_rows_and_one_fp32_result(
    monkeypatch, gathered, bits, activation_bits, mma, sparse
):
    calls = []
    recorded = []
    stream = SimpleNamespace(cuda_stream=17)

    def cupy_view(tensor):
        return SimpleNamespace(
            tensor=tensor, data=SimpleNamespace(ptr=tensor.data_ptr())
        )

    def kernel(grid, block, arguments, *, shared_mem=0):
        calls.append((grid, block, arguments, shared_mem))
        arguments[4].tensor.fill_(5)

    cupy = SimpleNamespace(
        cuda=SimpleNamespace(
            Device=lambda index: nullcontext(),
            ExternalStream=lambda pointer, device_id: nullcontext(),
        ),
        from_dlpack=cupy_view,
    )

    def select(name):
        if mma and bits == 8:
            assert name == "slatequant_mma_int8_fused_projection"
        else:
            prefix = "slatequant_mma_" if mma else "slatequant_"
            suffix = "sparse_fused_projection" if sparse else "fused_grouped_projection"
            assert name == prefix + suffix
        return cupy, kernel

    monkeypatch.setattr(cuda_backend, "require_cuda_device", lambda _: 0)
    monkeypatch.setattr(cuda_backend, "_cuda_kernel", select)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, value: recorded.append((self, value)),
    )
    pack_a4 = activation_bits == 4
    rows, outputs, width = (17, 9, 65) if mma else (3, 2, 5 if pack_a4 else 4)
    if sparse:
        rows, outputs, width = 8, 65, 67
    elif bits == 8:
        width = 33
    activation_bytes = (width + 1) // 2 if pack_a4 else width
    weight_bytes = (width + 3) // 4 if sparse else (width * bits + 7) // 8
    masks = (
        torch.full((outputs, 2, (width + 7) // 8), 0x33, dtype=torch.uint8)
        if sparse
        else None
    )
    codes = torch.zeros(
        rows,
        2,
        activation_bytes,
        dtype=torch.uint8 if pack_a4 else torch.int8,
    )
    steps = torch.ones(rows, 2)
    weights = torch.zeros(outputs, 2, weight_bytes, dtype=torch.uint8)
    scales = torch.ones(outputs, 2)
    source = torch.arange(rows * 14, dtype=torch.float32).reshape(rows, 14)[:, 1::2]
    indices = torch.tensor([1, 6], dtype=torch.int64)
    residual = torch.ones(outputs, 2)
    if gathered:
        source = source.index_select(1, indices)
        indices = None
    result = cuda_backend.grouped_projection(
        codes,
        steps,
        weights,
        scales,
        bits,
        activation_bits=activation_bits,
        activation_width=width,
        masks=masks,
        residual_source=source,
        residual_columns=indices,
        residual_weight=residual,
        mma=mma,
    )

    assert result.dtype == torch.float32
    torch.testing.assert_close(result, torch.full((rows, outputs), 5.0), rtol=0, atol=0)
    assert len(calls) == 1
    grid, block, arguments, shared_mem = calls[0]
    assert (grid, block) == ((1 if mma and not sparse else 2,), (128,))
    assert shared_mem == (4096 if mma else 0)
    metadata = (masks, None, None, source, indices, residual, None)
    for pointer, tensor in zip(arguments[5:12], metadata, strict=True):
        if tensor is None:
            assert isinstance(pointer, np.uint64) and pointer == 0
        else:
            assert pointer.tensor.data_ptr() == tensor.data_ptr()
    assert arguments[0].tensor.data_ptr() == codes.data_ptr()
    assert arguments[12:] == (
        rows,
        outputs,
        2,
        width,
        weight_bytes,
        bits,
        activation_bits,
        *source.stride(),
        2,
    )
    assert len(recorded) == 7 + (not gathered) + sparse
    assert all(value is stream for _, value in recorded)


@pytest.mark.parametrize(
    ("options", "dtype", "message"),
    [
        ({"activation_bits": 4}, torch.uint8, "logical group width"),
        (
            {"activation_bits": 4, "activation_width": 5},
            torch.int8,
            "payload does not match",
        ),
        (
            {"activation_bits": 4, "activation_width": 7},
            torch.uint8,
            "payload does not match",
        ),
        (
            {"activation_bits": 6, "activation_width": 5},
            torch.uint8,
            "activation precision",
        ),
    ],
)
def test_cuda_dispatch_validates_packed_activation_payload(options, dtype, message):
    codes = torch.zeros(1, 2, 3, dtype=dtype)
    scales = torch.ones(1, 2)
    with pytest.raises(ValueError, match=message):
        cuda_backend.grouped_projection(codes, scales, codes, scales, 4, **options)


@pytest.fixture
def record_cuda_launches(monkeypatch):
    launches = []
    stream = SimpleNamespace(cuda_stream=17)
    cupy = SimpleNamespace(
        cuda=SimpleNamespace(
            Device=lambda index: nullcontext(),
            ExternalStream=lambda pointer, device_id: nullcontext(),
        ),
        from_dlpack=lambda tensor: SimpleNamespace(
            data=SimpleNamespace(ptr=tensor.data_ptr())
        ),
    )

    def kernel(name):
        def launch(grid, block, args):
            launches.append((name, grid, block, args))

        return cupy, launch

    monkeypatch.setattr(cuda_backend, "require_cuda_device", lambda _: 0)
    monkeypatch.setattr(cuda_backend, "_cuda_kernel", kernel)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, value: None)
    return launches


@pytest.mark.parametrize(
    ("rows", "outputs", "width", "kind", "requested", "selected"),
    [
        (5, 35, 65, "symmetric", True, "slatequant_tiled_dense_projection"),
        (5, 35, 65, "min-offset", True, "slatequant_tiled_dense_projection"),
        (3, 35, 65, "symmetric", True, "slatequant_grouped_projection"),
        (5, 31, 65, "symmetric", True, "slatequant_grouped_projection"),
        (5, 35, 31, "symmetric", True, "slatequant_grouped_projection"),
        (5, 35, 65, "sparse", True, "slatequant_tiled_sparse_projection"),
        (5, 35, 65, "fused", True, "slatequant_tiled_dense_fused_projection"),
        (5, 35, 65, "sparse-fused", True, "slatequant_tiled_sparse_fused_projection"),
        (5, 35, 65, "sparse", False, "slatequant_sparse_24_projection"),
        (5, 31, 65, "sparse-fused", True, "slatequant_fused_grouped_projection"),
        (5, 35, 65, "symmetric", False, "slatequant_grouped_projection"),
    ],
)
def test_tiled_cuda_dispatch_preserves_packed_abi_and_fallback(
    record_cuda_launches, rows, outputs, width, kind, requested, selected
):
    sparse = kind in ("sparse", "sparse-fused")
    fused = kind in ("fused", "sparse-fused")
    uses_minimum = kind in ("min-offset", "sparse-fused")
    activation_bytes = (width + 1) // 2
    packed_width = (width + 3) // 4 if sparse else activation_bytes
    codes = torch.zeros(rows, 2, activation_bytes, dtype=torch.uint8)
    weights = torch.zeros(outputs, 2, packed_width, dtype=torch.uint8)
    offsets = torch.full((rows, 2), -8, dtype=torch.int32) if uses_minimum else None
    minimums = torch.full((rows, 2), 1.25) if uses_minimum else None
    masks = (
        torch.zeros(outputs, 2, (width + 7) // 8, dtype=torch.uint8) if sparse else None
    )
    bias = torch.zeros(outputs) if fused else None
    residual_source = torch.ones(rows, 1) if kind == "sparse-fused" else None
    residual_weight = torch.ones(outputs, 1) if residual_source is not None else None
    result = cuda_backend.grouped_projection(
        codes,
        torch.ones(rows, 2),
        weights,
        torch.ones(outputs, 2),
        4,
        activation_bits=4,
        activation_width=width,
        zero_points=offsets,
        minimums=minimums,
        masks=masks,
        residual_source=residual_source,
        residual_weight=residual_weight,
        bias=bias,
        tiled=requested,
    )
    assert result.shape == (rows, outputs)
    assert result.dtype == (torch.float32 if fused else torch.float64)
    ((name, grid, block, args),) = record_cuda_launches
    assert name == selected and block == (128,)
    if selected.startswith("slatequant_tiled_"):
        assert grid == (4,)
        assert args[0].data.ptr == codes.data_ptr()
        metadata = (
            (masks, offsets, minimums) if sparse or fused else (offsets, minimums)
        )
        dimensions = (rows, outputs, 2, width, packed_width, 4, 4)
        if fused:
            metadata += (residual_source, None, residual_weight, bias)
            dimensions += (1, 1, 1) if residual_source is not None else (0, 0, 0)
        for pointer, tensor in zip(args[5 : 5 + len(metadata)], metadata, strict=True):
            if tensor is None:
                assert isinstance(pointer, np.uint64) and pointer == 0
            else:
                assert pointer.data.ptr == tensor.data_ptr()
        assert args[5 + len(metadata) :] == dimensions


@pytest.mark.parametrize(
    ("shape", "capability", "kind", "tiled", "mma", "selected"),
    [
        (
            (16, 8, 64),
            (8, 0),
            "dense",
            False,
            True,
            "slatequant_mma_grouped_projection",
        ),
        (
            (17, 35, 65),
            (8, 9),
            "dense",
            True,
            True,
            "slatequant_mma_grouped_projection",
        ),
        (
            (17, 35, 65),
            (8, 0),
            "dense",
            True,
            False,
            "slatequant_tiled_dense_projection",
        ),
        (
            (17, 35, 65),
            (7, 5),
            "dense",
            True,
            True,
            "slatequant_tiled_dense_projection",
        ),
        ((17, 35, 65), (9, 0), "dense", False, True, "slatequant_grouped_projection"),
        (
            (15, 35, 65),
            (8, 0),
            "dense",
            True,
            True,
            "slatequant_tiled_dense_projection",
        ),
        ((17, 7, 65), (8, 0), "dense", True, True, "slatequant_grouped_projection"),
        (
            (17, 35, 63),
            (8, 0),
            "dense",
            True,
            True,
            "slatequant_tiled_dense_projection",
        ),
        ((17, 35, 65), (8, 0), "a8", True, True, "slatequant_tiled_dense_projection"),
        ((17, 35, 65), (8, 0), "w8", True, True, "slatequant_tiled_dense_projection"),
        (
            (16, 8, 32),
            (8, 0),
            "dense-int8",
            False,
            True,
            "slatequant_mma_int8_grouped_projection",
        ),
        (
            (16, 8, 31),
            (8, 0),
            "dense-int8",
            False,
            True,
            "slatequant_grouped_projection",
        ),
        (
            (15, 8, 32),
            (8, 0),
            "dense-int8",
            False,
            True,
            "slatequant_grouped_projection",
        ),
        (
            (16, 7, 32),
            (8, 0),
            "dense-int8",
            False,
            True,
            "slatequant_grouped_projection",
        ),
        (
            (17, 35, 33),
            (8, 9),
            "dense-int8-fused-offset",
            True,
            True,
            "slatequant_mma_int8_fused_projection",
        ),
        (
            (17, 35, 33),
            (9, 0),
            "dense-int8-fused-offset",
            True,
            True,
            "slatequant_tiled_dense_fused_projection",
        ),
        (
            (17, 35, 65),
            (8, 0),
            "affine",
            False,
            True,
            "slatequant_mma_grouped_projection",
        ),
        (
            (17, 35, 65),
            (8, 0),
            "min-offset",
            True,
            True,
            "slatequant_mma_grouped_projection",
        ),
        (
            (17, 35, 65),
            (9, 0),
            "affine",
            False,
            True,
            "slatequant_affine_grouped_projection",
        ),
        (
            (17, 35, 65),
            (9, 0),
            "min-offset",
            True,
            True,
            "slatequant_tiled_dense_projection",
        ),
        (
            (17, 35, 65),
            (8, 0),
            "sparse",
            True,
            True,
            "slatequant_mma_sparse_projection",
        ),
        (
            (8, 16, 64),
            (8, 0),
            "sparse-w8",
            False,
            True,
            "slatequant_mma_sparse_projection",
        ),
        (
            (8, 16, 64),
            (8, 9),
            "sparse-a8",
            False,
            True,
            "slatequant_mma_sparse_projection",
        ),
        ((7, 16, 64), (8, 0), "sparse", False, True, "slatequant_sparse_24_projection"),
        ((8, 15, 64), (8, 0), "sparse", False, True, "slatequant_sparse_24_projection"),
        ((8, 16, 63), (8, 0), "sparse", False, True, "slatequant_sparse_24_projection"),
        (
            (17, 35, 65),
            (9, 0),
            "sparse",
            True,
            True,
            "slatequant_tiled_sparse_projection",
        ),
        (
            (17, 35, 65),
            (8, 0),
            "fused",
            True,
            True,
            "slatequant_mma_fused_grouped_projection",
        ),
        (
            (17, 35, 65),
            (9, 0),
            "fused",
            True,
            True,
            "slatequant_tiled_dense_fused_projection",
        ),
        (
            (17, 35, 65),
            (8, 0),
            "sparse-fused",
            True,
            True,
            "slatequant_mma_sparse_fused_projection",
        ),
        (
            (8, 65, 64),
            (8, 9),
            "sparse-fused-offset",
            False,
            True,
            "slatequant_mma_sparse_fused_projection",
        ),
        (
            (17, 35, 65),
            (9, 0),
            "sparse-fused",
            True,
            True,
            "slatequant_tiled_sparse_fused_projection",
        ),
        (
            (7, 16, 64),
            (8, 0),
            "sparse-fused",
            False,
            True,
            "slatequant_fused_grouped_projection",
        ),
    ],
)
def test_mma_dispatch_limits_precision_layout_and_device(
    record_cuda_launches, monkeypatch, shape, capability, kind, tiled, mma, selected
):
    rows, outputs, width = shape
    dense_int8 = kind.startswith("dense-int8")
    activation_bits = 8 if dense_int8 or kind in ("a8", "sparse-a8") else 4
    bits = 8 if dense_int8 or kind in ("w8", "sparse-w8") else 4
    activation_bytes = (width * activation_bits + 7) // 8
    packed_width = (width * bits + 7) // 8
    masks = None
    if kind.startswith("sparse"):
        packed_width = ((width + 3) // 4) * (bits // 4)
        masks = torch.full((outputs, 2, (width + 7) // 8), 0x33, dtype=torch.uint8)
    codes = torch.zeros((rows, 2, activation_bytes), dtype=torch.uint8)
    weights = torch.zeros((outputs, 2, packed_width), dtype=torch.uint8)
    activation_scales = torch.ones((rows, 2))
    weight_scales = torch.ones((outputs, 2))
    min_offset = kind in (
        "min-offset",
        "sparse-fused-offset",
        "dense-int8-fused-offset",
    )
    offsets = (
        torch.full(
            (rows, 2),
            -(1 << (activation_bits - 1)) if min_offset else 3,
            dtype=torch.int32,
        )
        if kind == "affine" or min_offset
        else None
    )
    minimums = torch.full((rows, 2), 4.25) if min_offset else None
    bias = torch.ones(outputs) if "fused" in kind else None
    capability_queries = []

    def get_capability(index):
        capability_queries.append(index)
        return capability

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_capability)
    result = cuda_backend.grouped_projection(
        codes,
        activation_scales,
        weights,
        weight_scales,
        bits,
        activation_bits=activation_bits,
        activation_width=width,
        masks=masks,
        zero_points=offsets,
        minimums=minimums,
        bias=bias,
        tiled=tiled,
        mma=mma,
    )
    ((name, grid, block, args),) = record_cuda_launches
    assert name == selected and block == (128,)
    assert result.shape == (rows, outputs)
    if not mma:
        assert not capability_queries
    if name.startswith("slatequant_mma_"):
        assert capability_queries == [0]
        expected_blocks = 2 if outputs == 65 else 1 if rows in (8, 16) else 3
        assert grid == (expected_blocks,)
        buffers = (codes, activation_scales, weights, weight_scales, result)
        assert [view.data.ptr for view in args[:5]] == [t.data_ptr() for t in buffers]
        if bias is not None:
            assert result.dtype == torch.float32
            pointers = (masks, offsets, minimums, None, None, None, bias)
            dimensions = (
                rows,
                outputs,
                2,
                width,
                packed_width,
                bits,
                activation_bits,
                0,
                0,
                0,
            )
        else:
            assert result.dtype == torch.float64
            pointers = (
                (masks, offsets, minimums) if masks is not None else (offsets, minimums)
            )
            dimensions = (rows, outputs, 2, width, packed_width, bits, activation_bits)
        for pointer, metadata in zip(
            args[5 : 5 + len(pointers)], pointers, strict=True
        ):
            if metadata is None:
                assert isinstance(pointer, np.uint64) and pointer == 0
            else:
                assert pointer.data.ptr == metadata.data_ptr()
        assert args[5 + len(pointers) :] == dimensions


@pytest.mark.parametrize("invalid", ["weight width", "mask width", "mask dtype"])
def test_sparse_mma_rejects_invalid_payload_before_launch(
    record_cuda_launches, invalid
):
    masks = torch.zeros((16, 1, 7 if invalid == "mask width" else 8), dtype=torch.uint8)
    if invalid == "mask dtype":
        masks = masks.to(torch.int8)
    activations = torch.zeros((8, 1, 32), dtype=torch.uint8)
    weights = torch.zeros(
        (16, 1, 15 if invalid == "weight width" else 16), dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="matching packed weights and masks"):
        cuda_backend.grouped_projection(
            activations,
            torch.ones(8, 1),
            weights,
            torch.ones(16, 1),
            4,
            activation_bits=4,
            activation_width=64,
            masks=masks,
            mma=True,
        )
    assert record_cuda_launches == []


@pytest.mark.parametrize(
    "invalid", ["weight width", "weight groups", "weight dtype", "missing shifts"]
)
def test_dense_int8_mma_rejects_invalid_payload_before_launch(
    record_cuda_launches, invalid
):
    activations = torch.zeros((16, 2, 32), dtype=torch.int8)
    weights = torch.zeros(
        (
            8,
            1 if invalid == "weight groups" else 2,
            31 if invalid == "weight width" else 32,
        ),
        dtype=torch.int8 if invalid == "weight dtype" else torch.uint8,
    )
    minimums = torch.ones(16, 2) if invalid == "missing shifts" else None
    message = (
        "require signed shifts"
        if minimums is not None
        else "matching packed weight groups"
    )
    with pytest.raises(ValueError, match=message):
        cuda_backend.grouped_projection(
            activations,
            torch.ones(16, 2),
            weights,
            torch.ones(8, 2),
            8,
            mma=True,
            minimums=minimums,
        )
    assert record_cuda_launches == []


def test_tiled_grid_covers_partial_tiles_and_caps_large_grid():
    assert cuda_backend._tiled_blocks(4, 32) == 1
    assert cuda_backend._tiled_blocks(5, 33) == 4
    assert cuda_backend._tiled_blocks(65_537, 4097) == 65_535


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_native_quantization_launch_packs_raw_strided_rows(monkeypatch, bits, mode):
    rows = torch.arange(154, dtype=torch.float32).reshape(7, 22)[:, 1::2]
    commands = []

    def kernel(name, *, source_name):
        assert name == f"slatequant_quantize_{mode}"
        assert source_name == "_quantize_activations.cu"
        return "CuPy", "quantizer"

    def launch(cupy, entry, device, index, blocks, arrays, dimensions):
        assert (cupy, entry, device, index, blocks) == (
            "CuPy",
            "quantizer",
            rows.device,
            0,
            6,
        )
        commands.append((arrays, dimensions))

    monkeypatch.setattr(cuda_backend, "require_cuda_device", lambda _: 0)
    monkeypatch.setattr(cuda_backend, "_cuda_kernel", kernel)
    monkeypatch.setattr(cuda_backend, "_launch", launch)
    codes, scales, zeros, minimums = cuda_backend.quantize_activations(
        rows, 5, 3, bits, mode
    )
    assert codes.shape == (7, 3, 3 if bits == 4 else 5)
    assert codes.dtype == (torch.uint8 if bits == 4 else torch.int8)
    assert scales.shape == (7, 3) and scales.dtype == torch.float32
    assert minimums is None
    if mode == "affine":
        assert zeros.shape == scales.shape and zeros.dtype == torch.int32
    else:
        assert zeros is None
    (((source, destination, steps, offsets), dimensions),) = commands
    assert source.data_ptr() == rows.data_ptr()
    assert destination is codes and steps is scales and offsets is zeros
    assert dimensions == (7, 11, 3, *rows.stride(), 5, bits)


def test_native_quantization_empty_and_bad_groups_skip_launch(monkeypatch):
    def reject_launch(*args, **kwargs):
        pytest.fail("native quantization launched for an empty or invalid input")

    monkeypatch.setattr(cuda_backend, "require_cuda_device", reject_launch)
    codes, scales, zeros, minimums = cuda_backend.quantize_activations(
        torch.empty(0, 9), 5, 2, 4, "affine"
    )
    assert codes.shape == (0, 2, 3)
    assert scales.shape == zeros.shape == (0, 2) and minimums is None
    with pytest.raises(ValueError, match="matching FP32 group geometry"):
        cuda_backend.quantize_activations(torch.zeros(3, 9), 5, 1, 4, "affine")


@pytest.mark.parametrize("precision,invalid", [("float16", False), ("bfloat16", True)])
def test_min_offset_quantization_abi_and_status(monkeypatch, precision, invalid):
    rows = torch.arange(54, dtype=torch.float32).reshape(3, 18)[:, ::2]
    included = (torch.arange(18) % 3 == 1)[1::2]
    calls = []

    def kernel(name, *, source_name):
        assert (source_name, name) == (
            "_quantize_activations.cu",
            "slatequant_quantize_min_offset",
        )
        return "CuPy", "quantizer"

    def launch(cupy, entry, device, index, blocks, arrays, dimensions):
        assert (cupy, entry, device, index, blocks) == (
            "CuPy",
            "quantizer",
            rows.device,
            0,
            2,
        )
        assert dimensions == (
            3,
            9,
            2,
            *rows.stride(),
            5,
            4,
            int(precision == "bfloat16"),
        )
        source, codes, scales, zeros, mask, minimums, status = arrays
        assert source.data_ptr() == rows.data_ptr()
        assert mask.is_contiguous() and torch.equal(mask, included)
        assert status.ndim == 0 and status.dtype == torch.int32 and status.item() == 0
        status.fill_(int(invalid))
        calls.append((codes, scales, zeros, minimums))

    monkeypatch.setattr(cuda_backend, "require_cuda_device", lambda _: 0)
    monkeypatch.setattr(cuda_backend, "_cuda_kernel", kernel)
    monkeypatch.setattr(cuda_backend, "_launch", launch)

    def quantize():
        return cuda_backend.quantize_activations(
            rows, 5, 2, 4, "min-offset", included=included, activation_dtype=precision
        )

    if invalid:
        with pytest.raises(ValueError, match=f"must stay finite in {precision}"):
            quantize()
    else:
        actual = quantize()
        assert all(
            buffer is expected
            for buffer, expected in zip(actual, calls[0], strict=True)
        )
    ((codes, scales, zeros, minimums),) = calls
    assert codes.shape == (3, 2, 3) and codes.dtype == torch.uint8
    assert scales.shape == zeros.shape == minimums.shape == (3, 2)
    assert scales.dtype == minimums.dtype == torch.float32
    assert zeros.dtype == torch.int32


def test_min_offset_empty_and_invalid_precision_or_mask_skip_launch(monkeypatch):
    def reject_launch(*args, **kwargs):
        pytest.fail("native quantization launched for empty or invalid inputs")

    monkeypatch.setattr(cuda_backend, "require_cuda_device", reject_launch)
    codes, scales, zeros, minimums = cuda_backend.quantize_activations(
        torch.empty(0, 9), 5, 2, 8, "min-offset", activation_dtype="bfloat16"
    )
    assert codes.shape == (0, 2, 5) and codes.dtype == torch.int8
    assert scales.shape == zeros.shape == minimums.shape == (0, 2)
    with pytest.raises(ValueError, match="requires float16 or bfloat16"):
        cuda_backend.quantize_activations(torch.zeros(3, 9), 5, 2, 8, "min-offset")
    with pytest.raises(ValueError, match="one boolean mask value per input"):
        cuda_backend.quantize_activations(
            torch.zeros(3, 9),
            5,
            2,
            8,
            "min-offset",
            included=torch.ones(8, dtype=torch.bool),
            activation_dtype="float16",
        )


def test_native_quantization_preserves_cpu_and_routes_min_offset_only_when_requested(
    monkeypatch,
):
    from slatequant import projection as projection_module

    def reject_native(*args, **kwargs):
        pytest.fail("native quantization selected for an unsupported path")

    monkeypatch.setattr(projection_module, "_cuda_quantize_activations", reject_native)
    layer = PackedProjection.from_weight(torch.ones(3, 5), activation_mode="affine")
    values = torch.arange(10, dtype=torch.float32).reshape(2, 5)
    torch.testing.assert_close(
        layer(values, cuda_quantize=True), layer(values), rtol=0, atol=0
    )
    with pytest.raises(TypeError, match="cuda_quantize must be a boolean"):
        layer.prepare_activations(values, cuda_quantize=1)
    with pytest.raises(TypeError, match="cuda_quantize must be a boolean"):
        layer(values, cuda_quantize=1)

    marker = tuple(torch.zeros(1) for _ in range(4))
    monkeypatch.setattr(
        projection_module, "_grouped_activation_codes", lambda *args: marker
    )
    fake_cuda_rows = SimpleNamespace(device=torch.device("cuda:0"))
    min_offset = ProjectionShape(
        5, 3, 8, 5, activation_mode="min-offset", activation_dtype="bfloat16"
    )
    actual = projection_module._packed_activation_groups(
        fake_cuda_rows, min_offset, None
    )
    assert all(
        buffer is expected for buffer, expected in zip(actual, marker, strict=True)
    )
    included = object()

    def native(rows, width, groups, bits, mode, **kwargs):
        assert (rows, width, groups, bits, mode) == (
            fake_cuda_rows,
            5,
            1,
            8,
            "min-offset",
        )
        assert kwargs == {"included": included, "activation_dtype": "bfloat16"}
        return marker

    monkeypatch.setattr(projection_module, "_cuda_quantize_activations", native)
    assert (
        projection_module._packed_activation_groups(
            fake_cuda_rows, min_offset, included, cuda_quantize=True
        )
        is marker
    )


def test_mma_grid_counts_warps_and_caps_the_number_of_blocks():
    assert cuda_backend._mma_blocks(16, 32) == 1
    assert cuda_backend._mma_blocks(17, 33) == 3
    assert cuda_backend._mma_blocks(65_537, 4097) == 65_535


def test_fused_epilogue_request_on_cpu_uses_the_existing_projection():
    layer = PackedProjection.from_weight(
        torch.tensor([[7.0, -6.0, 4.0, 2.0]]),
        bias=torch.tensor([0.25]),
        residual_columns=(1, 3),
        activation_mode="min-offset",
    )
    rows = torch.tensor([[10.0, 70000.0, 12.5, 10.0]])
    torch.testing.assert_close(
        layer(rows, fuse_cuda_epilogue=True), layer(rows), rtol=0, atol=0
    )
    with pytest.raises(TypeError, match="must be a boolean"):
        layer(rows, fuse_cuda_epilogue="true")
    torch.testing.assert_close(
        layer(rows, cuda_tiled=True), layer(rows), rtol=0, atol=0
    )
    with pytest.raises(TypeError, match="cuda_tiled must be a boolean"):
        layer(rows, cuda_tiled="true")
    torch.testing.assert_close(layer(rows, cuda_mma=True), layer(rows), rtol=0, atol=0)
    with pytest.raises(TypeError, match="cuda_mma must be a boolean"):
        layer(rows, cuda_mma="true")


@pytest.fixture(scope="module")
def cuda_device():
    reason = None
    if torch.version.cuda is None or not torch.cuda.is_available():
        reason = "A CUDA build of PyTorch and an available NVIDIA GPU are required"
    elif torch.cuda.get_device_capability(0) < (6, 1):
        reason = "The device needs compute capability 6.1 or newer"
    elif find_spec("cupy") is None:
        reason = "Install SlateQuant with the matching CuPy CUDA extra"
    if reason is not None:
        if os.environ.get("SLATEQUANT_REQUIRE_CUDA") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
    return torch.device("cuda:0")


def _launch_min_offset_entry(rows, geometry, included):
    device = rows.device
    shape = (rows.shape[0], geometry.groups)
    width, bits = geometry.stored_width, geometry.activation_bits
    codes = torch.empty(
        (*shape, (width * bits + 7) // 8),
        dtype=torch.uint8 if bits == 4 else torch.int8,
        device=device,
    )
    scales = torch.empty(shape, dtype=torch.float32, device=device)
    zeros = torch.empty(shape, dtype=torch.int32, device=device)
    minimums = torch.empty_like(scales)
    invalid = torch.zeros((), dtype=torch.int32, device=device)
    cupy, kernel = cuda_backend._cuda_kernel(
        "slatequant_quantize_min_offset", source_name="_quantize_activations.cu"
    )
    cuda_backend._launch(
        cupy,
        kernel,
        device,
        device.index,
        1,
        (rows, codes, scales, zeros, included, minimums, invalid),
        (
            np.int64(rows.shape[0]),
            np.int64(geometry.inputs),
            np.int64(geometry.groups),
            np.int64(rows.stride(0)),
            np.int64(rows.stride(1)),
            np.int32(width),
            np.int32(bits),
            np.int32(geometry.activation_dtype == "bfloat16"),
        ),
    )
    return (codes, scales, zeros, minimums), invalid


@pytest.mark.cuda
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_cuda_min_offset_native_entry_payload(cuda_device, bits, precision):
    from slatequant._packing import pack_codes

    geometry = ProjectionShape(
        11, 5, bits, 5, activation_mode="min-offset", activation_dtype=precision
    )
    limit = (1 << bits) - 1
    base = torch.tensor(
        [
            10.0,
            10.5,
            11.5,
            10.0 + limit,
            70000.0,
            -3.0,
            -2.0,
            -0.0,
            2.25,
            8.25,
            70000.0,
        ],
        device=cuda_device,
    )
    rows = torch.empty(17, 22, device=cuda_device)[:, ::2]
    rows[:] = base
    rows[::2].neg_()
    rows[0].zero_()
    included = torch.ones(11, dtype=torch.bool, device=cuda_device)
    included[[4, 10]] = False

    native, invalid = _launch_min_offset_entry(rows, geometry, included)
    codes, *metadata = _grouped_activation_codes(rows, geometry, included)
    expected = (pack_codes(codes, 4) if bits == 4 else codes, *metadata)
    assert invalid.item() == 0
    for left, right in zip(native, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_cuda_min_offset_native_entry_sets_overflow_status(cuda_device, precision):
    geometry = ProjectionShape(
        3, 5, 4, 3, activation_mode="min-offset", activation_dtype=precision
    )
    maximum = 65504.0 if precision == "float16" else 3.3895313892515355e38
    rows = torch.tensor([[-maximum, maximum, 0.0]], device=cuda_device)
    _, invalid = _launch_min_offset_entry(rows, geometry, None)
    assert invalid.item() == 1


@pytest.mark.cuda
@pytest.mark.parametrize(
    "bits,precision,sparsity,width",
    [(4, "float16", "dense", 65), (8, "bfloat16", "2:4", 64)],
)
def test_cuda_min_offset_native_raw_prepared_and_shared(
    cuda_device, bits, precision, sparsity, width
):
    from slatequant import run_projections

    generator = torch.Generator().manual_seed(7202)
    options = {
        "bits": bits,
        "group_size": width,
        "activation_mode": "min-offset",
        "activation_dtype": precision,
        "sparsity": sparsity,
        "residual_columns": (3, 128, 129, 130),
    }
    layers = {
        name: PackedProjection.from_weight(
            torch.randn(outputs, 131, generator=generator),
            bias=torch.randn(outputs, generator=generator),
            **options,
        ).to(cuda_device)
        for name, outputs in (("key", 19), ("value", 7))
    }
    values = torch.randn(17, 262, generator=generator).to(cuda_device)[:, ::2]
    values[:, 3] = 70000
    values[:, 128:] = -70000
    values[0].zero_()
    first = layers["key"]
    launch = {"fuse_cuda_epilogue": True, "cuda_tiled": True, "cuda_mma": True}
    reference = first.prepare_activations(values)
    prepared = first.prepare_activations(values, cuda_quantize=True)
    for actual, expected in zip(prepared._groups, reference._groups, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    shared = run_projections(layers, values, cuda_quantize=True, **launch)
    for name, layer in layers.items():
        expected = layer(reference, **launch)
        torch.testing.assert_close(shared[name], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            layer(values, cuda_quantize=True, **launch), expected, rtol=0, atol=0
        )
        torch.testing.assert_close(layer(prepared, **launch), expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("mode", ["symmetric", "affine"])
def test_cuda_quantization_matches_torch_for_raw_and_prepared_projections(
    cuda_device, bits, mode
):
    generator = torch.Generator().manual_seed(68973)
    layer = PackedProjection.from_weight(
        torch.randn(19, 131, generator=generator),
        bits=bits,
        activation_bits=bits,
        activation_mode=mode,
        group_size=65,
        residual_columns=(3, 129),
    ).to(cuda_device)
    source = torch.randn(17, 262, generator=generator).to(cuda_device)
    inputs = source[:, ::2]
    inputs[0].zero_()
    inputs[1] *= 2.0**-128
    inputs[2, 0] = torch.finfo(torch.float32).max
    inputs[2, 1] = -torch.finfo(torch.float32).max
    inputs[3] += 3.0
    baseline = layer.prepare_activations(inputs)
    prepared = layer.prepare_activations(inputs, cuda_quantize=True)
    for native, torch_buffer in zip(prepared._groups, baseline._groups, strict=True):
        if torch_buffer is None:
            assert native is None
        else:
            torch.testing.assert_close(native, torch_buffer, rtol=0, atol=0)
    expected = layer(baseline, fuse_cuda_epilogue=True)
    direct = layer(inputs, cuda_quantize=True, fuse_cuda_epilogue=True)
    replay = layer(prepared, fuse_cuda_epilogue=True)
    torch.testing.assert_close(direct, expected, rtol=0, atol=0)
    torch.testing.assert_close(replay, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("row_shape", "outputs", "features", "group_size", "mode", "precision", "bits"),
    [
        ((16,), 8, 128, 64, "symmetric", None, 4),
        ((2, 9), 35, 195, 129, "symmetric", None, 4),
        ((17,), 11, 179, 67, "affine", None, 4),
        ((2, 9), 35, 195, 129, "min-offset", "float16", 4),
        ((2, 9), 35, 195, 129, "min-offset", "bfloat16", 4),
        ((16,), 8, 61, 32, "symmetric", None, 8),
        ((17,), 11, 69, 33, "affine", None, 8),
        ((2, 9), 35, 195, 65, "min-offset", "float16", 8),
        ((2, 9), 35, 195, 65, "min-offset", "bfloat16", 8),
    ],
)
def test_cuda_mma_matches_warp_for_raw_prepared_and_partial_tiles(
    cuda_device,
    monkeypatch,
    row_shape,
    outputs,
    features,
    group_size,
    mode,
    precision,
    bits,
):
    if torch.cuda.get_device_capability(cuda_device)[0] != 8:
        pytest.skip("Dense integer MMA tests require CUDA compute capability 8.x")
    generator = torch.Generator().manual_seed(4180)
    weight = torch.randn(outputs, features, generator=generator)
    cpu_inputs = torch.randn(*row_shape, features * 2, generator=generator)[..., ::2]
    if mode != "symmetric":
        # Shift most rows and force both quantized extrema in the first row.
        cpu_inputs.add_(5.0)
        cpu_inputs[0, ..., 5] = -125.0
        cpu_inputs[0, ..., 15] = 121.0
    residuals = (3, features - 1)
    if row_shape == (16,):
        residuals = ()
    elif precision == "bfloat16":
        residuals = tuple(range(20, 57))
    layer = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=group_size,
        activation_bits=bits,
        activation_mode=mode,
        activation_dtype=precision,
        residual_columns=residuals,
        bias=torch.randn(outputs, generator=generator) if mode != "affine" else None,
    )
    expected = layer(cpu_inputs)
    layer.to(cuda_device)
    inputs = cpu_inputs.to(cuda_device)
    baseline = layer(inputs)
    baseline_fused = layer(inputs, fuse_cuda_epilogue=True)
    prepared = layer.prepare_activations(inputs)
    names = []
    load_kernel = cuda_backend._cuda_kernel

    def record(name):
        names.append(name)
        return load_kernel(name)

    monkeypatch.setattr(cuda_backend, "_cuda_kernel", record)
    result = layer(inputs, cuda_mma=True, cuda_tiled=True)
    reused = layer(prepared, cuda_mma=True)
    fused = layer(inputs, cuda_mma=True, cuda_tiled=True, fuse_cuda_epilogue=True)
    reused_fused = layer(prepared, cuda_mma=True, fuse_cuda_epilogue=True)
    grouped = (
        "slatequant_mma_int8_grouped_projection"
        if bits == 8
        else "slatequant_mma_grouped_projection"
    )
    fused_kernel = (
        "slatequant_mma_int8_fused_projection"
        if bits == 8
        else "slatequant_mma_fused_grouped_projection"
    )
    assert names == [grouped, grouped, fused_kernel, fused_kernel]
    torch.testing.assert_close(result, baseline, rtol=0, atol=0)
    torch.testing.assert_close(reused, baseline, rtol=0, atol=0)
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(fused, baseline_fused, rtol=0, atol=0)
    torch.testing.assert_close(reused_fused, baseline_fused, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bits", "activation_bits", "mode", "paired"),
    [
        (4, 4, "symmetric", True),
        (4, 4, "affine", False),
        (4, 4, "min-offset", True),
        (8, 8, "min-offset", False),
        (8, 4, "affine", False),
        (4, 8, "affine", False),
    ],
)
def test_cuda_sparse_mma_matches_packed_warp_inference(
    cuda_device, monkeypatch, bits, activation_bits, mode, paired
):
    if torch.cuda.get_device_capability(cuda_device)[0] != 8:
        pytest.skip("Sparse warp MMA tests require CUDA compute capability 8.x")
    generator = torch.Generator().manual_seed(4167)
    weights = torch.randn(18, 133, generator=generator)
    if paired:
        weights[:, 2::4] = 0
        weights[:, 3::4] = 0
    else:
        weights[0, :4] = torch.tensor([4.0, 0.0, -4.0, 0.0])
    inputs = torch.randn(11, 133, generator=generator) + 3
    inputs[0, 2] = -121
    inputs[0, 3] = 124
    if paired:
        residual_columns = () if mode == "symmetric" else (0, 1, 131)
    elif mode == "min-offset":
        residual_columns = tuple(range(128))
    else:
        residual_columns = (9, 77, 132)
    layer = PackedProjection.from_weight(
        weights,
        group_size=68,
        bits=bits,
        activation_bits=activation_bits,
        activation_mode=mode,
        sparsity="2:4",
        residual_columns=residual_columns,
        bias=torch.randn(18, generator=generator) if mode != "affine" else None,
    )
    expected = layer(inputs)
    layer.to(cuda_device)
    inputs = inputs.to(cuda_device)
    baseline = layer(inputs)
    baseline_fused = layer(inputs, fuse_cuda_epilogue=True)
    prepared = layer.prepare_activations(inputs)
    kernels = []
    load = cuda_backend._cuda_kernel

    def record(name):
        kernels.append(name)
        return load(name)

    monkeypatch.setattr(cuda_backend, "_cuda_kernel", record)
    actual = layer(inputs, cuda_mma=True, cuda_tiled=True)
    replayed = layer(prepared, cuda_mma=True)
    actual_fused = layer(
        inputs, cuda_mma=True, cuda_tiled=True, fuse_cuda_epilogue=True
    )
    replayed_fused = layer(prepared, cuda_mma=True, fuse_cuda_epilogue=True)
    assert (
        kernels
        == ["slatequant_mma_sparse_projection"] * 2
        + ["slatequant_mma_sparse_fused_projection"] * 2
    )
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    torch.testing.assert_close(replayed, baseline, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(actual_fused, baseline_fused, rtol=0, atol=0)
    torch.testing.assert_close(replayed_fused, baseline_fused, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("mode", "activation_bits", "weight_bits", "precision"),
    [
        ("symmetric", 4, 8, None),
        ("affine", 8, 4, None),
        ("min-offset", 4, 4, "bfloat16"),
        ("min-offset", 8, 8, "float16"),
    ],
)
def test_cuda_tiled_projection_matches_odd_width_warp_and_cpu(
    cuda_device, monkeypatch, mode, activation_bits, weight_bits, precision
):
    generator = torch.Generator().manual_seed(9281)
    weight = torch.randn(35, 129, generator=generator)
    inputs = torch.randn(2, 3, 258, generator=generator)[..., ::2] + 4.0
    inputs[0, 0].neg_()
    layer = PackedProjection.from_weight(
        weight,
        bits=weight_bits,
        group_size=65,
        activation_bits=activation_bits,
        activation_mode=mode,
        activation_dtype=precision,
        residual_columns=(3, 128),
        bias=torch.randn(35, generator=generator),
    )
    expected = layer(inputs)
    names = []
    load_kernel = cuda_backend._cuda_kernel

    def record(name):
        names.append(name)
        return load_kernel(name)

    monkeypatch.setattr(cuda_backend, "_cuda_kernel", record)
    layer.to(cuda_device)
    inputs = inputs.to(cuda_device)
    baseline = layer(inputs)
    actual = layer(inputs, cuda_tiled=True)
    prepared = layer.prepare_activations(inputs)
    reused = layer(prepared, cuda_tiled=True)
    baseline_fused = layer(inputs, fuse_cuda_epilogue=True)
    tiled_fused = layer(prepared, cuda_tiled=True, fuse_cuda_epilogue=True)
    assert names[0] != "slatequant_tiled_dense_projection"
    assert names[1:] == [
        "slatequant_tiled_dense_projection",
        "slatequant_tiled_dense_projection",
        "slatequant_fused_grouped_projection",
        "slatequant_tiled_dense_fused_projection",
    ]
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    torch.testing.assert_close(reused, baseline, rtol=0, atol=0)
    torch.testing.assert_close(tiled_fused, baseline_fused, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("mode", "activation_bits", "weight_bits", "precision"),
    [
        ("affine", 4, 8, None),
        ("symmetric", 8, 4, None),
        ("min-offset", 4, 4, "bfloat16"),
    ],
)
def test_cuda_tiled_sparse_fusion_matches_odd_block_warp_paths(
    cuda_device, monkeypatch, mode, activation_bits, weight_bits, precision
):
    generator = torch.Generator().manual_seed(217)
    weight = torch.randn(35, 67, generator=generator)
    inputs = torch.randn(2, 3, 134, generator=generator)[..., ::2] + 7.0
    inputs[0, 0].neg_()
    layer = PackedProjection.from_weight(
        weight,
        bits=weight_bits,
        group_size=36,
        sparsity="2:4",
        activation_bits=activation_bits,
        activation_mode=mode,
        activation_dtype=precision,
        residual_columns=(0, 16, 33, 66),
        bias=torch.randn(35, generator=generator),
    ).to(cuda_device)
    inputs = inputs.to(cuda_device)
    prepared = layer.prepare_activations(inputs)
    names = []
    load_kernel = cuda_backend._cuda_kernel

    def record(name):
        names.append(name)
        return load_kernel(name)

    monkeypatch.setattr(cuda_backend, "_cuda_kernel", record)
    plain = layer(inputs)
    fused = layer(inputs, fuse_cuda_epilogue=True)
    tiled = layer(inputs, cuda_tiled=True)
    tiled_indexed = layer(inputs, cuda_tiled=True, fuse_cuda_epilogue=True)
    tiled_gathered = layer(prepared, cuda_tiled=True, fuse_cuda_epilogue=True)
    assert names[-3:] == [
        "slatequant_tiled_sparse_projection",
        "slatequant_tiled_sparse_fused_projection",
        "slatequant_tiled_sparse_fused_projection",
    ]
    torch.testing.assert_close(tiled, plain, rtol=0, atol=0)
    torch.testing.assert_close(tiled_indexed, fused, rtol=0, atol=0)
    torch.testing.assert_close(tiled_gathered, fused, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bits", "inputs", "group_size"), [(4, 5, 3), (4, 131, 129), (8, 257, 129)]
)
def test_cuda_packed_projection_matches_cpu_with_partial_groups_and_residual(
    cuda_device, bits, inputs, group_size
):
    generator = torch.Generator().manual_seed(1729)
    weight = torch.randn(7, inputs, generator=generator)
    bias = torch.randn(7, generator=generator)
    activations = torch.randn(2, 3, inputs * 2, generator=generator)[..., ::2]
    activations[0, 0].zero_()
    projection = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=group_size,
        residual_columns=(0, inputs - 1),
        bias=bias,
    )
    expected = projection(activations)
    dequantized = projection.dequantized_weight()
    projection.to(cuda_device)
    gpu_input = torch.empty((2, 3, inputs * 2), device=cuda_device)[..., ::2]
    gpu_input.copy_(activations)
    output = projection(gpu_input)

    assert output.device == cuda_device
    assert output.dtype == torch.float32
    assert projection.codes.dtype == torch.uint8
    torch.testing.assert_close(output.cpu(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(projection.dequantized_weight().cpu(), dequantized)
    assert projection(torch.empty(0, inputs, device=cuda_device)).shape == (0, 7)
    with pytest.raises(
        ValueError, match="Activations must be a materialized dense cuda"
    ):
        projection(activations)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("activation_mode", "value"), [("symmetric", 127.0), ("affine", 255.0)]
)
def test_cuda_dot_stays_exact_at_the_maximum_group_size(
    cuda_device, activation_mode, value
):
    width = 131_072
    projection = PackedProjection.from_weight(
        torch.full((1, width), -127.0),
        bits=8,
        group_size=width,
        activation_mode=activation_mode,
    )
    values = torch.full((1, width), value)
    expected = projection(values)

    torch.testing.assert_close(
        projection.to(cuda_device)(values.to(cuda_device)).cpu(),
        expected,
        atol=0,
        rtol=0,
    )
    assert expected.item() == float(
        torch.tensor(-width * 127 * value, dtype=torch.float32)
    )


@pytest.mark.cuda
def test_cuda_checks_mutated_residual_indices_before_indexing(cuda_device):
    projection = PackedProjection.from_weight(
        torch.ones(1, 3), residual_columns=(1,)
    ).to(cuda_device)
    projection.residual_columns.fill_(3)
    with pytest.raises(ValueError, match="sorted unique input indices"):
        projection(torch.ones(1, 3, device=cuda_device))


@pytest.mark.cuda
@pytest.mark.parametrize(("bits", "inputs", "group_size"), [(4, 7, 8), (8, 17, 12)])
def test_cuda_sparse_products_agree_with_cpu_for_tail_and_residual(
    cuda_device, bits, inputs, group_size
):
    generator = torch.Generator().manual_seed(1221)
    weight = torch.randn(6, inputs, generator=generator)
    values = torch.randn(5, inputs, generator=generator)
    projection = PackedProjection.from_weight(
        weight, bits=bits, group_size=group_size, residual_columns=(1,), sparsity="2:4"
    )
    expected = projection(values)
    actual = projection.to(cuda_device)(values.to(cuda_device))

    assert actual.device == cuda_device
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.cuda
@pytest.mark.parametrize(("bits", "sparsity"), [(4, "dense"), (8, "2:4")])
def test_cuda_affine_correction_matches_cpu_with_shifts_and_padding(
    cuda_device, bits, sparsity
):
    generator = torch.Generator().manual_seed(26)
    weight = torch.randn(3, 13, generator=generator)
    values = torch.randn(5, 13, generator=generator) + 4
    values[1].neg_()
    values[2].zero_()
    projection = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=8,
        sparsity=sparsity,
        activation_mode="affine",
        residual_columns=(0, 12),
    )
    expected = projection(values)
    actual = projection.to(cuda_device)(values.to(cuda_device))
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_cuda_minimum_offset_matches_cpu_with_half_ties_and_partial_groups(
    cuda_device, bits, sparsity, precision
):
    generator = torch.Generator().manual_seed(190)
    weight = torch.randn(3, 13, generator=generator)
    limit = (1 << bits) - 1
    values = torch.tensor(
        [
            [
                10.0,
                10.5,
                11.5,
                10 + limit,
                12.0,
                13.0,
                14.0,
                15.0,
                31.0,
                30.0,
                33.0,
                30.5,
                70000.0,
            ]
        ]
    )
    values = torch.cat((values, -values, torch.zeros_like(values)))
    projection = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=8,
        sparsity=sparsity,
        activation_mode="min-offset",
        activation_dtype=precision,
        residual_columns=(7, 12),
    )
    expected = projection(values)
    actual = projection.to(cuda_device)(values.to(cuda_device))
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
@pytest.mark.parametrize(
    ("bits", "mode", "precision", "input_dtype"),
    [
        (4, "symmetric", None, torch.float32),
        (8, "affine", None, torch.float64),
        (8, "min-offset", "float16", torch.float16),
        (4, "min-offset", "bfloat16", torch.bfloat16),
    ],
)
def test_cuda_fused_epilogue_matches_group_sum_residual_and_bias(
    cuda_device, sparsity, bits, mode, precision, input_dtype
):
    generator = torch.Generator().manual_seed(170)
    weight = torch.randint(-11, 12, (5, 43), generator=generator).float() * 0.125
    bias = torch.arange(-2, 3, dtype=torch.float32) * 0.75
    xs = torch.randint(-47, 48, (2, 3, 86), generator=generator).to(input_dtype)
    xs *= 0.25
    values = xs[..., 1::2]
    projection = PackedProjection.from_weight(
        weight,
        bits=bits,
        group_size=12,
        sparsity=sparsity,
        activation_mode=mode,
        activation_dtype=precision,
        residual_columns=tuple(range(0, 43, 4)),
        bias=bias,
    )
    expected = projection(values)
    projection.to(cuda_device)
    stream = torch.cuda.Stream(device=cuda_device)
    with torch.cuda.stream(stream):
        gpu_values = xs.to(cuda_device)[..., 1::2]
        unfused = projection(gpu_values)
        actual = projection(gpu_values, fuse_cuda_epilogue=True)
    stream.synchronize()

    assert actual.dtype == torch.float32 and actual.device == cuda_device
    torch.testing.assert_close(actual, unfused, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("residual_count", "use_bias", "fused"),
    [
        (0, False, False),
        (0, True, True),
        (1, False, True),
        (128, False, True),
        (129, True, False),
    ],
)
def test_cuda_epilogue_dispatch_boundaries(
    cuda_device, monkeypatch, residual_count, use_bias, fused
):
    selected = []
    original = cuda_backend._cuda_kernel

    def capture(name):
        selected.append(name)
        return original(name)

    monkeypatch.setattr(cuda_backend, "_cuda_kernel", capture)
    width = 131
    weights = torch.arange(-width, 0, dtype=torch.float32).reshape(1, width) * 0.125
    layer = PackedProjection.from_weight(
        weights,
        bits=8,
        group_size=32,
        residual_columns=tuple(range(residual_count)),
        bias=torch.tensor([0.75]) if use_bias else None,
    ).to(cuda_device)
    values = torch.arange(width, dtype=torch.float32).reshape(1, width).to(cuda_device)
    expected = layer(values)
    selected.clear()
    actual = layer(values, fuse_cuda_epilogue=True)
    assert selected == [
        "slatequant_fused_grouped_projection"
        if fused
        else "slatequant_grouped_projection"
    ]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert layer(values[:0], fuse_cuda_epilogue=True).shape == (0, 1)


@pytest.mark.cuda
def test_cuda_bound_model_runs_on_the_current_torch_stream(cuda_device):
    first = nn.Linear(4, 4, bias=False)
    second = nn.Linear(4, 2)
    model = nn.Sequential(first, nn.ReLU(), second).eval()
    packed = {
        "0": PackedProjection.from_linear(first),
        "2": PackedProjection.from_linear(second, bits=8),
    }
    plan_projection_bindings(model, packed).apply()
    inputs = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    expected = model(inputs) + 1

    stream = torch.cuda.Stream(device=cuda_device)
    with torch.cuda.stream(stream):
        model.to(cuda_device)
        output = model(inputs.to(cuda_device)) + 1
    stream.synchronize()

    assert output.device == cuda_device
    torch.testing.assert_close(output.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["symmetric", "affine", "min-offset"])
@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
def test_cuda_a4_uses_packed_nibbles_at_odd_width(cuda_device, mode, sparsity):
    rows = torch.tensor([[1.0, -7.0, 108.0, 7.5, 8.0], [-4.0, -0.5, -105.0, 3.5, 1.0]])
    weight = torch.tensor([[7.0, -3.0, 2.0, -6.0, 1.0], [-5.0, 7.0, 3.0, 2.0, -4.0]])
    layer = PackedProjection.from_weight(
        weight,
        bits=4 if mode == "min-offset" else 8,
        group_size=8,
        sparsity=sparsity,
        activation_bits=4,
        activation_mode=mode,
        residual_columns=(2,),
        bias=torch.tensor([0.25, -0.5]),
    )
    expected = layer(rows)
    layer.to(cuda_device)
    inputs = rows.to(cuda_device)
    prepared = layer.prepare_activations(inputs)
    assert prepared.code_bytes == 6
    regular = layer(inputs)
    fused = layer(prepared, fuse_cuda_epilogue=True)
    torch.testing.assert_close(regular, fused, atol=0, rtol=0)
    torch.testing.assert_close(regular.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.cuda
def test_cuda_prepared_activations_cross_streams_and_fuse_gathered_residuals(
    cuda_device,
):
    generator = torch.Generator().manual_seed(769)
    options = {
        "group_size": 8,
        "activation_mode": "min-offset",
        "activation_dtype": "float16",
        "residual_columns": (1, 12),
    }
    dense = PackedProjection.from_weight(
        torch.randn(3, 13, generator=generator), **options
    )
    sparse = PackedProjection.from_weight(
        torch.randn(4, 13, generator=generator),
        sparsity="2:4",
        bias=torch.arange(4.0),
        **options,
    )
    rows = torch.arange(78.0).reshape(3, 26)[:, ::2] - 60
    cpu_prepared = dense.prepare_activations(rows)
    dense.to(cuda_device)
    sparse.to(cuda_device)
    with pytest.raises(ValueError, match="on the projection device"):
        dense(cpu_prepared)

    base = torch.cuda.current_stream(cuda_device)
    producer = torch.cuda.Stream(device=cuda_device)
    consumer = torch.cuda.Stream(device=cuda_device)
    gpu_rows = rows.to(cuda_device)
    expected_dense = dense(gpu_rows)
    expected_sparse = sparse(gpu_rows, fuse_cuda_epilogue=True)
    producer.wait_stream(base)
    consumer.wait_stream(base)
    with torch.cuda.stream(producer):
        prepared = dense.prepare_activations(gpu_rows)
    with torch.cuda.stream(consumer):
        actual_dense = dense(prepared)
        actual_sparse = sparse(prepared, fuse_cuda_epilogue=True)
    del prepared
    consumer.synchronize()
    torch.testing.assert_close(actual_dense, expected_dense, rtol=0, atol=0)
    torch.testing.assert_close(actual_sparse, expected_sparse, rtol=0, atol=0)


@pytest.mark.cuda
def test_cuda_evaluation_uses_cpu_workload_and_stored_bias(cuda_device):
    weight = torch.tensor([[7.0, 2.0, 4.0]])
    inputs = torch.tensor([[127.0, 10_000.0, 1.0]])
    projection = PackedProjection.from_weight(
        weight, group_size=3, residual_columns=(1,), bias=torch.ones(1)
    )
    report = evaluate_projection(
        projection.to(cuda_device), weight, inputs, workload="cuda fixture"
    )

    assert report["device"] == str(cuda_device)
    assert report["error"]["within_tolerance"]


@pytest.mark.cuda
def test_run_cli_executes_a_bundle_on_cuda(tmp_path, cuda_device):
    values = np.array([[127.0, 0.0]], dtype=np.float32)
    bundle = tmp_path / "bundle.sqpack"
    inputs = tmp_path / "inputs.npy"
    output = tmp_path / "output.npy"
    save_bundle(
        bundle,
        {"projection": PackedProjection.from_weight(torch.tensor([[7.0, -7.0]]))},
    )
    np.save(inputs, values, allow_pickle=False)

    assert (
        main(
            ["run", str(bundle), str(inputs), str(output), "--device", str(cuda_device)]
        )
        == 0
    )
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), [[889.0]])


@pytest.mark.cuda
def test_selected_cuda_path_is_scored_against_dense_outputs(cuda_device):
    generator = torch.Generator().manual_seed(284)
    weights = torch.randn((32, 127), generator=generator)
    values = torch.randn((19, 127), generator=generator)
    layer = PackedProjection.from_weight(
        weights,
        group_size=64,
        activation_mode="min-offset",
        bits=4,
        residual_columns=(2,),
    ).to(cuda_device)
    requested = dict(
        cuda_quantize=True, cuda_tiled=True, cuda_mma=True, fuse_cuda_epilogue=True
    )
    actual = torch.cat(
        [layer(batch.to(cuda_device), **requested).cpu() for batch in values.split(16)]
    )
    reference = values.double() @ weights.double().T
    error = actual.double() - reference
    report = evaluate_projection(
        layer, weights, values, workload="mixed-tiles", batch_rows=16, **requested
    )
    assert report["requested_cuda_options"] == requested
    assert report["error"]["mean_squared_error"] == pytest.approx(
        error.square().mean().item()
    )
    assert report["error"]["max_absolute_error"] == pytest.approx(
        error.abs().amax().item()
    )
