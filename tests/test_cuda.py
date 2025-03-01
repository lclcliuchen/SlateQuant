import os
from importlib.util import find_spec

import numpy as np
import pytest
import torch
from torch import nn

from quik import (
    PackedProjection,
    ProjectionShape,
    evaluate_projection,
    plan_projection_bindings,
    save_bundle,
)
from quik.cli import main
from quik.projection import _grouped_activation_codes, _row_quantize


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
        main(["run", "missing.quik", "missing.npy", str(output), "--device", "mps"])
    assert error.value.code == 2
    assert (
        "Execution device must be cpu, cuda, or cuda:<index>" in capsys.readouterr().err
    )
    assert not output.exists()


def test_run_gives_a_clear_error_when_an_nvidia_device_is_unavailable(
    monkeypatch, capsys
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as error:
        main(["run", "missing.quik", "missing.npy", "output.npy", "--device", "cuda"])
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
                ["run", "missing.quik", "missing.npy", "output.npy", "--device", device]
            )
        assert error.value.code == 2
        assert reason in capsys.readouterr().err


@pytest.fixture(scope="module")
def cuda_device():
    reason = None
    if torch.version.cuda is None or not torch.cuda.is_available():
        reason = "A CUDA build of PyTorch and an available NVIDIA GPU are required"
    elif torch.cuda.get_device_capability(0) < (6, 1):
        reason = "The device needs compute capability 6.1 or newer"
    elif find_spec("cupy") is None:
        reason = "Install QUIK with the matching CuPy CUDA extra"
    if reason is not None:
        if os.environ.get("QUIK_REQUIRE_CUDA") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
    return torch.device("cuda:0")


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
    bundle = tmp_path / "bundle.quik"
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
