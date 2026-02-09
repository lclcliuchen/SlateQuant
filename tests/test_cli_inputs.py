"""Source operands are preserved when CLI paths refer to the same file."""

import json
import os

import numpy as np
import pytest

from slatequant.cli import main


@pytest.fixture
def operands(tmp_path):
    weight, bias, samples = [tmp_path / f"{key}.npy" for key in ("w", "b", "x")]
    for path, shape in ((weight, (3, 8)), (bias, (3,)), (samples, (5, 8))):
        np.save(path, np.ones(shape, dtype=np.float32))
    return weight, bias, samples


def _reject(args, source, capsys):
    original = source.read_bytes()
    with pytest.raises(SystemExit) as error:
        main([str(arg) for arg in args])
    assert error.value.code == 2
    assert "output must differ" in capsys.readouterr().err
    assert source.read_bytes() == original


@pytest.mark.parametrize("index", [0, 1, 2])
def test_pack_protects_weights_bias_and_calibration(operands, index, capsys):
    weight, bias, samples = operands
    path = operands[index]
    _reject(
        ["pack", weight, path, "--bias", bias, "--calibration", samples], path, capsys
    )


@pytest.mark.parametrize("command", ["run", "run-many"])
@pytest.mark.parametrize("operand", ["input", "bundle"])
@pytest.mark.parametrize("link", ["direct", "symbolic", "hard"])
def test_inference_checks_paths_before_loading_or_writing(
    tmp_path, operands, command, operand, link, capsys
):
    weight, _, samples = operands
    bundle = tmp_path / "projection.sqpack"
    main(["pack", str(weight), str(bundle)])
    path = samples if operand == "input" else bundle
    output = tmp_path / "another-name"
    if link == "direct":
        output = path
    elif link == "symbolic":
        output.symlink_to(path)
    else:
        os.link(path, output)
    _reject([command, bundle, samples, output], path, capsys)
    assert path.samefile(output)


def test_existing_distinct_destination_can_be_replaced(tmp_path, operands):
    weight, _, samples = operands
    bundle, out = tmp_path / "bundle", tmp_path / "out.npy"
    bundle.write_bytes(b"previous bundle")
    out.write_bytes(b"previous output")
    main(["pack", str(weight), str(bundle)])
    main(["run", str(bundle), str(samples), str(out)])
    np.testing.assert_allclose(np.load(out), np.full((5, 3), 8.0), atol=1e-5)


@pytest.mark.parametrize(
    "flag",
    ["--cuda-tiled", "--cuda-mma", "--cuda-quantize", "--fuse-cuda-epilogue"],
)
def test_evaluation_rejects_unavailable_cuda_modes(operands, tmp_path, capsys, flag):
    weight, _, inputs = operands
    bundle = tmp_path / "layer"
    main(["pack", str(weight), str(bundle)])
    with pytest.raises(SystemExit) as error:
        main(
            [
                "evaluate",
                str(bundle),
                str(weight),
                str(inputs),
                "--workload",
                "cpu",
                flag,
            ]
        )
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "requires a CUDA" in output.err

def test_cli_reports_package_version(capsys):
    from slatequant import __version__

    with pytest.raises(SystemExit) as error:
        main(["--version"])
    assert error.value.code == 0
    assert capsys.readouterr().out.strip().endswith(__version__)


def test_evaluate_cli_adds_diagnostics_only_on_request(operands, tmp_path, capsys):
    weight, _, inputs = operands
    bundle = tmp_path / "layer"
    main(["pack", str(weight), str(bundle)])
    arguments = [
        "evaluate",
        str(bundle),
        str(weight),
        str(inputs),
        "--workload",
        "diagnostics",
    ]
    assert main(arguments) == 0
    base = json.loads(capsys.readouterr().out)
    assert "diagnostics" not in base
    assert main([*arguments, "--diagnostics"]) == 0
    report = json.loads(capsys.readouterr().out)
    diagnostics = report["diagnostics"]
    assert set(diagnostics["row_max_absolute_error_quantiles"]) == {
        "p50",
        "p90",
        "p95",
        "p99",
    }
    assert set(diagnostics["output_mean_absolute_error_quantiles"]) == {
        "p50",
        "p90",
        "p95",
        "p99",
    }
    assert diagnostics["worst_rows"]
    assert diagnostics["worst_outputs"]
    assert report["error"] == base["error"]

