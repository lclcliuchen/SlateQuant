import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from quik import PackedProjection, calibrate_projection, load_bundle, save_bundle
from quik.cli import main


def test_bundle_round_trips_mixed_operators_and_keeps_integer_payload_packed(tmp_path):
    layer = PackedProjection.from_weight(
        torch.arange(80, dtype=torch.float32).reshape(5, 16),
        group_size=16,
        residual_columns=(2, 11),
        bias=torch.arange(5, dtype=torch.float32),
    )
    second = PackedProjection.from_weight(torch.ones(4, 16), bits=8, group_size=16)
    bundle = tmp_path / "model.quik"
    save_bundle(bundle, {"encoder.proj": layer, "head": second})

    with ZipFile(bundle) as storage:
        manifest = json.loads(storage.read("manifest.json"))
        assert manifest["schema"] == "quik-packed/2"
        assert storage.getinfo("projections/0/codes.bin").file_size == 5 * 8
        assert storage.getinfo("projections/1/codes.bin").file_size == 4 * 16
        assert "projections/1/residual_weight.bin" not in storage.namelist()

    restored = load_bundle(bundle)
    inputs = torch.arange(16, dtype=torch.float32)
    torch.testing.assert_close(
        restored["encoder.proj"](inputs), layer(inputs), atol=0, rtol=0
    )
    torch.testing.assert_close(restored["head"](inputs), second(inputs), atol=0, rtol=0)


def test_corrupt_tensor_length_reports_the_payload(tmp_path):
    layer = PackedProjection.from_weight(torch.tensor([[1.0, 2.0]]), group_size=2)
    correct = tmp_path / "correct.quik"
    corrupt = tmp_path / "wrong-size.quik"
    save_bundle(correct, {"linear": layer})
    with ZipFile(correct) as source, ZipFile(corrupt, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            target.writestr(
                name, content[:-1] if name.endswith("scales.bin") else content
            )
    with pytest.raises(
        ValueError, match=r"Invalid size for packed tensor .*/scales.bin"
    ):
        load_bundle(corrupt)


def test_interrupted_writes_preserve_the_previous_bundle(tmp_path, monkeypatch):
    layer = PackedProjection.from_weight(torch.ones(2, 3), group_size=3)
    path = tmp_path / "atomic.quik"
    save_bundle(path, {"linear": layer})
    original = path.read_bytes()
    write = ZipFile.writestr

    def interrupted(self, name, *args, **kwargs):
        if name.endswith("codes.bin"):
            raise OSError("simulated write failure")
        return write(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "writestr", interrupted)
    with pytest.raises(OSError, match="simulated write failure"):
        save_bundle(path, {"updated": layer})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_old_or_unknown_bundle_schemas_are_rejected(tmp_path):
    path = tmp_path / "old.quik"
    with ZipFile(path, "w") as storage:
        storage.writestr(
            "manifest.json", b'{"schema":"quik-packed/1","projections":[]}'
        )
    with pytest.raises(ValueError, match="Unsupported QUIK bundle schema"):
        load_bundle(path)


def test_module_cli_packs_runs_and_inspects_a_projection(tmp_path):
    weights = tmp_path / "weight.npy"
    activations = tmp_path / "input.npy"
    bundle = tmp_path / "weights.quik"
    output = tmp_path / "result.npy"
    np.save(weights, np.array([[7.0, 2.0, 4.0]], dtype=np.float32))
    np.save(activations, np.array([[127.0, 10000.0, 1.0]], dtype=np.float32))

    def quik(*args):
        return subprocess.check_output(
            [sys.executable, "-m", "quik", *map(str, args)], text=True
        )

    quik(
        "pack",
        weights,
        bundle,
        "--group-size",
        3,
        "--calibration",
        activations,
        "--keep",
        1,
    )
    details = json.loads(quik("inspect", bundle))["projection"]
    assert details["packed_bytes"] == 2
    assert details["activation_bits"] == 8
    assert details["residual_columns"] == [1]
    quik("run", bundle, activations, output)
    np.testing.assert_array_equal(
        np.load(output, allow_pickle=False), np.array([[20893.0]], dtype=np.float32)
    )


def test_cli_packs_w8a4_and_reports_the_effective_width(tmp_path, capsys):
    weights = tmp_path / "weights.npy"
    inputs = tmp_path / "inputs.npy"
    bundle = tmp_path / "w8a4.quik"
    np.save(weights, np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    np.save(inputs, np.array([[2.0, 4.0, 3.0, 1.0]], dtype=np.float32))

    assert (
        main(
            [
                "pack",
                str(weights),
                str(bundle),
                "--bits",
                "8",
                "--group-size",
                "4",
                "--activation-mode",
                "affine",
                "--activation-bits",
                "4",
            ]
        )
        == 0
    )
    assert main(["inspect", str(bundle)]) == 0
    shape = json.loads(capsys.readouterr().out)["projection"]
    assert (shape["bits"], shape["activation_bits"]) == (8, 4)
    assert (
        main(
            [
                "evaluate",
                str(bundle),
                str(weights),
                str(inputs),
                "--workload",
                "a4-cli",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["projection"]["activation_bits"] == 4
    assert report["output_values"] == 1


def test_module_cli_fits_weight_scales_and_saves_the_selected_projection(tmp_path):
    weights = tmp_path / "weight.npy"
    samples = tmp_path / "samples.npy"
    bundle = tmp_path / "fitted.quik"
    np.save(weights, np.array([[14.0, 1.0, 1.0]], dtype=np.float32))
    np.save(samples, np.array([[0.0, 1.0, 1.0]], dtype=np.float32))
    command = [
        sys.executable,
        "-m",
        "quik",
        "pack",
        str(weights),
        str(bundle),
        "--fit-scales",
    ]

    missing = subprocess.run(command, capture_output=True, text=True)
    assert missing.returncode == 2
    assert "--fit-scales requires representative input rows" in missing.stderr
    assert not bundle.exists()

    subprocess.run([*command, "--calibration", str(samples)], check=True)
    restored = load_bundle(bundle)["projection"]
    torch.testing.assert_close(
        restored(torch.tensor([[0.0, 2.0, 2.0]])), torch.tensor([[4.0]])
    )


def test_module_cli_packs_gptq_and_runs_the_saved_projection(tmp_path):
    weight = torch.tensor([[7.0, 2.4, 2.4]])
    samples = torch.tensor(
        [[-3.0, 1.0, 1.0], [3.0, 1.0, 1.0], [-3.0, -1.0, -1.0], [3.0, -1.0, -1.0]]
    )
    weights_path = tmp_path / "weight.npy"
    samples_path = tmp_path / "samples.npy"
    bundle = tmp_path / "model.quik"
    output = tmp_path / "output.npy"
    np.save(weights_path, weight.numpy())
    np.save(samples_path, samples.numpy())
    command = [sys.executable, "-m", "quik"]
    subprocess.run(
        [
            *command,
            "pack",
            str(weights_path),
            str(bundle),
            "--group-size",
            "3",
            "--calibration",
            str(samples_path),
            "--weight-method",
            "gptq",
            "--gptq-block-size",
            "3",
        ],
        check=True,
        timeout=20,
    )
    subprocess.run(
        [
            *command,
            "run",
            str(bundle),
            str(samples_path),
            str(output),
            "--fuse-cuda-epilogue",
        ],
        check=True,
        timeout=20,
    )
    fitted = calibrate_projection(weight, samples, group_size=3, weight_method="gptq")
    assert fitted.weight_method == "gptq"
    np.testing.assert_array_equal(np.load(output), fitted.projection(samples).numpy())


def test_run_many_reuses_input_and_keeps_previous_output_on_incompatible_layer(
    tmp_path,
):
    weights = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    inputs = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    layers = {
        "query/context": PackedProjection.from_weight(weights, group_size=4),
        "key": PackedProjection.from_weight(weights, bits=8, group_size=4),
        "other": PackedProjection.from_weight(weights, group_size=8),
    }
    bundle = tmp_path / "layers.quik"
    activations = tmp_path / "activations.npy"
    output = tmp_path / "outputs.npz"
    save_bundle(bundle, layers)
    np.save(activations, inputs.numpy())
    command = [
        sys.executable,
        "-m",
        "quik",
        "run-many",
        *map(str, (bundle, activations, output)),
    ]
    subprocess.run(
        [*command, "--name", "query/context", "--name", "key"], check=True, timeout=20
    )
    with np.load(output, allow_pickle=False) as results:
        assert results.files == ["names", "output_0", "output_1"]
        assert results["names"].tolist() == ["query/context", "key"]
        np.testing.assert_array_equal(
            results["output_0"], layers["query/context"](inputs).numpy()
        )
        np.testing.assert_array_equal(
            results["output_1"], layers["key"](inputs).numpy()
        )
    previous = output.read_bytes()
    incompatible = subprocess.run(command, text=True, capture_output=True, timeout=20)
    assert incompatible.returncode == 2
    assert (
        "Projection 'other': Prepared activation layout does not match"
        in incompatible.stderr
    )
    assert output.read_bytes() == previous


def test_evaluation_cli_emits_json_and_enforces_requested_tolerance(tmp_path):
    weight = torch.tensor([[7.0, 3.4]])
    weights = tmp_path / "weights.npy"
    inputs = tmp_path / "inputs.npy"
    bundle = tmp_path / "named.quik"
    np.save(weights, weight.numpy())
    np.save(inputs, np.array([[0.0, 1.0]], dtype=np.float32))
    save_bundle(bundle, {"attention": PackedProjection.from_weight(weight)})
    command = [
        sys.executable,
        "-m",
        "quik",
        "evaluate",
        str(bundle),
        str(weights),
        str(inputs),
        "--workload",
        "held-out",
        "--name",
        "attention",
    ]

    failed = subprocess.run(
        [*command, "--require-within-tolerance"], capture_output=True, text=True
    )
    report = json.loads(failed.stdout)
    assert failed.returncode == 1
    assert report["projection_name"] == "attention"
    assert report["workload"] == "held-out"
    assert report["error"]["violations"] == 1

    passed = subprocess.run(
        [*command, "--atol", "0.5", "--require-within-tolerance"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(passed.stdout)["error"]["within_tolerance"] is True
