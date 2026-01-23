import errno
import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch

import slatequant.cli as cli
from slatequant import PackedProjection, calibrate_projection, load_bundle, save_bundle
from slatequant.cli import main


def test_bundle_round_trips_mixed_operators_and_keeps_integer_payload_packed(tmp_path):
    layer = PackedProjection.from_weight(
        torch.arange(80, dtype=torch.float32).reshape(5, 16),
        group_size=16,
        residual_columns=(2, 11),
        bias=torch.arange(5, dtype=torch.float32),
    )
    second = PackedProjection.from_weight(torch.ones(4, 16), bits=8, group_size=16)
    bundle = tmp_path / "model.sqpack"
    save_bundle(bundle, {"encoder.proj": layer, "head": second})

    with ZipFile(bundle) as storage:
        manifest = json.loads(storage.read("manifest.json"))
        assert manifest["schema"] == "slatequant-packed/2"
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
    correct = tmp_path / "correct.sqpack"
    corrupt = tmp_path / "wrong-size.sqpack"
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


@pytest.mark.parametrize("entry", ["manifest.json", "codes.bin", "scales.bin"])
def test_interrupted_writes_preserve_the_previous_bundle(tmp_path, monkeypatch, entry):
    layer = PackedProjection.from_weight(torch.ones(2, 3), group_size=3)
    path = tmp_path / "atomic.sqpack"
    save_bundle(path, {"linear": layer})
    original = path.read_bytes()
    write = ZipFile.writestr

    def interrupted(self, name, *args, **kwargs):
        if name.endswith(entry):
            raise OSError(errno.ENOSPC, "Bundle member write ran out of space", name)
        return write(self, name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ZipFile, "writestr", interrupted)
        with pytest.raises(OSError) as failure:
            save_bundle(path, {"updated": layer})
    assert failure.value.errno == errno.ENOSPC
    assert failure.value.filename.endswith(entry)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    assert set(load_bundle(path)) == {"linear"}
    save_bundle(path, {"updated": layer})
    assert set(load_bundle(path)) == {"updated"}


def test_old_or_unknown_bundle_schemas_are_rejected(tmp_path):
    path = tmp_path / "old.sqpack"
    with ZipFile(path, "w") as storage:
        storage.writestr(
            "manifest.json", b'{"schema":"slatequant-packed/1","projections":[]}'
        )
    with pytest.raises(ValueError, match="Unsupported SlateQuant bundle schema"):
        load_bundle(path)


def test_module_cli_packs_runs_and_inspects_a_projection(tmp_path):
    weights = tmp_path / "weight.npy"
    activations = tmp_path / "input.npy"
    bundle = tmp_path / "weights.sqpack"
    output = tmp_path / "result.npy"
    np.save(weights, np.array([[7.0, 2.0, 4.0]], dtype=np.float32))
    np.save(activations, np.array([[127.0, 10000.0, 1.0]], dtype=np.float32))

    def slatequant(*args):
        return subprocess.check_output(
            [sys.executable, "-m", "slatequant", *map(str, args)], text=True
        )

    slatequant(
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
    details = json.loads(slatequant("inspect", bundle))["projection"]
    assert details["packed_bytes"] == 2
    assert details["activation_bits"] == 8
    assert details["residual_columns"] == [1]
    slatequant("run", bundle, activations, output)
    np.testing.assert_array_equal(
        np.load(output, allow_pickle=False), np.array([[20893.0]], dtype=np.float32)
    )


def test_cli_packs_w8a4_and_reports_the_effective_width(tmp_path, capsys):
    weights = tmp_path / "weights.npy"
    inputs = tmp_path / "inputs.npy"
    bundle = tmp_path / "w8a4.sqpack"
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
    bundle = tmp_path / "fitted.sqpack"
    np.save(weights, np.array([[14.0, 1.0, 1.0]], dtype=np.float32))
    np.save(samples, np.array([[0.0, 1.0, 1.0]], dtype=np.float32))
    command = [
        sys.executable,
        "-m",
        "slatequant",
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
    bundle = tmp_path / "model.sqpack"
    output = tmp_path / "output.npy"
    np.save(weights_path, weight.numpy())
    np.save(samples_path, samples.numpy())
    command = [sys.executable, "-m", "slatequant"]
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
    bundle = tmp_path / "layers.sqpack"
    activations = tmp_path / "activations.npy"
    output = tmp_path / "outputs.npz"
    save_bundle(bundle, layers)
    np.save(activations, inputs.numpy())
    command = [
        sys.executable,
        "-m",
        "slatequant",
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
    for flag in ("--cuda-tiled", "--cuda-mma", "--cuda-quantize"):
        invalid_device = subprocess.run(
            [*command, "--name", "key", flag],
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        assert invalid_device.returncode == 2
        assert f"{flag} requires a CUDA execution device" in invalid_device.stderr
        assert output.read_bytes() == previous
    incompatible = subprocess.run(command, text=True, capture_output=True, timeout=20)
    assert incompatible.returncode == 2
    assert (
        "Projection 'other': Prepared activation layout does not match"
        in incompatible.stderr
    )
    assert output.read_bytes() == previous


@pytest.mark.parametrize(
    ("selected", "limit", "joint"),
    [
        (("key", "query/context"), 30, True),
        (("key", "query/context"), 29, False),
        (("key",), 30, False),
    ],
)
def test_run_many_routes_bounded_outputs_and_preserves_selected_order(
    tmp_path, monkeypatch, selected, limit, joint
):
    options = {
        "group_size": 8,
        "activation_bits": 4,
        "activation_mode": "affine",
        "residual_columns": (1, 7),
    }
    layers = {
        "query/context": PackedProjection.from_weight(
            torch.arange(16.0).reshape(2, 8), **options
        ),
        "key": PackedProjection.from_weight(
            torch.arange(24.0).reshape(3, 8) - 11,
            bits=8,
            sparsity="2:4",
            bias=torch.tensor([0.25, -0.5, 0.0]),
            **options,
        ),
    }
    inputs = torch.arange(48.0).reshape(2, 3, 8) - 23
    expected = [layers[name](inputs).numpy() for name in selected]
    bundle, values, target = (
        tmp_path / name for name in ("model.sqpack", "inputs.npy", "outputs.npz")
    )
    save_bundle(bundle, layers)
    np.save(values, inputs.numpy())
    joint_calls, snapshots, projection_inputs = [], [], []
    run = cli.run_projections
    prepare = PackedProjection.prepare_activations
    forward = PackedProjection.forward

    def record_joint(projections, activations, *, fuse_cuda_epilogue):
        assert fuse_cuda_epilogue
        joint_calls.append(tuple(projections))
        return run(projections, activations, fuse_cuda_epilogue=fuse_cuda_epilogue)

    def record_snapshot(layer, activations):
        snapshot = prepare(layer, activations)
        snapshots.append(snapshot)
        return snapshot

    def record_projection(layer, activations, *, fuse_cuda_epilogue):
        assert fuse_cuda_epilogue
        projection_inputs.append(activations)
        return forward(layer, activations, fuse_cuda_epilogue=fuse_cuda_epilogue)

    monkeypatch.setattr(cli, "_MAX_JOINT_OUTPUT_VALUES", limit)
    monkeypatch.setattr(cli, "run_projections", record_joint)
    monkeypatch.setattr(PackedProjection, "prepare_activations", record_snapshot)
    monkeypatch.setattr(PackedProjection, "forward", record_projection)
    args = ["run-many", str(bundle), str(values), str(target), "--fuse-cuda-epilogue"]
    for name in selected:
        args.extend(("--name", name))
    assert main(args) == 0

    if joint:
        assert joint_calls == [selected]
        assert not snapshots and not projection_inputs
    else:
        assert not joint_calls and len(snapshots) == 1
        assert len(projection_inputs) == len(selected)
        assert all(activations is snapshots[0] for activations in projection_inputs)
    with np.load(target, allow_pickle=False) as archive:
        assert archive.files == [
            "names",
            *(f"output_{i}" for i in range(len(selected))),
        ]
        assert archive["names"].tolist() == list(selected)
        for index, result in enumerate(expected):
            np.testing.assert_array_equal(archive[f"output_{index}"], result)


def test_run_many_streamed_failure_discards_an_already_written_projection(
    tmp_path, monkeypatch, capsys
):
    weights = torch.arange(16.0).reshape(2, 8)
    bundle, values, target = (
        tmp_path / name for name in ("model.sqpack", "inputs.npy", "outputs.npz")
    )
    save_bundle(
        bundle,
        {
            "query": PackedProjection.from_weight(weights, group_size=4),
            "incompatible": PackedProjection.from_weight(weights, group_size=8),
        },
    )
    np.save(values, np.arange(8, dtype=np.float32))
    np.savez(target, previous=np.array([24.0], dtype=np.float32))
    previous = target.read_bytes()
    entries = []
    open_entry = ZipFile.open

    def track_entry(archive, name, mode="r", *args, **kwargs):
        entry = open_entry(archive, name, mode, *args, **kwargs)
        if mode == "w":
            entries.append(name)
        return entry

    monkeypatch.setattr(cli, "_MAX_JOINT_OUTPUT_VALUES", 0)
    monkeypatch.setattr(ZipFile, "open", track_entry)
    with pytest.raises(SystemExit) as error:
        main(["run-many", str(bundle), str(values), str(target)])
    assert error.value.code == 2
    assert (
        "Projection 'incompatible': Prepared activation layout does not match"
        in capsys.readouterr().err
    )
    assert entries == ["names.npy", "output_0.npy"]
    assert target.read_bytes() == previous
    assert not list(tmp_path.glob(".slatequant-*"))


def test_evaluation_cli_emits_json_and_enforces_requested_tolerance(tmp_path):
    weight = torch.tensor([[7.0, 3.4]])
    weights = tmp_path / "weights.npy"
    inputs = tmp_path / "inputs.npy"
    bundle = tmp_path / "named.sqpack"
    np.save(weights, weight.numpy())
    np.save(inputs, np.array([[0.0, 1.0]], dtype=np.float32))
    save_bundle(bundle, {"attention": PackedProjection.from_weight(weight)})
    command = [
        sys.executable,
        "-m",
        "slatequant",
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


def test_benchmark_cli_uses_named_layer_and_distinct_reference_bias(tmp_path, capsys):
    weights = torch.tensor([[1.0, -2.0], [-3.0, 4.0]])
    projection = PackedProjection.from_weight(weights, bias=torch.ones(2))
    bundle = tmp_path / "layer.sqpack"
    save_bundle(bundle, {"selected": projection})
    paths = [tmp_path / f"{name}.npy" for name in ("w", "x", "b")]
    for path, data in zip(
        paths, (weights, torch.zeros(7, 2), torch.zeros(2)), strict=True
    ):
        np.save(path, data.numpy())
    command = [
        "benchmark",
        str(bundle),
        str(paths[0]),
        str(paths[1]),
        "--name",
        "selected",
        "--workload",
        "batch",
        "--repeats",
        "3",
        "--warmup",
        "0",
    ]
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["projection_name"] == "selected"
    assert result["input_rows"] == 7
    assert result["error"]["mean_squared_error"] == 0
    assert len(result["timings"]["direct"]["samples_ns"]) == 3
    assert main([*command, "--bias", str(paths[2])]) == 0
    override = json.loads(capsys.readouterr().out)
    assert override["error"]["mean_squared_error"] == 1
    with pytest.raises(SystemExit) as error:
        main([*command, "--repeats", "0"])
    assert error.value.code == 2
    assert capsys.readouterr().out == ""
