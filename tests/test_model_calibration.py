from copy import deepcopy
from random import Random

import numpy as np
import pytest
import torch
from torch import nn

import slatequant.model_calibration as model_calibration
from slatequant import (
    PackedProjection,
    calibrate_projection,
    load_bundle,
    plan_projection_bindings,
    rank_residual_columns,
    save_bundle,
)
from slatequant.model_calibration import (
    LayerCalibrationOptions,
    calibrate_model,
    evaluate_calibrated_model,
)


class TinyAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(4, 4)
        self.value = self.shared
        self.head = nn.Linear(4, 2)
        self.skip = nn.Identity()

    def forward(self, hidden, mask):
        query = self.shared(hidden)
        value = self.value(input=hidden + 0.5)
        scores = query @ query.transpose(-2, -1) / 2
        attention = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        return {"tokens": self.head(attention @ value + self.skip(hidden))}


def test_shared_and_multiple_layers_calibrate_from_real_forwards_then_bind(tmp_path):
    rng = torch.Generator().manual_seed(79)
    model = TinyAttentionBlock()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.5, 0.5, generator=rng)
    model.shared.eval()
    start_modes = [module.training for module in model.modules()]
    hidden = torch.randn(3, 2, 4, generator=rng).transpose(0, 1)
    mask = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    batch = {"hidden": hidden, "mask": mask}
    held_out = {"hidden": torch.randn(2, 3, 4, generator=rng), "mask": mask}

    def forward(module, inputs):
        return module(**inputs)

    def calibration_batches():
        yield batch
        raise AssertionError("Read beyond the requested calibration batch limit")

    result = calibrate_model(
        model,
        {
            "shared": LayerCalibrationOptions(bits=4, group_size=4, keep=1),
            "head": LayerCalibrationOptions(
                bits=8, group_size=4, activation_mode="affine"
            ),
        },
        calibration_batches(),
        max_batches=1,
        seed=31,
        forward=forward,
    )

    assert [module.training for module in model.modules()] == start_modes
    assert not model.shared._forward_pre_hooks and not model.head._forward_pre_hooks
    assert model.shared is model.value and isinstance(model.shared, nn.Linear)
    assert result.batches == 1 and result.seed == 31
    shared = result.layers["shared"]
    assert shared.binding.paths == ("shared", "value")
    assert shared.calls == 2
    assert shared.sampled_rows == shared.observed_rows == 12
    assert result.layers["head"].sampled_rows == 6

    rows = torch.cat((hidden.reshape(-1, 4), (hidden + 0.5).reshape(-1, 4)))
    residual = rank_residual_columns(model.shared.weight, rows, 1)
    direct = calibrate_projection(
        model.shared.weight,
        rows,
        bias=model.shared.bias,
        bits=4,
        group_size=4,
        residual_columns=residual,
    )
    assert shared.residual_columns == residual
    assert shared.weight_clip == direct.weight_clip
    assert shared.mean_squared_error == direct.mean_squared_error
    torch.testing.assert_close(
        result.projections["shared"].codes, direct.projection.codes
    )

    path = tmp_path / "tiny.sqpack"
    save_bundle(path, result.projections)
    restored = load_bundle(path)
    report = evaluate_calibrated_model(
        model,
        restored,
        [held_out],
        workload="held-out tokens",
        atol=0.02,
        forward=forward,
        output=lambda out: out["tokens"],
    )
    assert [module.training for module in model.modules()] == start_modes
    assert isinstance(model.shared, nn.Linear)

    original = deepcopy(model).eval()
    candidate = deepcopy(model).eval()
    untouched = candidate.skip
    plan_projection_bindings(candidate, restored).apply()
    assert candidate.shared is candidate.value
    assert candidate.skip is untouched
    with torch.no_grad():
        expected = forward(original, held_out)["tokens"].numpy().astype(np.float64)
        actual = forward(candidate, held_out)["tokens"].numpy().astype(np.float64)
    delta = np.abs(actual - expected)
    assert report["batches"] == 1 and report["output_values"] == delta.size
    assert report["error"]["mean_squared_error"] == pytest.approx(np.mean(delta**2))
    assert report["error"]["mean_absolute_error"] == pytest.approx(np.mean(delta))
    assert report["error"]["max_absolute_error"] == pytest.approx(np.max(delta))
    assert report["error"]["violations"] == int(np.count_nonzero(delta > 0.02))


def test_sampling_is_bounded_seeded_and_independent_of_forward_batch_boundaries(
    monkeypatch,
):
    model = nn.Sequential(nn.Linear(2, 1))
    data = torch.arange(120, dtype=torch.float32).reshape(60, 2)
    options = {"0": LayerCalibrationOptions(group_size=2)}
    seen = []
    original = model_calibration.calibrate_projection
    torch_rng = torch.random.get_rng_state()

    def capture(weight, samples, **kwargs):
        seen.append(samples.clone())
        return original(weight, samples, **kwargs)

    monkeypatch.setattr(model_calibration, "calibrate_projection", capture)
    one = calibrate_model(model, options, [data], max_rows=5, seed=13)
    many = calibrate_model(
        model, options, [data[:17], data[17:43], data[43:]], max_rows=5, seed=13
    )
    calibrate_model(model, options, [data], max_rows=5, seed=82)

    rng = Random("13:0")
    expected = list(range(5))
    for index in range(5, len(data)):
        position = rng.randrange(index + 1)
        if position < len(expected):
            expected[position] = index
    torch.testing.assert_close(seen[0], data[expected])
    torch.testing.assert_close(seen[1], seen[0])
    assert not torch.equal(seen[0], seen[2])
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    assert one.layers["0"].sampled_rows == many.layers["0"].sampled_rows == 5
    assert one.layers["0"].observed_rows == many.layers["0"].observed_rows == 60
    assert one.layers["0"].calls == 1 and many.layers["0"].calls == 3


def test_failure_restores_training_flags_hooks_and_original_modules():
    model = nn.Sequential(nn.Linear(2, 1), nn.Dropout()).train()
    model[0].eval()
    options = {"0": LayerCalibrationOptions(group_size=2)}
    flags = [module.training for module in model.modules()]
    original = model[0]

    def fail_after_capture(module, batch):
        module(batch)
        raise LookupError("fixture batching failed")

    with pytest.raises(
        RuntimeError, match="Calibration forward failed at batch 1"
    ) as failure:
        calibrate_model(model, options, [torch.ones(1, 2)], forward=fail_after_capture)
    assert isinstance(failure.value.__cause__, LookupError)
    assert flags == [module.training for module in model.modules()]
    assert model[0] is original
    assert not model[0]._forward_pre_hooks

    invalid = torch.ones(1, 3)
    with pytest.raises(RuntimeError, match="Calibration forward failed") as failure:
        calibrate_model(model, options, [invalid])
    assert "trailing width 2" in str(failure.value.__cause__)
    assert not model[0]._forward_pre_hooks


@pytest.mark.parametrize("change", ["replace", "alias"])
def test_calibration_rejects_target_changes_after_capture(change):
    model = nn.Sequential(nn.Linear(2, 1))
    original = model[0]

    def changes_binding(module, data):
        module(data)
        if change == "replace":
            module[0] = nn.Linear(2, 1).eval()
        else:
            module.alternate = module[0]

    with pytest.raises(ValueError, match="changed during calibration"):
        calibrate_model(
            model,
            {"0": LayerCalibrationOptions()},
            [torch.ones(1, 2)],
            forward=changes_binding,
        )
    assert model.training and original.training
    assert not original._forward_pre_hooks


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seed": True}, "Calibration seed must be an integer"),
        ({"seed": -1}, "Calibration seed must be nonnegative"),
        ({"max_rows": 0}, "Sample capacity must be positive"),
        ({"max_batches": 0}, "Calibration batch limit must be positive"),
    ],
)
def test_calibration_rejects_invalid_bounds_and_seed(kwargs, message):
    model = nn.Sequential(nn.Linear(2, 1))
    with pytest.raises(ValueError, match=message):
        calibrate_model(model, {"0": LayerCalibrationOptions()}, [], **kwargs)


def test_calibration_requires_a_batch_and_rows_for_each_selected_module():
    model = nn.Sequential(nn.Linear(2, 1))
    model.unused = nn.Linear(2, 1)
    with pytest.raises(ValueError, match="requires at least one batch"):
        calibrate_model(model, {"0": LayerCalibrationOptions()}, [])
    with pytest.raises(ValueError, match="No calibration input rows.*unused"):
        calibrate_model(
            model,
            {"unused": LayerCalibrationOptions()},
            [torch.ones(1, 2)],
            forward=lambda module, data: module[0](data),
        )
    assert not model.unused._forward_pre_hooks


def test_model_evaluation_rejects_shape_failure_and_restores_original():
    model = nn.Sequential(nn.Linear(2, 2))
    source = model[0]
    pack = {"0": PackedProjection.from_linear(source)}
    rows = [torch.ones(2, 2)]

    def shape_changes(module, data):
        result = module(data)
        return result[..., :1] if isinstance(module[0], PackedProjection) else result

    with pytest.raises(ValueError, match="Model output shapes differ at batch 1"):
        evaluate_calibrated_model(
            model, pack, rows, workload="shape", forward=shape_changes
        )
    assert model[0] is source and model.training and source.training

    with pytest.raises(ValueError, match="no output values"):
        evaluate_calibrated_model(model, pack, [], workload="empty")


def test_model_evaluation_supplies_independent_input_copies():
    model = nn.Sequential(nn.Linear(2, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
    pack = {"0": PackedProjection.from_linear(model[0], group_size=2)}
    data = torch.zeros(2, 2)

    def modifies_inputs(module, inputs):
        return module(inputs.add_(1.0))

    report = evaluate_calibrated_model(
        model, pack, [data], workload="mutable", forward=modifies_inputs
    )
    assert data.count_nonzero().item() == 0
    assert report["error"]["within_tolerance"]


def test_collector_cleanup_when_second_layer_fails_to_register(monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    model[1].eval()
    before = [item.training for item in model.modules()]

    def fail(*args, **kwargs):
        raise RuntimeError("second layer registration failed")

    monkeypatch.setattr(model[1], "register_forward_pre_hook", fail)
    options = {key: LayerCalibrationOptions() for key in ("0", "1")}
    with pytest.raises(RuntimeError, match="registration failed"):
        calibrate_model(model, options, [torch.zeros(1, 4)])
    assert all(not layer._forward_pre_hooks for layer in model.modules())
    assert [layer.training for layer in model.modules()] == before
    assert model(torch.zeros(1, 4)).shape == (1, 2)
