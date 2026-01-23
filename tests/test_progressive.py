from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    PackedProjection,
    calibrate_model,
    calibrate_projection,
    evaluate_calibrated_model,
    load_bundle,
    plan_projection_bindings,
    rank_residual_columns,
    save_bundle,
)
from slatequant.progressive import calibrate_model_progressively

GROUPS = (("first", "parallel"), ("head",))


class TinyProgressiveBlock(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.first = nn.Linear(8, 8)
        self.alias = self.first
        self.parallel = nn.Linear(8, 8)
        self.head = nn.Linear(8, 4)
        self.unused = nn.Identity()
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.uniform_(-0.5, 0.5, generator=generator)

    def features(self, inputs):
        return (
            self.first(inputs)
            + self.alias(input=inputs * 0.25)
            + 0.5 * self.parallel(inputs)
        ).tanh()

    def forward(self, inputs):
        return self.head(self.features(inputs))


def fixture(seed=1230):
    generator = torch.Generator().manual_seed(seed)
    model = TinyProgressiveBlock(generator)
    batches = [torch.randn(8, 8, generator=generator) for _ in range(2)]
    held_out = torch.randn(12, 8, generator=generator)
    options = {
        "first": LayerCalibrationOptions(group_size=8, activation_bits=4),
        "parallel": LayerCalibrationOptions(group_size=8, activation_bits=4),
        "head": LayerCalibrationOptions(
            group_size=8,
            activation_bits=4,
            weight_method="gptq",
            keep=1,
        ),
    }
    return model, batches, held_out, options


def test_grouped_fit_matches_independent_sequential_array_reference_and_reload(
    tmp_path,
):
    model, batches, held, options = fixture()
    model.first.eval()
    modes = [module.training for module in model.modules()]
    source = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    result = calibrate_model_progressively(model, options, GROUPS, batches, seed=73)

    first_rows = torch.cat(
        [part for batch in batches for part in (batch, batch * 0.25)]
    )
    parallel_rows = torch.cat(batches)
    fit = {"group_size": 8, "activation_bits": 4}
    first = calibrate_projection(
        model.first.weight, first_rows, bias=model.first.bias, **fit
    ).projection
    parallel = calibrate_projection(
        model.parallel.weight,
        parallel_rows,
        bias=model.parallel.bias,
        **fit,
    ).projection
    prefix_rows = (
        first(parallel_rows)
        + first(parallel_rows * 0.25)
        + 0.5 * parallel(parallel_rows)
    ).tanh()
    residual = rank_residual_columns(model.head.weight, prefix_rows, 1)
    head = calibrate_projection(
        model.head.weight,
        prefix_rows,
        bias=model.head.bias,
        weight_method="gptq",
        residual_columns=residual,
        **fit,
    ).projection
    with torch.no_grad():
        reference_rows = torch.cat([model.features(batch) for batch in batches])
    direct_delta = prefix_rows.numpy().astype(
        np.float64
    ) - reference_rows.numpy().astype(np.float64)
    for name, candidate in (("first", first), ("parallel", parallel), ("head", head)):
        selected = result.projections[name]
        torch.testing.assert_close(selected.codes, candidate.codes, atol=0, rtol=0)
        torch.testing.assert_close(selected.scales, candidate.scales, atol=0, rtol=0)
        torch.testing.assert_close(
            selected.residual_columns, candidate.residual_columns
        )

    assert [stage.group for stage in result.stages] == list(GROUPS)
    assert result.stages[0].drift["first"].observed_calls == 4
    assert result.stages[0].drift["first"].mean_squared_error == 0
    drift = result.stages[1].drift["head"]
    assert drift.paired_rows == 16 and drift.observed_calls == 2
    assert drift.mean_squared_error == pytest.approx(np.square(direct_delta).mean())
    assert drift.max_absolute_error == pytest.approx(np.abs(direct_delta).max())
    assert result.layers["first"].binding.paths == ("alias", "first")
    assert result.model.first is result.model.alias
    assert isinstance(model.first, nn.Linear) and model.alias is model.first
    assert [module.training for module in model.modules()] == modes
    for name, actual in model.state_dict().items():
        torch.testing.assert_close(actual, source[name], atol=0, rtol=0)

    archive = tmp_path / "progressive.sqpack"
    save_bundle(archive, result.projections)
    restored = deepcopy(model).eval()
    plan_projection_bindings(restored, load_bundle(archive)).apply()
    torch.testing.assert_close(restored(held), result.model(held), atol=0, rtol=0)


def test_one_group_matches_one_shot_and_drift_sensitive_two_groups_change_the_head():
    model, rows, held, options = fixture()
    flattened = ("first", "parallel", "head")
    once = calibrate_model(model, options, rows)
    equivalent = calibrate_model_progressively(model, options, [flattened], rows)
    progressive = calibrate_model_progressively(model, options, GROUPS, rows)
    assert all(
        value.mean_squared_error == 0 for value in equivalent.stages[0].drift.values()
    )
    for name, direct in once.projections.items():
        torch.testing.assert_close(direct.codes, equivalent.projections[name].codes)
        torch.testing.assert_close(direct.scales, equivalent.projections[name].scales)
    assert not torch.equal(
        once.projections["head"].codes, progressive.projections["head"].codes
    )
    shifted = held.clone()
    shifted[:, :2] += 4.0
    for name, data, improvement in (
        ("matching", held, True),
        ("shifted", shifted, False),
    ):
        baseline = evaluate_calibrated_model(
            model, once.projections, [data], workload=name
        )
        selected = evaluate_calibrated_model(
            model, progressive.projections, [data], workload=name
        )
        assert (
            selected["error"]["mean_squared_error"]
            < baseline["error"]["mean_squared_error"]
        ) == improvement


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ([("first", "parallel"), ("first", "head")], "appears more than once"),
        ([("first",), ("head",)], "include every selected layer"),
        ([("first", "bad"), ("head",)], "Unknown progressive layer"),
        ([(), ("first", "parallel", "head")], "cannot be empty"),
        (["first", ("parallel", "head")], "sequence of layer paths"),
        ([("head",), ("first", "parallel")], "execute out of order"),
    ],
)
def test_bad_partitions_and_order_are_rejected_transactionally(groups, message):
    model, rows, _, options = fixture()
    original = model.first
    with pytest.raises(ValueError, match=message):
        calibrate_model_progressively(model, options, groups, rows)
    assert model.first is original and model.training
    assert not original._forward_pre_hooks


def test_trace_checks_packed_prefix_switching_shape_and_final_roll_back():
    model, batches, _, options = fixture()
    original = model.first
    assert model.training

    def altered_shape(network, batch):
        if isinstance(network.first, PackedProjection):
            batch = batch[:1]
        return network(batch)

    with pytest.raises(ValueError, match="call trace differs.*batch 1"):
        calibrate_model_progressively(
            model, options, GROUPS, batches, forward=altered_shape
        )

    def fails_final_replay(network, batch):
        value = network(batch)
        if isinstance(network.head, PackedProjection):
            return value * float("inf")
        return value

    with pytest.raises(ValueError, match="replay produced non-finite output"):
        calibrate_model_progressively(
            model, options, GROUPS, batches, forward=fails_final_replay
        )

    def fails_forward(network, batch):
        if isinstance(network.head, PackedProjection):
            raise LookupError("failed only in final model")
        return network(batch)

    with pytest.raises(
        RuntimeError, match="Packed progressive replay forward failed"
    ) as failure:
        calibrate_model_progressively(
            model, options, GROUPS, batches, forward=fails_forward
        )
    assert isinstance(failure.value.__cause__, LookupError)
    assert model.first is model.alias is original
    assert isinstance(model.head, nn.Linear) and model.training
    assert not model.first._forward_pre_hooks and not model.head._forward_pre_hooks


def test_progressive_replays_bound_memory_and_preserve_caller_input():
    model, (batch, _), _, options = fixture()
    original = batch.clone()

    def stream():
        yield {"value": batch}
        raise AssertionError("Progressive calibration overread the configured limit")

    def forward(network, inputs):
        return network(inputs["value"].add_(0.25))

    result = calibrate_model_progressively(
        model,
        options,
        GROUPS,
        stream(),
        max_batches=1,
        max_rows=5,
        forward=forward,
    )
    assert result.batches == 1
    assert result.stages[1].drift["head"].paired_rows == 5
    assert result.stages[1].drift["head"].mean_squared_error > 0
    torch.testing.assert_close(batch, original, atol=0, rtol=0)
