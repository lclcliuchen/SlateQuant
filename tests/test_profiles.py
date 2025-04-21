"""Independent observations of per-feature CPU statistics and failure cleanup."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
import torch
from torch import nn

from quik import profile_model_inputs


class SharedStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Linear(7, 3)
        self.alias = self.left
        self.right = nn.Linear(3, 5, bias=False)

    def forward(self, inputs):
        first = self.left(inputs)
        second = self.alias(input=inputs * -0.25)
        return self.right(first + second)


@torch.no_grad()
def test_shared_profiles_match_full_logical_rows_and_linear_parameter_bytes():
    net = SharedStack()
    net.right.eval()
    modes = [module.training for module in net.modules()]
    x = torch.arange(84).reshape(4, 3, 7).transpose(0, 1).float() - 50
    y = torch.linspace(-0.1, 0.4, 14)[::2]
    assert not x.is_contiguous() and not y.is_contiguous()
    profiles = profile_model_inputs(
        net, ["left", "right"], [x, y], max_profile_bytes=120
    )
    assert [module.training for module in net.modules()] == modes
    assert all(not module._forward_pre_hooks for module in net.modules())
    left, right = profiles["left"], profiles["right"]
    assert left.binding.paths == ("alias", "left")
    assert (left.calls, left.rows, left.payload_bytes) == (4, 26, 84)
    assert (right.calls, right.rows, right.payload_bytes) == (2, 13, 36)
    rows = torch.cat([x.reshape(-1, 7), y.reshape(-1, 7)])
    left_values = torch.cat([rows, -0.25 * rows])
    right_values = torch.cat(
        [(net.left(batch) + net.left(-0.25 * batch)).reshape(-1, 3) for batch in (x, y)]
    )
    for profile, values, layer in (
        (left, left_values, net.left),
        (right, right_values, net.right),
    ):
        expected = values.numpy().astype(np.float64)
        np.testing.assert_array_equal(profile.peaks.numpy(), np.abs(expected).max(0))
        np.testing.assert_allclose(
            profile.square_sums.numpy(), np.square(expected).sum(0), rtol=1e-14
        )
        np.testing.assert_allclose(
            profile.rms.numpy(), np.sqrt(np.square(expected).mean(0)), rtol=1e-14
        )
        raw = b"".join(
            parameter.numpy().astype("<f4").tobytes()
            for parameter in layer.parameters()
        )
        assert sha256(raw).hexdigest() == profile.parameter_sha256
        profile.peaks.zero_()
        profile.square_sums.fill_(-1)
        assert profile.peaks.max() > 0 and profile.square_sums.min() >= 0


def test_profile_limit_checked_before_any_forward_or_corpus_read():
    def unreadable():
        pytest.fail("Over-budget profiles cannot consume input")
        yield

    net = SharedStack()
    with pytest.raises(ValueError, match="require 120 bytes"):
        profile_model_inputs(
            net, ["left", "right"], unreadable(), max_profile_bytes=119
        )
    with pytest.raises(ValueError, match="tied module"):
        profile_model_inputs(net, ["left", "alias"], unreadable())
    assert net.training


def test_profile_reads_only_its_prefix_and_supports_wide_numerical_range():
    def values():
        yield {"hidden": torch.tensor([[torch.finfo(torch.float32).max, 1e-42, 0.0]])}
        pytest.fail("Read past the requested batch prefix")

    model = nn.Sequential(nn.Linear(3, 1, bias=False))
    profile = profile_model_inputs(
        model, ["0"], values(), max_batches=1, forward=lambda m, row: m(row["hidden"])
    )["0"]
    assert torch.equal(profile.rms, profile.peaks.double())
    assert profile.square_sums[0] > 1e70 and profile.square_sums[1] > 0


def test_profiles_detect_a_changed_weight_and_remove_hooks_on_invalid_values():
    model = SharedStack()

    def mutate(module, batch):
        output = module(batch)
        module.left.weight.add_(1)
        return output

    with pytest.raises(ValueError, match="changed during input profiling"):
        profile_model_inputs(model, ["left"], [torch.ones(2, 7)], forward=mutate)
    with pytest.raises(RuntimeError, match="forward failed") as failure:
        profile_model_inputs(model, ["left"], [torch.full((5, 7), float("nan"))])
    assert "non-finite" in str(failure.value.__cause__)
    assert all(
        not module._forward_pre_hooks and module.training for module in model.modules()
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rows", True),
        ("calls", 0),
        ("parameter_sha256", "bad"),
        ("_square_bytes", b""),
        ("_peak_bytes", np.array([float("nan")], dtype="<f4").tobytes()),
        ("_square_bytes", np.array([0.5], dtype="<f8").tobytes()),
        ("_square_bytes", np.array([1.5], dtype="<f8").tobytes()),
    ],
)
def test_profile_values_require_consistent_geometry_and_statistics(field, value):
    profile = profile_model_inputs(
        nn.Sequential(nn.Linear(1, 1)), ["0"], [torch.ones(1)]
    )["0"]
    with pytest.raises(ValueError):
        replace(profile, **{field: value})


@pytest.mark.parametrize(
    ("layers", "settings", "error"),
    [
        ("left", {}, TypeError),
        ([], {}, ValueError),
        (["left"], {"forward": 5}, TypeError),
        (["left"], {"max_batches": False}, ValueError),
    ],
)
def test_invalid_profile_requests_never_run_callbacks(layers, settings, error):
    with pytest.raises(error):
        profile_model_inputs(SharedStack(), layers, [], **settings)
