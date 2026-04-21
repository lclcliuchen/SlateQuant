"""Independent observations of per-feature CPU statistics and failure cleanup."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    LayerCalibrationOptions,
    ProfileOrigin,
    calibrate_model,
    merge_input_profiles,
    profile_model_inputs,
    rank_profile_columns,
)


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


def test_unequal_parts_match_complete_profiles_without_averaging_per_part_rms():
    model = SharedStack().eval()
    short = torch.arange(7.0)
    long = torch.full((11, 7), 37.0)
    layers = ["right", "left"]
    one = profile_model_inputs(model, layers, [short])
    two = profile_model_inputs(model, reversed(layers), [long])
    whole = profile_model_inputs(model, layers, [short, long])
    merged = merge_input_profiles(iter([one, two]), max_profile_bytes=120)
    assert merged == whole
    assert list(merged) == layers
    assert not torch.allclose(
        merged["left"].rms, (one["left"].rms + two["left"].rms) / 2
    )
    assert one["left"].rows == 2 and two["left"].rows == 22
    assert merge_input_profiles([one]) is not one
    with pytest.raises(ValueError, match="119-byte"):
        merge_input_profiles([one, two], max_profile_bytes=119)


def test_merge_rejects_incompatible_weights_aliased_bindings_and_row_overflow():
    net = SharedStack()
    rows = [torch.ones(2, 7)]
    whole = profile_model_inputs(net, ["left", "right"], rows)
    left = {"left": whole["left"]}
    with pytest.raises(ValueError, match="layer set"):
        merge_input_profiles([whole, left])
    with pytest.raises(ValueError, match="same projection"):
        merge_input_profiles([{**left, **profile_model_inputs(net, ["alias"], rows)}])
    with pytest.raises(ValueError, match="registered layer"):
        merge_input_profiles([{"inconsistent": left["left"]}])
    with torch.no_grad():
        net.left.bias[0].add_(2)
    updated = profile_model_inputs(net, ["left", "right"], rows)
    with pytest.raises(ValueError, match="part 2.*different projection.*left"):
        merge_input_profiles([whole, updated])
    huge = {"left": replace(whole["left"], rows=(1 << 63) - 1)}
    with pytest.raises(ValueError, match="positive int64"):
        merge_input_profiles([huge, left])
    with pytest.raises(ValueError, match="one part"):
        merge_input_profiles([])


@pytest.mark.parametrize(
    "changes",
    [
        {"paths": ("left", "left")},
        {"paths": ("right",)},
        {"paths": ("left", "alias")},
        {"inputs": True},
        {"outputs": 0},
        {"source_kind": "unsupported"},
        {"has_bias": 1},
    ],
)
def test_profile_checks_named_binding_metadata(changes):
    source = profile_model_inputs(SharedStack(), ["left"], [torch.zeros(7)])["left"]
    with pytest.raises(ValueError):
        replace(source, binding=replace(source.binding, **changes))


@torch.no_grad()
def test_profile_metrics_separate_rare_peaks_frequency_and_weight_influence():
    model = nn.Sequential(nn.Linear(4, 2))
    model[0].weight.copy_(torch.tensor([[1, 1, -4, 1], [1, 1, 0, 5.0]]))
    samples = torch.tensor(
        [[9.0, 5, 4, 2], [0.0, 5, 0, 2], [0.0, 5, 0, 2], [0.0, 5, 0, 2]]
    )
    profiles = profile_model_inputs(model, ["0"], [samples[:1], samples[1:]])
    for index, metric in enumerate(("peak", "rms", "weighted-peak", "weighted-rms")):
        columns = rank_profile_columns(model, profiles, fraction=0.25, metric=metric)
        assert columns == {"0": (index,)}
        choices = {"0": LayerCalibrationOptions(residual_columns=columns["0"])}
        # Fit on a distinct corpus that has none of the earlier large responses.
        fit = calibrate_model(model, choices, [torch.ones(4, 4)])
        assert fit.projections["0"].residual_columns.tolist() == [index]
    assert model.training and model[0].training
    assert rank_profile_columns(model, profiles, count=1, fraction=0.5) == {"0": (0, 1)}
    assert rank_profile_columns(model, profiles) == {"0": ()}
    assert rank_profile_columns(model, profiles, count=4) == {"0": (0, 1, 2, 3)}
    with pytest.raises(ValueError, match="weighted-rms"):
        rank_profile_columns(model, profiles, count=1, metric="invalid")
    with pytest.raises(ValueError, match="width"):
        rank_profile_columns(model, profiles, count=5)
    model[0].weight[0, 0].add_(1)
    with pytest.raises(ValueError, match="does not match"):
        rank_profile_columns(model, profiles, count=1)


def test_profile_selection_checks_aliases_and_tie_order():
    model = SharedStack()
    profiles = profile_model_inputs(model, ["left"], [torch.ones(1, 7)])
    assert rank_profile_columns(model, profiles, 3) == {"left": (0, 1, 2)}
    del model.alias
    with pytest.raises(ValueError, match="does not match"):
        rank_profile_columns(model, profiles, 1)
    assert model.training and model.left.training


def test_profile_moment_digest_compares_rows_across_different_readers():
    from struct import pack

    class TwoReaders(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Linear(5, 3)
            self.right = nn.Linear(5, 3)

        def forward(self, values):
            return self.left(values) + self.right(values)

    model = TwoReaders()
    rows = torch.arange(10.0).reshape(2, 5)
    profiles = profile_model_inputs(model, ["left", "right"], [rows])
    left, right = profiles["left"], profiles["right"]
    assert left.parameter_sha256 != right.parameter_sha256
    assert left.statistics_sha256 == right.statistics_sha256
    raw = (
        b"SQNTAP01-moments"
        + pack("<QQQ", 5, 1, 2)
        + rows.abs().amax(0).numpy().astype("<f4").tobytes()
        + rows.double().square().sum(0).numpy().astype("<f8").tobytes()
    )
    assert left.statistics_sha256 == sha256(raw).hexdigest()
    assert replace(left, calls=2).statistics_sha256 != left.statistics_sha256
    other = profile_model_inputs(model, ["left"], [rows + 1])["left"]
    assert other.statistics_sha256 != left.statistics_sha256


def test_profile_origins_prevent_adding_overlapping_rows():
    model = SharedStack().eval()
    parts = []
    for start in (0, 2, 1):
        stats = profile_model_inputs(model, ["left", "right"], [torch.ones(3, 7)])
        origin = ProfileOrigin("a" * 64, 4, ((start, start + 1),))
        parts.append(
            {name: replace(item, origin=origin) for name, item in stats.items()}
        )
    joined = merge_input_profiles(parts)
    for name, item in joined.items():
        assert item.origin == ProfileOrigin("a" * 64, 4, ((0, 3),))
        assert (
            item.statistics_sha256
            == merge_input_profiles([stats] * 3)[name].statistics_sha256
        )
    with pytest.raises(ValueError, match="overlap"):
        merge_input_profiles([*parts, parts[0]])
    for first, second in ((parts[0], stats), (stats, parts[0])):
        with pytest.raises(ValueError, match="verified and unverified"):
            merge_input_profiles([first, second])
    with pytest.raises(ValueError, match="same origin"):
        merge_input_profiles([{"left": parts[0]["left"], "right": parts[2]["right"]}])


def test_profile_counts_must_cover_their_claimed_windows():
    item = profile_model_inputs(SharedStack(), ["right"], [torch.ones(4, 7)])["right"]
    with pytest.raises(TypeError, match="ProfileOrigin"):
        replace(item, origin="fit")
    with pytest.raises(ValueError, match="counts"):
        replace(item, origin=ProfileOrigin("a" * 64, 4, ((0, 2),)))
    with pytest.raises(ValueError, match="counts"):
        replace(item, origin=ProfileOrigin("a" * 64, 3, ((2, 3),)))


def test_layer_digest_reuses_cached_value_and_tracks_weight_changes(monkeypatch):
    import slatequant.profiles as profiles

    layer = nn.Linear(4, 3)
    original = profiles._digest_tile
    calls = []

    def count(digest, tile):
        calls.append(tile.shape)
        return original(digest, tile)

    monkeypatch.setattr(profiles, "_digest_tile", count)
    first = profiles._layer_digest(layer)
    assert calls
    calls.clear()
    assert profiles._layer_digest(layer) == first
    assert not calls
    with torch.no_grad():
        layer.weight.add_(1)
    changed = profiles._layer_digest(layer)
    assert calls and changed != first
    calls.clear()
    layer.weight = nn.Parameter(layer.weight.detach().clone())
    replaced = profiles._layer_digest(layer)
    assert calls and replaced == changed
