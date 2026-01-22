from collections import OrderedDict
from io import BytesIO

import pytest
import torch
from torch import nn

from slatequant import PackedProjection, projection


def _snapshot(module):
    return {name: tensor.clone() for name, tensor in module.state_dict().items()}


def _assert_state(module, expected):
    torch.testing.assert_close(dict(module.state_dict()), expected, rtol=0, atol=0)


def test_parent_load_rejects_different_geometry_with_identical_buffer_shapes():
    source = PackedProjection.from_weight(
        torch.tensor([[0.0, 0.0, 127.0, 0.0]]), bits=8, group_size=4
    )
    target = PackedProjection.from_weight(torch.ones(1, 8), bits=4, group_size=8)
    source_model = nn.Sequential(nn.ModuleDict({"projection": source}))
    target_model = nn.Sequential(nn.ModuleDict({"projection": target}))
    state = source_model.state_dict()
    before = _snapshot(target_model)
    assert {key: value.shape for key, value in state.items()} == {
        key: value.shape for key, value in before.items()
    }
    assert not torch.equal(source.codes, target.codes)
    values = torch.arange(8.0)
    expected = target(values)

    with pytest.raises(RuntimeError, match="0.projection.*geometry does not match"):
        target_model.load_state_dict(state, strict=False)

    _assert_state(target_model, before)
    torch.testing.assert_close(target(values), expected, rtol=0, atol=0)


def test_legacy_load_rejects_reserved_code_without_copying_any_buffers():
    source = PackedProjection.from_weight(
        torch.tensor([[1.0, 8.0, 127.0, 0.0]]),
        bits=8,
        group_size=4,
        bias=torch.tensor([9.0]),
    )
    target = PackedProjection.from_weight(
        torch.ones(1, 8), bits=4, group_size=8, bias=torch.tensor([-1.0])
    )
    before = _snapshot(target)
    state = OrderedDict(source.state_dict())

    with pytest.raises(RuntimeError, match="reserved code"):
        target.load_state_dict(state)

    assert tuple(state) == tuple(before)
    _assert_state(target, before)


@pytest.mark.parametrize(
    ("bits", "group", "byte", "value", "message"),
    [
        (4, 1, 0, 0x08, "reserved code"),
        (4, 1, 0, 0x80, "reserved code"),
        (4, 1, 2, 0x10, "padding must be zero"),
        (4, 2, 1, 0x10, "padding must be zero"),
        (4, 2, 2, 0x01, "padding must be zero"),
        (4, 0, 1, 0x01, "Residual inputs must be zero"),
        (4, 2, 0, 0x10, "Residual inputs must be zero"),
        (8, 1, 0, 0x80, "reserved code"),
        (8, 2, 3, 0x01, "padding must be zero"),
        (8, 2, 1, 0x01, "Residual inputs must be zero"),
    ],
)
def test_dense_byte_tiles_reject_corrupt_legacy_child_state(
    monkeypatch, bits, group, byte, value, message
):
    options = {
        "bits": bits,
        "group_size": 5,
        "residual_columns": (0, 1, 2, 4, 5, 6, 8, 11),
    }
    source = PackedProjection.from_weight(
        torch.zeros(4, 13), bias=torch.zeros(4), **options
    )
    target = PackedProjection.from_weight(
        torch.arange(52.0).reshape(4, 13) - 26, bias=torch.ones(4), **options
    )
    model = nn.Sequential(target)
    before = _snapshot(model)
    state = OrderedDict(nn.Sequential(source).state_dict())
    state["0.codes"][-1, group, byte] = value
    monkeypatch.setattr(projection, "_PACKED_VALIDATION_TILE_ELEMENTS", 6)
    with pytest.raises(RuntimeError, match=message):
        model.load_state_dict(state)
    _assert_state(model, before)


@pytest.mark.parametrize("bits", [4, 8])
def test_dense_byte_tiles_accept_strided_legacy_payload(monkeypatch, bits):
    options = {"bits": bits, "group_size": 5, "residual_columns": (1, 6, 9, 12)}
    weights = torch.arange(52.0).reshape(4, 13) - 26
    source = PackedProjection.from_weight(weights, **options)
    target = PackedProjection.from_weight(-weights, **options)
    state = OrderedDict(source.state_dict())
    payload = torch.empty(
        (*source.codes.shape[:-1], 2 * source.codes.shape[-1]), dtype=torch.uint8
    )
    state["codes"] = payload[..., ::2].copy_(source.codes)
    assert not state["codes"].is_contiguous()
    monkeypatch.setattr(projection, "_PACKED_VALIDATION_TILE_ELEMENTS", 6)
    target.load_state_dict(state)
    _assert_state(target, _snapshot(source))


@pytest.mark.parametrize("sparsity", ["dense", "2:4"])
@pytest.mark.parametrize("legacy", [False, True])
def test_compatible_state_load_updates_all_buffers_and_cpu_output(sparsity, legacy):
    weight = torch.arange(26.0).reshape(2, 13)
    options = {"bits": 4, "group_size": 8, "sparsity": sparsity}
    source = PackedProjection.from_weight(
        weight, bias=torch.tensor([9.0, 2.0]), residual_columns=(1, 12), **options
    )
    target = PackedProjection.from_weight(
        -weight, bias=torch.zeros(2), residual_columns=(2, 11), **options
    )
    state = nn.Sequential(source).state_dict()
    if legacy:
        state = OrderedDict(state)
    stream = BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    nn.Sequential(target).load_state_dict(torch.load(stream, weights_only=True))

    _assert_state(target, _snapshot(source))
    values = torch.linspace(-3, 3, 26).reshape(2, 13)
    torch.testing.assert_close(target(values), source(values), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "replace", "message"),
    [
        (
            "scales",
            lambda value: torch.full_like(value, torch.nan),
            "finite and positive",
        ),
        ("bias", lambda value: value.double(), "incompatible dtype"),
        ("masks", torch.zeros_like, "must select two lanes"),
    ],
)
def test_invalid_buffer_preserves_entire_layer(name, replace, message):
    weight = torch.arange(1.0, 9.0).reshape(1, 8)
    options = {"sparsity": "2:4", "group_size": 4, "bias": torch.zeros(1)}
    source = PackedProjection.from_weight(weight, **options)
    target = PackedProjection.from_weight(-weight, **options)
    state = source.state_dict()
    state[name] = replace(state[name])
    before = _snapshot(target)
    assert not torch.equal(source.codes, target.codes)

    with pytest.raises(RuntimeError, match=message):
        target.load_state_dict(state)

    _assert_state(target, before)


def test_partial_state_validates_residual_indexes_against_existing_codes():
    layer = PackedProjection.from_weight(
        torch.ones(1, 4), group_size=4, residual_columns=(1,)
    )
    scales = layer.scales * 2
    result = layer.load_state_dict({"scales": scales}, strict=False)
    assert "codes" in result.missing_keys
    assert torch.equal(layer.scales, scales)
    before = _snapshot(layer)

    with pytest.raises(RuntimeError, match="Residual inputs must be zero"):
        layer.load_state_dict(
            {"residual_columns": torch.tensor([2]), "scales": scales * 2}, strict=False
        )

    _assert_state(layer, before)


def test_load_checks_the_state_produced_by_user_pre_hooks():
    source = PackedProjection.from_weight(torch.full((1, 4), 2.0))
    target = PackedProjection.from_weight(-torch.ones(1, 4))
    before = _snapshot(target)
    state = source.state_dict()

    def replace(_module, state_dict, prefix, *_):
        state_dict[prefix + "scales"] = torch.zeros_like(source.scales)

    with target._register_load_state_dict_pre_hook(replace, with_module=True):
        with pytest.raises(RuntimeError, match="finite and positive"):
            target.load_state_dict(state)

    _assert_state(target, before)
    target.load_state_dict(state)
    _assert_state(target, _snapshot(source))


def test_prepared_layout_detects_raw_residual_mutation():
    layer = PackedProjection.from_weight(torch.ones(1, 4), residual_columns=(1,))
    prepared = layer.prepare_activations(torch.ones(1, 4))
    layer.residual_columns.data.fill_(4)

    with pytest.raises(ValueError, match="sorted unique input indices"):
        layer(prepared)


def test_prepared_layout_does_not_read_empty_residual_indexes(monkeypatch):
    layer = PackedProjection.from_weight(torch.ones(1, 4))
    values = torch.ones(1, 4)
    expected = layer(values)
    tolist = torch.Tensor.tolist

    def fail_on_empty_indices(tensor):
        assert tensor is not layer.residual_columns
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", fail_on_empty_indices)
    prepared = layer.prepare_activations(values)
    torch.testing.assert_close(layer(prepared), expected, rtol=0, atol=0)
