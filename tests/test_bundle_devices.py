import pytest
import torch

from slatequant import PackedProjection, load_bundle, save_bundle


@pytest.mark.parametrize("residual_columns", [(), (0,)])
def test_bundle_loads_cpu_buffers_with_a_meta_default(tmp_path, residual_columns):
    layer = PackedProjection.from_weight(
        torch.tensor([[1.0]]), group_size=1, residual_columns=residual_columns
    )
    path = tmp_path / "layer.sqpack"
    save_bundle(path, {"layer": layer})

    with torch.device("meta"):
        restored = load_bundle(path)["layer"]

    for name, original in layer.named_buffers():
        buffer = restored.get_buffer(name)
        assert buffer.device.type == "cpu"
        torch.testing.assert_close(buffer, original, rtol=0, atol=0)
    inputs = torch.tensor([[1.0]])
    torch.testing.assert_close(restored(inputs), layer(inputs), rtol=0, atol=0)


def test_bundle_round_trips_negative_float_views(tmp_path):
    base = PackedProjection.from_weight(
        torch.tensor([[1.0, 3.0]]), group_size=2, residual_columns=(0,)
    )
    bias = torch.tensor([1 + 2j]).conj().imag
    residual = torch.tensor([[2 + 3j]]).conj().imag
    layer = PackedProjection(
        base.shape, base.codes, base.scales, base.residual_columns, residual, bias
    )
    assert layer.bias.is_neg() and layer.residual_weight.is_neg()
    path = tmp_path / "views.sqpack"

    save_bundle(path, {"layer": layer})
    restored = load_bundle(path)["layer"]

    assert layer.bias.is_neg() and layer.residual_weight.is_neg()
    torch.testing.assert_close(restored.bias, bias, rtol=0, atol=0)
    torch.testing.assert_close(restored.residual_weight, residual, rtol=0, atol=0)
    inputs = torch.tensor([[1.0, 2.0]])
    torch.testing.assert_close(restored(inputs), layer(inputs), rtol=0, atol=0)
