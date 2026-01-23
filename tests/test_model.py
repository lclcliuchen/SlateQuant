import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    load_bundle,
    plan_projection_bindings,
    save_bundle,
)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4, 4, bias=False), nn.ReLU())
        self.heads = nn.ModuleDict({"prediction": nn.Linear(4, 2)})
        self.skip = nn.Identity()

    def forward(self, inputs):
        return (
            self.heads["prediction"](self.encoder(inputs)) + self.skip(inputs)[..., :2]
        )


def test_model_binds_restored_bundle_and_runs_multiple_layers_end_to_end(tmp_path):
    model = TinyModel().eval()
    with torch.no_grad():
        model.encoder[0].weight.copy_(torch.eye(4))
        model.heads["prediction"].weight.copy_(
            torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
        )
        model.heads["prediction"].bias.copy_(torch.tensor([1.0, -1.0]))

    inputs = torch.tensor([[-1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]])
    expected = model(inputs).detach()
    relu, skip = model.encoder[1], model.skip
    bundle = tmp_path / "tiny.sqpack"
    save_bundle(
        bundle,
        {
            "encoder.0": PackedProjection.from_linear(
                model.encoder[0], bits=4, group_size=4
            ),
            "heads.prediction": PackedProjection.from_linear(
                model.heads["prediction"], bits=8, group_size=4
            ),
        },
    )

    packed = load_bundle(bundle)
    plan = plan_projection_bindings(model, packed)
    assert [binding.paths for binding in plan.bindings] == [
        ("encoder.0",),
        ("heads.prediction",),
    ]
    assert isinstance(model.encoder[0], nn.Linear)
    packed["encoder.0"].scales.fill_(99)
    assert plan.apply() is model

    assert isinstance(model.encoder[0], PackedProjection)
    assert isinstance(model.heads["prediction"], PackedProjection)
    assert model.encoder[1] is relu
    assert model.skip is skip
    assert model.encoder[0].training is False
    assert model.encoder[0].scales.data_ptr() != packed["encoder.0"].scales.data_ptr()
    torch.testing.assert_close(
        expected, torch.tensor([[1.0, 1.0], [4.0, 0.0]]), atol=0, rtol=0
    )
    torch.testing.assert_close(model(inputs), expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="no longer matches"):
        plan.apply()


def test_all_registered_paths_to_the_same_linear_receive_one_replacement():
    model = nn.Module()
    model.main = nn.Sequential(nn.Linear(2, 1, bias=False))
    model.alias = model.main
    model.direct = model.main[0]
    model.eval()
    packed = PackedProjection.from_linear(model.direct)

    with pytest.raises(ValueError, match="tied module"):
        plan_projection_bindings(model, {"main.0": packed, "direct": packed})
    plan = plan_projection_bindings(model, {"main.0": packed})
    assert plan.bindings[0].paths == ("alias.0", "direct", "main.0")
    plan.apply()
    assert model.main is model.alias
    assert model.main[0] is model.alias[0] is model.direct
    assert model.direct is not packed


def test_separate_modules_sharing_a_parameter_are_rejected():
    model = nn.Sequential(
        nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
    ).eval()
    model[1].weight = model[0].weight
    with pytest.raises(ValueError, match="shares a parameter"):
        plan_projection_bindings(model, {"0": PackedProjection.from_linear(model[0])})
    assert model[0].weight is model[1].weight


def test_plan_rechecks_topology_before_any_replacement():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)).eval()
    first = model[0]
    packed = {
        str(index): PackedProjection.from_linear(layer)
        for index, layer in enumerate(model)
    }
    plan = plan_projection_bindings(model, packed)
    replacement = nn.Linear(2, 2).eval()
    model[1] = replacement

    with pytest.raises(ValueError, match="no longer matches layer '1'"):
        plan.apply()
    assert model[0] is first
    assert model[1] is replacement


def test_plan_detects_new_aliases_before_replacing_existing_paths():
    model = nn.Sequential(nn.Linear(2, 1)).eval()
    target = model[0]
    plan = plan_projection_bindings(model, {"0": PackedProjection.from_linear(target)})
    model.alias = target
    with pytest.raises(ValueError, match="no longer matches layer '0'"):
        plan.apply()
    assert model[0] is model.alias is target


def test_plan_rejects_invalid_input_without_touching_valid_earlier_entries():
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1)).eval()
    prior = model[0]
    packed = PackedProjection.from_linear(prior)
    with pytest.raises(ValueError, match="does not match"):
        plan_projection_bindings(model, {"0": packed, "2": packed})
    with pytest.raises(TypeError, match="plain torch.nn.Linear"):
        plan_projection_bindings(model, {"1": packed})
    with pytest.raises(ValueError, match="Unknown registered child layer"):
        plan_projection_bindings(model, {"missing": packed})
    with pytest.raises(ValueError, match="Packed bias"):
        plan_projection_bindings(
            model, {"0": PackedProjection.from_weight(prior.weight)}
        )
    assert model[0] is prior


def test_plan_validates_evaluation_mode_cpu_dtype_and_hooks():
    model = nn.Sequential(nn.Linear(2, 1))
    packed = PackedProjection.from_linear(model[0])
    with pytest.raises(ValueError, match="evaluation mode"):
        plan_projection_bindings(model, {"0": packed})
    model.eval().double()
    with pytest.raises(ValueError, match="float32"):
        plan_projection_bindings(model, {"0": packed})
    model.float()
    with model[0].register_forward_hook(lambda module, inputs, outputs: outputs):
        with pytest.raises(ValueError, match="registered hooks"):
            plan_projection_bindings(model, {"0": packed})
    model.to("meta")
    with pytest.raises(ValueError, match="must be on the CPU"):
        plan_projection_bindings(model, {"0": packed})


def test_plan_rejects_cycles_in_the_registered_module_graph():
    model = nn.Sequential(nn.Linear(2, 1)).eval()
    model.loop = model
    with pytest.raises(ValueError, match="finite and acyclic"):
        plan_projection_bindings(model, {"0": PackedProjection.from_linear(model[0])})
