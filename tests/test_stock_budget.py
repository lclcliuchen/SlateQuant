"""Local decoder precision menus, fit data and ranking contracts."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from quik import LayerCalibrationOptions, StockPrecisionPlan, estimate_stock_budget
from quik.cli import main
from quik.stock_budget_cli import _MENU_BYTES, _read_menu


@pytest.fixture
def decoder(tmp_path):
    tr = pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    torch.manual_seed(318)
    model = tr.LlamaForCausalLM(
        tr.LlamaConfig(
            num_hidden_layers=1,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=61,
            max_position_embeddings=32,
            tie_word_embeddings=True,
        )
    ).eval()
    folder = tmp_path / "decoder"
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def test_cli_estimate_prices_named_choices_and_preserves_sources(
    decoder, tmp_path, capsys
):
    menu = tmp_path / "menu.json"
    raw = b'{"float":null,"small":{"bits":4,"group_size":8}}'
    menu.write_bytes(raw)
    name = "model.layers.0.mlp.down_proj"
    main(
        [
            "estimate-stock",
            str(decoder),
            "--menu",
            str(menu),
            "--layer",
            name,
            "--max-rows",
            "9",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    options = {name: {"float": None, "small": LayerCalibrationOptions(group_size=8)}}
    layout = estimate_stock_budget(decoder, layers=options, max_rows=9)
    expected = {**asdict(layout), "sample_capacity_bytes": 9 * 32 * 4}
    assert report == json.loads(json.dumps(expected))
    assert report["layer_bytes"] == {name: {"float": 2048, "small": 512}}
    assert menu.read_bytes() == raw


def test_cli_estimate_prices_default_block_options(decoder, capsys):
    for flags in (["--all-blocks"], ["--block", "0"]):
        main(["estimate-stock", str(decoder), *flags])
        report = json.loads(capsys.readouterr().out)
        assert len(report["layer_bytes"]) == 7
        assert all(
            set(row) == {"w4a4", "w8a8"} for row in report["layer_bytes"].values()
        )
    with pytest.raises(SystemExit):
        main(["estimate-stock", str(decoder), "--layer", "x", "--layer", "x"])
    assert "distinct" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        '{"w4":[]}',
        '{"a":8}',
        '{"":{}}',
        '{"w4":{"unknown":42}}',
        '{"dup":{},"dup":null}',
        '{"bad":{"bits":NaN}}',
        '{"bad":{"bits":1,"bits":8}}',
        "{}" + " " * (_MENU_BYTES - 1),
    ],
    ids=[
        "empty",
        "array",
        "scalar",
        "label",
        "field",
        "duplicate",
        "nan",
        "nested",
        "size",
    ],
)
def test_invalid_menu_fails_before_model_load(tmp_path, bad):
    menu = tmp_path / "menu.json"
    menu.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError, match="[Pp]recision"):
        _read_menu(menu)


def test_block_choices_are_frozen_on_input_and_independent_on_expansion():
    options = LayerCalibrationOptions(group_size=32)
    menu = {"w4": options, "float": None}
    plan = StockPrecisionPlan(menu, blocks=(2, 0))
    menu.clear()
    config = SimpleNamespace(model_type="gpt2", num_hidden_layers=3)
    choices = plan.expand(config)
    assert list(choices)[0] == "transformer.h.0.attn.c_attn"
    assert list(choices)[-1] == "transformer.h.2.mlp.c_proj"
    assert len(choices) == 8
    assert len({id(item) for item in choices.values()}) == 8
    choices["transformer.h.0.attn.c_attn"].clear()
    assert all(
        row == {"w4": options, "float": None} for row in plan.expand(config).values()
    )
    with pytest.raises(TypeError):
        plan.choices["float"] = options


@pytest.mark.parametrize("choices", [{}, None, {"  ": None}, {False: None}])
def test_block_choices_require_nonempty_named_menus(choices):
    with pytest.raises(ValueError, match="precision choices"):
        StockPrecisionPlan(choices)


def test_block_choices_refuse_invalid_labels_and_bounds():
    with pytest.raises(TypeError, match="LayerCalibrationOptions"):
        StockPrecisionPlan({"misconfigured": 8})
    with pytest.raises(ValueError, match="distinct"):
        StockPrecisionPlan({"full": None}, blocks=(0, 0))
    plan = StockPrecisionPlan({"full": None}, blocks=(2,))
    with pytest.raises(ValueError, match="exceeds"):
        plan.expand(SimpleNamespace(model_type="gpt2", num_hidden_layers=2))
