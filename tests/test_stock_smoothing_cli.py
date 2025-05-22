"""Plan and transform offline decoders with the public command handlers."""

import json

import pytest

from quik import load_input_profiles
from quik.cli import main


@pytest.mark.parametrize("selection", [["--all-blocks"], ["--block", "0"]])
def test_inspected_profile_size_matches_the_collector(
    decoder, tmp_path, capsys, selection
):
    assert main(["inspect-smoothing", str(decoder), *selection]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["model_type"] == "llama"
    assert plan["probe_tokens"] == 2 and plan["profile_bytes"] == 960
    assert plan["layers"] == [
        name for group in plan["groups"] for name in group["projections"]
    ]
    assert [g["normalization"] for g in plan["groups"]] == [
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
    ]

    tokens = tmp_path / "docs"
    tokens.write_bytes(b"[1,2,3,4,5]\n")
    archive = tmp_path / "profile"
    assert (
        main(
            [
                "profile-stock",
                str(decoder),
                str(tokens),
                str(archive),
                *selection,
                "--smoothing-only",
                "--max-profile-bytes",
                str(plan["profile_bytes"]),
                "--context-size",
                "3",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["payload_bytes"] == plan["profile_bytes"]
    assert load_input_profiles(archive).keys() == set(plan["layers"])


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--block", "2"],
        ["--all-blocks", "--block", "0"],
        ["--all-blocks", "--max-template-bytes", "1"],
        ["--all-blocks", "--max-tensor-bytes", "1"],
    ],
)
def test_smoothing_plan_requires_valid_selection_and_budgets(decoder, capsys, flags):
    with pytest.raises(SystemExit) as error:
        main(["inspect-smoothing", str(decoder), *flags])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "error:" in output.err
