"""Decoder commands must never accept a byte budget they cannot enforce."""

import pytest

from slatequant import (
    StockLogitCheck,
    pack_stock_checkpoint,
    plan_stock_budget,
    profile_stock_inputs,
    score_stock_checkpoint,
)
from slatequant.cli import main


@pytest.mark.parametrize("limit", [1, 0, -3, 8 << 30])
def test_split_limit_requires_a_split_in_all_public_entry_points(limit):
    opts = dict(max_split_bytes=limit, context_size=4)
    with pytest.raises(ValueError, match="split byte limit"):
        pack_stock_checkpoint("decoder", "tokens", "path", layers={}, **opts)
    with pytest.raises(ValueError, match="split byte limit"):
        profile_stock_inputs("decoder", "tokens", **opts)
    with pytest.raises(ValueError, match="split byte limit"):
        score_stock_checkpoint("archive", "decoder", "tokens", workload="test", **opts)
    with pytest.raises(ValueError, match="split byte limit"):
        plan_stock_budget(
            "decoder",
            "fit",
            "rank",
            layers={},
            workload="test",
            max_model_bytes=10,
            **opts,
        )
    with pytest.raises(ValueError, match="split byte limit"):
        StockLogitCheck("tokens", **opts)


@pytest.mark.parametrize(
    "cmd",
    [
        ["pack-stock", "decoder", "docs", "path", "--all-blocks"],
        ["profile-stock", "decoder", "docs", "path", "--all-blocks"],
        ["score-stock", "path", "config", "docs", "--workload", "loss"],
        [
            "budget-stock",
            "decoder",
            "fit",
            "rank",
            "--max-model-bytes",
            "10",
            "--all-blocks",
            "--workload",
            "fit",
        ],
    ],
)
def test_split_limits_cannot_be_silently_unused(cmd, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as result:
        main([*cmd, "--context-size", "8", "--max-split-bytes", "1024"])
    assert result.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "requires a token split" in captured.err
    assert not any(tmp_path.iterdir())
