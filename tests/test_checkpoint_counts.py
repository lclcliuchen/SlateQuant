"""Compare the bounded price counter with full enumeration on small menus."""

import json
from collections import Counter
from itertools import product
from random import Random

import pytest

from slatequant import (
    CheckpointBudget,
    LayerCalibrationOptions,
    PackedProjection,
    inspect_stock_model,
    load_stock_model,
    plan_projection_bindings,
    save_model_checkpoint,
)
from slatequant.checkpoint_counts import _count_checkpoints, _suffix_prices
from slatequant.checkpoint_pricing import _CheckpointMenu, _Choice
from slatequant.cli import main


def _menu(seed):
    rng = Random(seed)
    rows = {}
    for number in range(4):
        choices = {
            "first": _Choice(True, rng.randrange(1, 20), rng.randrange(15, 40)),
            "second": _Choice(True, rng.randrange(1, 20), rng.randrange(15, 40)),
        }
        if rng.getrandbits(1):
            choices["duplicate"] = choices["second"]
        if number or seed % 2:
            choices["dense"] = _Choice(
                False, rng.randrange(1, 20), rng.randrange(15, 40)
            )
        rows[str(number)] = choices
    return _CheckpointMenu(10, 120, bool(seed % 3), rows)


def _reference(menu):
    return [
        menu.measure(dict(zip(menu.choices, labels, strict=True)))
        for labels in product(*menu.choices.values())
    ]


@pytest.mark.parametrize("seed", range(8))
def test_all_caps_match_ordinary_enumeration(seed):
    menu = _menu(seed)
    records = _reference(menu)
    dense = sum(r["checkpoint_bytes"] is None for r in records)
    for model_limit in (None, 0, 40, 55):
        for disk_limit in (None, 0, 270, 280, 300, 315):
            limits = CheckpointBudget(model_limit, disk_limit)
            report = _count_checkpoints(menu, limits)
            sizes = [
                r["checkpoint_bytes"]
                for r in records
                if r["manifest_within_limit"]
                and (model_limit is None or r["tensor_bytes"] <= model_limit)
                and (disk_limit is None or r["checkpoint_bytes"] <= disk_limit)
            ]
            assert report["total_assignments"] == str(len(records))
            assert report["all_dense_assignments"] == str(dense)
            assert report["eligible_assignments"] == str(len(sizes))
            assert report["minimum_checkpoint_bytes"] == min(sizes, default=None)
            assert report["maximum_checkpoint_bytes"] == max(sizes, default=None)


def test_equivalent_label_prices_merge_without_losing_multiplicity():
    row = dict.fromkeys(["small", "fast", "fit"], _Choice(True, 42, 101))
    menu = _CheckpointMenu(10, 120, True, {str(i): row for i in range(256)})
    limits = CheckpointBudget(max_states=1, max_transitions=256)
    report = _count_checkpoints(menu, limits)
    assert report["eligible_assignments"] == report["total_assignments"] == str(3**256)
    assert report["peak_states"] == 1
    assert report["transitions"] == 256
    assert json.loads(json.dumps(report)) == report


def test_dense_only_menus_and_tight_record_limits():
    dense = _CheckpointMenu(10, 120, True, {"a": {"x": _Choice(False, 1, 1)}})
    report = _count_checkpoints(dense, CheckpointBudget())
    assert report["all_dense_assignments"] == "1"
    assert report["eligible_assignments"] == "0"
    assert report["minimum_checkpoint_bytes"] is None
    row = {"ok": _Choice(True, 11, 102), "large": _Choice(True, 11, 103)}
    menu = _CheckpointMenu(0, (4 << 20) - 100, True, {"a": row})
    assert _count_checkpoints(menu, CheckpointBudget())["eligible_assignments"] == "1"
    assert (
        _count_checkpoints(menu, CheckpointBudget(11, (4 << 20) + 59))[
            "eligible_assignments"
        ]
        == "1"
    )
    assert (
        _count_checkpoints(menu, CheckpointBudget(11, (4 << 20) + 58))[
            "eligible_assignments"
        ]
        == "0"
    )


@pytest.mark.parametrize("limit", ["max_states", "max_transitions"])
def test_counting_aborts_at_hard_limits(limit):
    with pytest.raises(ValueError, match=limit):
        _count_checkpoints(_menu(13), CheckpointBudget(**{limit: 1}))


@pytest.mark.parametrize(
    "key", ["max_model_bytes", "max_checkpoint_bytes", "max_states", "max_transitions"]
)
def test_require_exact_integer_limits(key):
    invalid = [True, -1, 2.5, "1"]
    if not key.endswith("_bytes"):
        invalid.extend([0, None])
    for value in invalid:
        with pytest.raises(ValueError, match=key):
            CheckpointBudget(**{key: value})


def test_count_selected_storage_against_written_decoders(decoder, tmp_path):
    options = {
        "dense": None,
        "w4": LayerCalibrationOptions(bits=4, group_size=8),
        "w8": LayerCalibrationOptions(bits=8, group_size=8),
    }
    layers = dict.fromkeys(
        ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.down_proj"], options
    )
    costs = {}
    for labels in product(options, repeat=2):
        model = load_stock_model(decoder)
        packed = {
            name: PackedProjection.from_linear(
                model.get_submodule(name), bits=options[label].bits, group_size=8
            )
            for name, label in zip(layers, labels, strict=True)
            if label != "dense"
        }
        if packed:
            plan_projection_bindings(model, packed).apply()
            path = tmp_path / "-".join(labels)
            save_model_checkpoint(path, model)
            wire = path.read_bytes()
            tensors = len(wire) - int.from_bytes(wire[8:16], "little") - 48
            costs[labels] = tensors, len(wire)

    for labels, (payload, size) in costs.items():
        report = inspect_stock_model(
            decoder,
            precision_plan=layers,
            checkpoint_allocation=dict(zip(layers, labels, strict=True)),
            checkpoint_budget=CheckpointBudget(payload, size),
            checkpoint_prices=True,
        )
        assert not report["payload_verified"]
        precision = report["precision"]
        assert precision["checkpoint"]["tensor_bytes"] == payload
        assert precision["checkpoint"]["checkpoint_bytes"] == size
        expected = [s for t, s in costs.values() if t <= payload and s <= size]
        counts = precision["checkpoint_counts"]
        assert counts["total_assignments"] == "9"
        assert counts["all_dense_assignments"] == "1"
        assert counts["eligible_assignments"] == str(len(expected))
        assert counts["minimum_checkpoint_bytes"] == min(expected)
        assert counts["maximum_checkpoint_bytes"] == size
        distribution = Counter(
            (t, s) for t, s in costs.values() if t <= payload and s <= size
        )
        assert counts["prices"] == [
            {"tensor_bytes": t, "checkpoint_bytes": s, "assignments": str(n)}
            for (t, s), n in sorted(distribution.items())
        ]


def test_counting_requires_limits_and_a_menu_before_source_io(tmp_path):
    with pytest.raises(ValueError, match="must be a CheckpointBudget"):
        inspect_stock_model(tmp_path, checkpoint_budget={})
    with pytest.raises(ValueError, match="requires a precision plan"):
        inspect_stock_model(tmp_path, checkpoint_budget=CheckpointBudget())


def test_cli_counts_both_compact_and_verified_reports(decoder, capsys):
    args = ["estimate-stock", str(decoder), "--block", "0", "--count-checkpoints"]
    assert main(args) == 0
    priced = json.loads(capsys.readouterr().out)
    assert "source" not in priced
    assert priced["checkpoint_counts"]["eligible_assignments"] == "128"
    for flag in ("--headers-only", "--with-source"):
        assert main([*args, flag]) == 0
        expanded = json.loads(capsys.readouterr().out)
        assert expanded.pop("source")["payload_verified"] == (flag == "--with-source")
        assert expanded == priced
    assert main([*args, "--max-checkpoint-bytes", "0", "--max-model-bytes", "0"]) == 0
    tight = json.loads(capsys.readouterr().out)["checkpoint_counts"]
    assert tight["eligible_assignments"] == "0"
    assert tight["limits"]["max_model_bytes"] == 0
    assert tight["limits"]["max_checkpoint_bytes"] == 0
    with pytest.raises(SystemExit):
        main([*args, "--expect-model-sha256", "1" * 64])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "arg,value,reason",
    [
        ("--max-count-states", "1", "exceeded max_states"),
        ("--max-count-transitions", "1", "exceeded max_transitions"),
        ("--max-model-bytes", "-1", "nonnegative integer"),
        ("--max-checkpoint-bytes", "-1", "nonnegative integer"),
    ],
)
def test_cli_does_not_ignore_limits_or_print_partial_counts(
    decoder, capsys, arg, value, reason
):
    args = ["estimate-stock", str(decoder), "--block", "0", arg, value]
    for extra, match in [
        ([], "require --count-checkpoints"),
        (["--count-checkpoints"], reason),
    ]:
        with pytest.raises(SystemExit) as error:
            main([*args, *extra])
        io = capsys.readouterr()
        assert error.value.code == 2 and not io.out
        assert match in io.err


def test_suffix_keeps_only_possible_savings_and_never_adds_incompatible_minima():
    rows = [
        [_Choice(True, 5, 10), _Choice(False, 12, 2)],
        [_Choice(True, 7, 6)],
    ]
    first, last, end = _suffix_prices(rows)
    assert first.tensors == 12 and first.metadata == 8
    assert first.combined == 27
    assert first.can_retain and not last.can_retain
    assert not first.allows(CheckpointBudget(12, 72), 0, 0, False, False)
    assert first.allows(CheckpointBudget(19, 73), 0, 0, False, False)
    assert last.allows(CheckpointBudget(19, 73), 12, 2, False, True)
    assert end.allows(CheckpointBudget(19, 73), 19, 8, True, True)
    assert not end.allows(CheckpointBudget(19, 73), 19, 8, True, False)
    assert not end.allows(CheckpointBudget(), 19, 8, False, True)


@pytest.mark.parametrize("seed", range(8))
def test_price_histogram_exactly_matches_exportable_assignments(seed):
    menu = _menu(seed)
    records = _reference(menu)
    for max_model, max_file in ((0, 0), (48, 302), (100, 350)):
        limits = CheckpointBudget(max_model, max_file)
        expected = Counter(
            (record["tensor_bytes"], record["checkpoint_bytes"])
            for record in records
            if record["manifest_within_limit"]
            and record["tensor_bytes"] <= max_model
            and record["checkpoint_bytes"] <= max_file
        )
        report = _count_checkpoints(menu, limits, include_prices=True)
        rows = report.pop("prices")
        assert report == _count_checkpoints(menu, limits)
        assert rows == [
            {"tensor_bytes": t, "checkpoint_bytes": s, "assignments": str(n)}
            for (t, s), n in sorted(expected.items())
        ]


def test_price_histogram_coalesces_different_manifest_separator_counts():
    menu = _CheckpointMenu(
        0,
        100,
        False,
        {
            "x": {"first": _Choice(True, 7, 52)},
            "y": {"dense": _Choice(False, 13, 66), "small": _Choice(True, 13, 65)},
        },
    )
    report = _count_checkpoints(menu, CheckpointBudget(), include_prices=True)
    assert report["prices"] == [
        {"tensor_bytes": 20, "checkpoint_bytes": 284, "assignments": "2"}
    ]


def test_price_distribution_supports_limits_and_header_only_inputs(decoder, capsys):
    name = "model.layers.0.mlp.gate_proj"
    args = ["estimate-stock", str(decoder), "--layer", name, "--checkpoint-prices"]
    api = inspect_stock_model(
        decoder,
        precision_plan={
            name: {
                f"w{bits}a{bits}": LayerCalibrationOptions(
                    bits=bits, activation_bits=bits
                )
                for bits in (4, 8)
            }
        },
        checkpoint_prices=True,
    )
    assert main([*args, "--headers-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report.pop("source")["payload_verified"] is False
    assert report == api["precision"]
    prices = report["checkpoint_counts"]["prices"]
    assert len(prices) == 2 and all(row["assignments"] == "1" for row in prices)
    assert main([*args, "--max-model-bytes", str(prices[0]["tensor_bytes"])]) == 0
    assert (
        json.loads(capsys.readouterr().out)["checkpoint_counts"]["prices"] == prices[:1]
    )
    with pytest.raises(ValueError, match="checkpoint_prices must be a Boolean"):
        inspect_stock_model(decoder, checkpoint_prices=1)
