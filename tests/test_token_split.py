from dataclasses import asdict
from io import BytesIO

import numpy as np
import pytest
import torch

from slatequant.causal import CausalDocument
from slatequant.token_split import TokenSplit, _route_records


@pytest.mark.parametrize(
    ("tokens", "role"),
    [
        ([], "ranking"),
        ([1], "held_out"),
        ([1, 2], "fit"),
        ([1, 23], "held_out"),
        ([12, 3], "fit"),
        ([(1 << 63) - 1], "fit"),
    ],
)
def test_assignment_wire_vectors(tokens, role):
    split = TokenSplit(seed=23313)
    for values in (
        tokens,
        iter(tokens),
        torch.tensor(tokens, dtype=torch.int64),
        np.array(tokens, dtype=">i8"),
    ):
        assert split.role(values) == role
    assert split.role(CausalDocument(tokens, [False] * len(tokens))) == role
    assert split._route(tokens) == role


def test_membership_survives_reordering_repeats_and_share_scaling():
    split = TokenSplit(fit=6, ranking=3, held_out=1, seed=1047)
    larger = TokenSplit(fit=600, ranking=300, held_out=100, seed=1047)
    records = [(i, 3, 5) for i in range(400)]
    assignments = {row: split.role(row) for row in records}
    assert set(assignments.values()) == set(split.roles)
    for row in reversed(records + records):
        assert larger.role(row) == assignments[row]
    assert any(
        split.role(row) != TokenSplit(seed=1048, fit=6, ranking=3).role(row)
        for row in records
    )


def test_omit_ranking_and_coerce_integral_arguments():
    split = TokenSplit(fit=np.int64(9), ranking=0, seed=np.uint64(2**64 - 1))
    assert split.roles == ("fit", "held_out")
    assert set(split.role([i]) for i in range(250)) == set(split.roles)
    assert all(type(value) is int for value in asdict(split).values())


@pytest.mark.parametrize(
    "opts",
    [
        {"fit": 0},
        {"held_out": 0},
        {"ranking": -1},
        {"seed": False},
        {"fit": True},
        {"held_out": 1.0},
        {"ranking": 3.0},
        {"seed": -1},
        {"seed": 1 << 64},
        {"fit": (1 << 32) - 2},
    ],
)
def test_split_rejects_invalid_plans(opts):
    with pytest.raises(ValueError):
        TokenSplit(**opts)


@pytest.mark.parametrize(
    "document",
    [
        [True],
        [1.0],
        [-1],
        [1 << 63],
        CausalDocument([1, 2], [True]),
        CausalDocument([1], [1]),
    ],
)
def test_public_assignment_checks_ids_and_mask(document):
    with pytest.raises(ValueError):
        TokenSplit().role(document)


def _examples():
    yield CausalDocument([12, 2])
    yield CausalDocument([1, 2])
    yield CausalDocument([59, 2], [False, True])
    yield CausalDocument([1, 2], [True, False])
    yield CausalDocument([0, 2])


def test_partition_preserves_record_order_repeated_ids_and_masks():
    split = TokenSplit(seed=23313)
    outputs = {role: BytesIO() for role in split.roles}
    summary = _route_records(_examples(), outputs, split)
    assert (
        outputs["fit"].getvalue()
        == b'[1,2]\n{"tokens":[1,2],"score_mask":[true,false]}\n[0,2]\n'
    )
    assert (
        outputs["ranking"].getvalue()
        == b'{"tokens":[59,2],"score_mask":[false,true]}\n'
    )
    assert outputs["held_out"].getvalue() == b"[12,2]\n"
    assert summary.fit.documents == 3
    assert summary.fit.tokens == 6
    assert summary.fit.scored_tokens == 2
    assert summary.ranking.scored_tokens == summary.held_out.scored_tokens == 1


def test_two_way_partition_preserves_documents_and_skips_ranking():
    split = TokenSplit(fit=9, ranking=0, seed=23313)
    outputs = {role: BytesIO() for role in split.roles}
    summary = _route_records(_examples(), outputs, split)
    assert summary.ranking is None
    assert summary.fit.documents == 4 and summary.held_out.documents == 1
    with pytest.raises(ValueError, match="stream"):
        _route_records(_examples(), {}, split)


@pytest.mark.parametrize(
    ("where", "message"),
    [
        (0, "no calibration"),
        (1, "Ranking partition"),
        (2, "Held-out partition"),
    ],
)
def test_each_enabled_role_requires_useful_input(where, message):
    split = TokenSplit(seed=23313)
    outputs = {role: BytesIO() for role in split.roles}
    examples = [
        CausalDocument([1, 2]),
        CausalDocument([59, 2]),
        CausalDocument([12, 2]),
    ]
    if where == 0:
        examples.pop(where)
    else:
        examples[where] = CausalDocument(examples[where].tokens, [True, False])
    with pytest.raises(ValueError, match=message):
        _route_records(examples, outputs, split)


def test_limit_spans_all_writers_and_keeps_full_records():
    split = TokenSplit(seed=23313)
    outputs = {role: BytesIO() for role in split.roles}
    with pytest.raises(ValueError, match="total byte limit"):
        _route_records(_examples(), outputs, split, max_output_bytes=12)
    assert outputs["held_out"].getvalue() == b"[12,2]\n"
    assert not outputs["fit"].getvalue()
    assert not outputs["ranking"].getvalue()
