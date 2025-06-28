from dataclasses import asdict

import numpy as np
import pytest
import torch

from quik.causal import CausalDocument
from quik.token_split import TokenSplit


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
    split = TokenSplit(seed=7)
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
