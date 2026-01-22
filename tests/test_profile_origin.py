"""Canonical fit ranges and non-overlapping reduction across workers."""

import itertools
from dataclasses import replace

import pytest

from slatequant.profile_origin import ProfileOrigin

SHA = "a" * 64


def span(*pairs):
    return ProfileOrigin(SHA, 8, pairs)


@pytest.mark.parametrize(
    "pairs",
    [
        (),
        ((3, 3),),
        ((3, 2),),
        ((2, 5), (4, 6)),
        ((1, 3), (3, 4)),
        ((7, 12), (0, 2)),
        ((-1, 2),),
        ((0, 1 << 63),),
        ((0, 1.0),),
        ((False, 1),),
        ((0,),),
        ([0, 3],),
        [(0, 3)],
    ],
)
def test_invalid_profile_windows(pairs):
    with pytest.raises(ValueError):
        ProfileOrigin(SHA, 8, pairs)


@pytest.mark.parametrize("digest", ["", 44, "U" * 64, "a" * 65, None])
def test_origin_requires_exact_sha256(digest):
    with pytest.raises(ValueError, match="SHA"):
        ProfileOrigin(digest, 16, ((2, 3),))


@pytest.mark.parametrize("width", [True, 0, 1 << 63, 32.0, -1])
def test_origin_requires_a_positive_context(width):
    with pytest.raises(ValueError, match="context"):
        ProfileOrigin(SHA, width, ((2, 3),))


def test_interleaved_window_groups_fill_gaps_in_any_order():
    parts = (span((0, 3), (6, 7)), span((5, 6), (9, 12)), span((3, 5), (7, 9)))
    assert [part.windows for part in parts] == [4, 4, 4]
    for a, b, c in itertools.permutations(parts):
        assert a.combine(b).combine(c) == span((0, 12)) == a.combine(b.combine(c))


def test_origins_require_compatible_context_and_identity():
    a = span((0, 8))
    b = span((9, 16))
    assert a.combine(b) == span((0, 8), (9, 16))
    with pytest.raises(ValueError, match="context"):
        a.combine(replace(b, context_size=16))
    with pytest.raises(ValueError, match="token splits"):
        a.combine(replace(b, token_split_sha256="b" * 64))
    with pytest.raises(TypeError, match="ProfileOrigin"):
        a.combine(None)


@pytest.mark.parametrize("pair", [(4, 6), (2, 7), (5, 8), (4, 5), (1, 5), (9, 11)])
def test_overlap_is_rejected_in_both_orders(pair):
    a = span((4, 6), (8, 10))
    b = span(pair)
    for left, right in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="overlap"):
            left.combine(right)


def test_wire_fields_have_no_aliases_to_the_immutable_ranges():
    origin = span((0, 3), (4, 9))
    data = origin.as_dict()
    assert data == {
        "token_split_sha256": SHA,
        "token_split_role": "fit",
        "context_size": 8,
        "window_ranges": [[0, 3], [4, 9]],
    }
    assert ProfileOrigin.from_dict(data) == origin
    data["window_ranges"][0][1] = 2
    assert origin.windows == 8


@pytest.mark.parametrize(
    "fault",
    [
        {"token_split_role": "ranking"},
        {"token_split_role": "held_out"},
        {"extra": 42},
        {"window_ranges": ""},
        {"window_ranges": ["12"]},
        {"window_ranges": [[1, 3], [2, 4]]},
        {"context_size": False},
    ],
)
def test_origin_wire_rejects_wrong_roles_and_invalid_ranges(fault):
    with pytest.raises(ValueError):
        ProfileOrigin.from_dict(span((1, 3)).as_dict() | fault)


def test_window_count_uses_one_scan_even_when_many_layers_share_a_header():
    class Ranges(tuple):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    intervals = Ranges((2 * i, 2 * i + 1) for i in range(1024))
    scope = ProfileOrigin(SHA, 16, intervals)
    for _ in range(256):
        assert scope.windows == 1024
    assert intervals.scans == 1
    changed = replace(scope, window_ranges=((3000, 3012),))
    assert changed.windows == 12 and scope.windows == 1024


@pytest.mark.parametrize("value", ["", "a" * 65, "F" * 64, "x" * 64, True, 0, {}, []])
def test_profile_rejects_ambiguous_model_identity(value):
    with pytest.raises(ValueError, match="profile model"):
        replace(span((0, 2)), model_sha256=value)


def test_window_union_preserves_one_common_decoder_and_refuses_partial_identity():
    left = replace(span((0, 2)), model_sha256="f" * 64)
    tail = replace(span((2, 6)), model_sha256=left.model_sha256)
    expected = replace(span((0, 6)), model_sha256=left.model_sha256)
    assert left.combine(tail) == tail.combine(left) == expected
    assert ProfileOrigin.from_dict(expected.as_dict()) == expected
    with pytest.raises(ValueError, match="profile model"):
        ProfileOrigin.from_dict({**left.as_dict(), "model_sha256": None})
    for other in (replace(tail, model_sha256="9" * 64), span((2, 6))):
        for a, b in [(left, other), (other, left)]:
            with pytest.raises(ValueError, match="source model"):
                a.combine(b)
