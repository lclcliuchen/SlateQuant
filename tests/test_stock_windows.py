"""Fit-window offsets count short tails and preserve document boundaries."""

from itertools import islice

import torch

from slatequant import CausalDocument
from slatequant.stock_calibration import _inputs


def test_every_slice_matches_independent_windowing_including_empty_records():
    documents = [
        CausalDocument(tokens, [False] * len(tokens))
        for tokens in ([], [0, 1, 2, 3, 4, 5, 6], [], [7], [8, 9, 10, 11], [])
    ]
    for context in (1, 2, 3, 4, 7, 11):
        reference = [
            (i, record.tokens[j : j + context])
            for i, record in enumerate(documents)
            for j in range(0, len(record.tokens), context)
        ]
        for start in range(len(reference) + 2):
            for limit in range(len(reference) + 1):
                counts = {"documents": 0, "tokens": 0, "windows": 0}
                batches = _inputs(iter(documents), context, counts, start_window=start)
                got = [vector.tolist()[0] for vector in islice(batches, limit)]
                expected = reference[start : start + limit]
                assert got == [tokens for _, tokens in expected]
                assert counts == {
                    "documents": len({index for index, _ in expected}),
                    "tokens": sum(len(tokens) for _, tokens in expected),
                    "windows": len(expected),
                }


def test_excluded_prefix_never_materializes_tensors(monkeypatch):
    def records():
        yield CausalDocument([1, 2, 3, 4, 5, 6, 7])
        yield CausalDocument([8, 9, 10])
        raise AssertionError("Read beyond the last selected window")

    calls = []
    make = torch.tensor

    def record(data, **options):
        calls.append(data)
        return make(data, **options)

    monkeypatch.setattr(torch, "tensor", record)
    counts = {"documents": 0, "tokens": 0, "windows": 0}
    batch = next(_inputs(records(), 2, counts, start_window=5))
    assert calls == [[[10]]] and batch.tolist() == [[10]]
    assert batch.dtype == torch.long and batch.device.type == "cpu"
