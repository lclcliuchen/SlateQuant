import json
from copy import deepcopy
from math import exp

import numpy as np
import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    load_bundle,
    plan_projection_bindings,
    save_bundle,
)
from slatequant.causal import (
    CausalDocument,
    evaluate_calibrated_causal_lm,
    evaluate_causal_lm,
    iter_causal_windows,
)
from slatequant.model_calibration import LayerCalibrationOptions, calibrate_model


class IncrementLM(nn.Module):
    def __init__(self, vocabulary=5):
        super().__init__()
        self.vocabulary = vocabulary
        self.calls = []

    def forward(self, inputs):
        self.calls.append(inputs.tolist())
        logits = torch.full((*inputs.shape, self.vocabulary), -2.0, dtype=torch.float64)
        next_ids = ((inputs + 1) % self.vocabulary).unsqueeze(-1)
        return logits.scatter_(-1, next_ids, 2.0)


class TinyPrefixLM(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.embed = nn.Embedding(9, 8)
        self.projection = nn.Linear(8, 8)
        self.value = self.projection
        self.head = nn.Linear(8, 9)
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.uniform_(-0.5, 0.5, generator=rng)

    def forward(self, input_ids):
        hidden = self.embed(input_ids)
        lengths = torch.arange(1, hidden.shape[1] + 1).reshape(1, -1, 1)
        causal = hidden.cumsum(1) / lengths
        combined = self.projection(causal).tanh() + self.value(input=hidden) * 0.25
        return {"logits": self.head(combined)}


def _direct_reference(model, documents, context_size, stride):
    losses = []
    labels = []
    predictions = []
    with torch.no_grad():
        for ids, mask in documents:
            for target in range(1, len(ids)):
                if not mask[target]:
                    continue
                iteration = (
                    0
                    if target < context_size
                    else ((target - context_size) // stride + 1)
                )
                start = stride * iteration
                prefix = torch.tensor([ids[start:target]], dtype=torch.long)
                logits = model(prefix)["logits"][0, -1].numpy().astype(np.float64)
                lse = logits.max() + np.log(np.exp(logits - logits.max()).sum())
                label = ids[target]
                losses.append(lse - logits[label])
                predictions.append(int(np.argmax(logits)))
                labels.append(label)
    return np.asarray(losses), np.asarray(predictions), np.asarray(labels)


def test_streaming_windows_score_each_allowed_target_once_with_context_and_partial_tail():
    read = []

    def stream():
        for token in range(10):
            read.append(token)
            yield token

    permitted = [True, True, False, True, True, False, True, True, False, True]
    iterator = iter_causal_windows(
        CausalDocument(stream(), permitted),
        context_size=5,
        stride=2,
    )
    first = next(iterator)
    assert read == [0, 1, 2, 3, 4]
    second = next(iterator)
    assert read == [0, 1, 2, 3, 4, 5, 6]
    windows = [first, second, *iterator]
    assert [window.start for window in windows] == [0, 2, 4, 6]
    assert [window.prefix_tokens for window in windows] == [0, 3, 3, 3]
    assert [len(window.input_ids) for window in windows] == [5, 5, 5, 4]
    targets = [i for window in windows for i in window.input_ids[window.score_mask]]
    assert [int(item) for item in targets] == [1, 3, 4, 6, 7, 9]


@pytest.mark.parametrize(("context", "stride"), [(2, 1), (5, 1), (5, 4), (9, 3)])
def test_all_shifted_targets_occur_once_across_stride_extremes(context, stride):
    tokens = list(range(23))
    windows = list(iter_causal_windows(tokens, context_size=context, stride=stride))
    assert sum(
        len(window.input_ids) - window.prefix_tokens for window in windows
    ) == len(tokens)
    scored = [
        int(value)
        for window in windows
        for value in window.input_ids[window.score_mask]
    ]
    assert scored == tokens[1:]


def test_shifted_labels_reset_at_document_boundaries_and_skip_empty_scoring_windows():
    model = IncrementLM()
    result = evaluate_causal_lm(
        model,
        [
            CausalDocument(torch.tensor([0, 1, 2, 3, 4, 0]), torch.tensor([True] * 6)),
            [],
            [4],
            CausalDocument([2, 3, 4], np.array([False, False, True], dtype=np.bool_)),
            CausalDocument([3, 4], [True, False]),
        ],
        workload="increment",
        context_size=4,
        stride=2,
    )
    assert result["documents"] == 5 and result["windows"] == 5
    assert result["input_tokens"] == 12 and result["scored_tokens"] == 6
    assert result["scored_windows"] == 3
    assert result["model_input_tokens_per_variant"] == 11
    assert result["reused_context_tokens_per_variant"] == 2
    assert len(model.calls) == 3 and model.training
    expected = np.log1p(4 * np.exp(-4.0))
    assert result["dense"]["negative_log_likelihood"] == pytest.approx(6 * expected)
    assert result["dense"]["perplexity"] == pytest.approx(exp(expected))
    assert result["dense"]["top1_correct"] == 6


def test_window_limit_does_not_read_another_token_or_a_second_document():
    def tokens():
        yield from [0, 1, 2, 3]
        raise AssertionError("Consumed past the configured limit")

    def documents():
        yield tokens()
        raise AssertionError("Read a second document")

    result = evaluate_causal_lm(
        IncrementLM(),
        documents(),
        workload="bounded",
        context_size=4,
        max_windows=1,
    )
    assert result["windows"] == result["documents"] == 1
    assert result["input_tokens"] == 4 and result["scored_tokens"] == 3


def test_paired_local_lm_matches_independent_prefix_oracle_after_archive_roundtrip(
    tmp_path,
):
    model = TinyPrefixLM(91)
    model.value.eval()
    states = [module.training for module in model.modules()]
    rng = torch.Generator().manual_seed(43)
    calibration = [torch.randint(0, 9, (2, 7), generator=rng) for _ in range(3)]
    options = {
        "projection": LayerCalibrationOptions(
            group_size=4, keep=1, activation_mode="affine"
        ),
        "head": LayerCalibrationOptions(bits=8, group_size=4),
    }
    fitted = calibrate_model(model, options, calibration, max_rows=16, seed=17)
    path = tmp_path / "lm.sqpack"
    save_bundle(path, fitted.projections)
    restored = load_bundle(path)
    documents = [
        ([2, 6, 4, 1, 8, 8, 2, 0, 3, 5, 7], [True, False] + [True] * 9),
        ([7, 0, 4, 3, 2, 1, 0], [True] * 7),
    ]

    def adapter(module, window):
        assert window.input_ids.ndim == window.score_mask.ndim == 1
        return module(input_ids=window.input_ids.unsqueeze(0))

    result = evaluate_calibrated_causal_lm(
        model,
        restored,
        (CausalDocument(ids, mask) for ids, mask in documents),
        workload="held-out",
        context_size=5,
        stride=2,
        forward=adapter,
    )
    assert [module.training for module in model.modules()] == states
    assert model.projection is model.value and isinstance(model.projection, nn.Linear)
    dense = deepcopy(model).eval()
    compressed = deepcopy(model).eval()
    plan_projection_bindings(compressed, restored).apply()
    assert compressed.projection is compressed.value
    dense_losses, dense_ids, labels = _direct_reference(dense, documents, 5, 2)
    packed_losses, packed_ids, _ = _direct_reference(compressed, documents, 5, 2)
    assert result["scored_tokens"] == len(labels) == 15
    for mode, losses, predictions in (
        ("dense", dense_losses, dense_ids),
        ("packed", packed_losses, packed_ids),
    ):
        report = result[mode]
        assert report["negative_log_likelihood"] == pytest.approx(
            losses.sum(), abs=8e-7
        )
        assert report["perplexity"] == pytest.approx(exp(losses.mean()), abs=5e-7)
        assert report["top1_correct"] == np.count_nonzero(predictions == labels)
    comparison = result["comparison"]
    assert comparison["mean_abs_target_nll_delta"] == pytest.approx(
        np.abs(packed_losses - dense_losses).mean(),
        abs=5e-8,
    )
    assert comparison["top1_agreement_count"] == np.count_nonzero(
        packed_ids == dense_ids
    )
    dense_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in dense.parameters()
    )
    assert result["storage"]["dense_model"]["logical_tensor_bytes"] == dense_bytes
    assert result["storage"]["replaced_layers"]["projection"]["paths"] == [
        "projection",
        "value",
    ]
    assert result["storage"]["packed_model"]["logical_tensor_bytes"] < dense_bytes


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (CausalDocument([0, 1], [True]), "Score mask length"),
        (CausalDocument([0], [True, False]), "Score mask length"),
        (CausalDocument([0, 1], [True, 1]), "entries must be Boolean"),
        ([-1, 0], "nonnegative int64"),
        ([0, True], "Token ID must be an integer"),
        (torch.ones(1, 2, dtype=torch.long), "must be one-dimensional"),
        ([0, 1 << 63], "nonnegative int64"),
    ],
)
def test_invalid_token_and_mask_streams(document, message):
    with pytest.raises(ValueError, match=message):
        list(iter_causal_windows(document, context_size=3))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"context_size": 1}, "at least two"),
        ({"context_size": 4, "stride": 4}, "smaller than context"),
        ({"context_size": 4, "stride": 0}, "Stride must be positive"),
        ({"context_size": 4, "max_windows": False}, "Window limit must be an integer"),
        ({"context_size": 4, "workload": " "}, "nonempty name"),
    ],
)
def test_invalid_geometry_and_workload(options, message):
    options = {"workload": "test", **options}
    with pytest.raises(ValueError, match=message):
        evaluate_causal_lm(IncrementLM(), [[0, 1]], **options)


def test_empty_and_masked_corpora_have_no_scored_targets():
    for documents in ([], [[]], [[0], [1]], [CausalDocument([0, 1], [True, False])]):
        model = IncrementLM()
        with pytest.raises(ValueError, match="requires at least one scored"):
            evaluate_causal_lm(model, documents, workload="zero", context_size=4)
        assert not model.calls and model.training


def test_invalid_selected_logits_labels_and_independent_window_args():
    model = IncrementLM()
    for output, message in (
        (lambda _: torch.zeros(2, 5), "floating shape"),
        (lambda _: torch.zeros(1, 2, 1), "outside.*vocabulary"),
        (lambda _: torch.full((1, 2, 5), torch.inf), "scored positions must be finite"),
    ):
        with pytest.raises(ValueError, match=message):
            evaluate_causal_lm(
                model, [[0, 1]], workload="bad", context_size=3, output=output
            )
    assert model.training

    def forward(module, window):
        logits = module(window.input_ids.unsqueeze(0))
        window.input_ids.fill_(4)
        window.score_mask.fill_(False)
        # The last position never contributes to a shifted prediction.
        logits[:, -1] = float("nan")
        return logits

    result = evaluate_causal_lm(
        model, [[0, 1]], workload="copies", context_size=3, forward=forward
    )
    assert result["scored_tokens"] == result["dense"]["top1_correct"] == 1


def test_overflowing_perplexity_preserves_finite_nll_and_serializes():
    def logits(_, window):
        return torch.tensor([[[0.0, 10000.0]]], dtype=torch.float64).repeat(
            1, len(window.input_ids), 1
        )

    result = evaluate_causal_lm(
        IncrementLM(),
        [[1, 0, 0]],
        workload="extreme",
        context_size=3,
        forward=logits,
    )
    dense = result["dense"]
    assert dense["negative_log_likelihood"] == 20000
    assert dense["mean_negative_log_likelihood"] == 10000
    assert dense["perplexity"] is None and dense["perplexity_overflow"]
    json.dumps(result, allow_nan=False)


def test_paired_vocabulary_disagreement_restores_original_model():
    model = TinyPrefixLM(91)
    head = PackedProjection.from_linear(model.head, group_size=4)

    def logits(module, window):
        logits = module(window.input_ids.unsqueeze(0))["logits"]
        return logits[..., :-1] if isinstance(module.head, PackedProjection) else logits

    with pytest.raises(ValueError, match="same vocabulary"):
        evaluate_calibrated_causal_lm(
            model,
            {"head": head},
            [[0, 1]],
            context_size=3,
            workload="vocab",
            forward=logits,
        )
    assert model.training and isinstance(model.head, nn.Linear)
