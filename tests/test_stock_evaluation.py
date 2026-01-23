import argparse
import io
import json
from copy import deepcopy
from math import exp, fsum, log

import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    TokenSplit,
    _stock_inputs,
    _token_records,
    inspect_stock_model,
    plan_projection_bindings,
    save_model_checkpoint,
    save_sharded_model_checkpoint,
    save_stock_model,
    split_token_documents,
)
from slatequant.causal import CausalDocument, compare_causal_lm
from slatequant.stock_evaluation import (
    add_stock_evaluation_command,
    iter_stock_token_documents,
    score_stock_checkpoint,
)

_CONTEXT = 5
_STRIDE = 2
_DOCUMENTS = [
    ([2, 11, 4, 18, 7, 13, 20, 25], [True, True, False, True, True, False, True, True]),
    ([8, 17, 3], [True, True, False]),
]


def _fixture(family, **overrides):
    stock = pytest.importorskip("transformers")
    common = dict(vocab_size=37, pad_token_id=0, tie_word_embeddings=True)
    torch.manual_seed(27729)
    if family == "gpt2":
        config = stock.GPT2Config(
            n_embd=16, n_layer=1, n_head=2, n_positions=24, **common, **overrides
        )
        return stock.GPT2LMHeadModel(config).eval(), "transformer.h.0.attn.c_attn"
    settings = {
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 24,
        "sliding_window": 4,
        **common,
        **overrides,
    }
    config = stock.MistralConfig(**settings)
    return stock.MistralForCausalLM(config).eval(), "model.layers.0.self_attn.o_proj"


def _files(tmp_path, family="gpt2", storage="file"):
    dense, layer = _fixture(family)
    packed = deepcopy(dense)
    projection = PackedProjection.from_linear(
        packed.get_submodule(layer),
        bits=4,
        group_size=8,
        activation_mode="affine",
        activation_bits=4,
        residual_columns=(1, 7),
    )
    plan_projection_bindings(packed, {layer: projection}).apply()
    archive, config, documents = [
        tmp_path / name for name in ("model.qmc", "config.json", "corpus.jsonl")
    ]
    if storage == "shards":
        save_sharded_model_checkpoint(archive, packed, max_shard_bytes=509)
    else:
        save_model_checkpoint(archive, packed)
    packed.config.to_json_file(config)
    documents.write_text(
        "\n".join(
            json.dumps({"tokens": tokens, "score_mask": mask})
            for tokens, mask in _DOCUMENTS
        )
        + "\n"
    )
    return dense, packed, (archive, config, documents)


def _stock_loader(monkeypatch, model, path):
    from slatequant import stock_import

    save_stock_model(path, model)
    original = stock_import.load_verified_stock_model
    calls = []

    def load(
        directory, *, max_template_bytes, max_tensor_bytes, expected_model_sha256=None
    ):
        calls.append((directory, max_template_bytes, max_tensor_bytes))
        assert directory == path
        restored, identity = original(
            directory,
            max_template_bytes=max_template_bytes,
            max_tensor_bytes=max_tensor_bytes,
            expected_model_sha256=expected_model_sha256,
        )
        assert restored is not model
        return restored, identity

    monkeypatch.setattr(stock_import, "load_verified_stock_model", load)
    return calls


@torch.no_grad()
def _prefix_reference(model):
    losses, predictions, labels = [], [], []
    for tokens, mask in _DOCUMENTS:
        for target in range(1, len(tokens)):
            if not mask[target]:
                continue
            window = 0 if target < _CONTEXT else 1 + (target - _CONTEXT) // _STRIDE
            batch = torch.tensor([tokens[window * _STRIDE : target]])
            row = (
                model(
                    input_ids=batch,
                    attention_mask=torch.ones_like(batch),
                    use_cache=False,
                    return_dict=True,
                )
                .logits[0, -1]
                .double()
                .tolist()
            )
            peak = max(row)
            losses.append(
                peak
                + log(fsum(exp(value - peak) for value in row))
                - row[tokens[target]]
            )
            predictions.append(row.index(peak))
            labels.append(tokens[target])
    return losses, predictions, labels


def _assert_metrics(report, reference):
    losses, predictions, labels = reference
    assert report["scored_tokens"] == len(labels) == 6
    assert report["negative_log_likelihood"] == pytest.approx(fsum(losses), abs=1e-6)
    assert report["perplexity"] == pytest.approx(
        exp(fsum(losses) / len(labels)), rel=1e-7
    )
    assert report["top1_correct"] == sum(
        got == token for got, token in zip(predictions, labels, strict=True)
    )


@pytest.mark.parametrize("family,storage", [("gpt2", "file"), ("mistral", "shards")])
def test_saved_checkpoint_matches_independent_prefix_oracle(
    tmp_path, monkeypatch, family, storage
):
    dense, packed, paths = _files(tmp_path, family, storage)
    reference_dir = tmp_path / "reference"
    calls = _stock_loader(monkeypatch, dense, reference_dir)
    kwargs = dict(
        workload="held-out",
        context_size=_CONTEXT,
        stride=_STRIDE,
        max_shard_bytes=509,
        max_template_bytes=1_000_000,
        max_tensor_bytes=1_000_000,
    )
    standalone = score_stock_checkpoint(*paths, **kwargs)
    paired = score_stock_checkpoint(*paths, reference=reference_dir, **kwargs)
    assert calls == [(reference_dir, 1_000_000, 1_000_000)]
    assert standalone["model_type"] == paired["model_type"] == family
    assert standalone["attention_implementation"] == packed.config._attn_implementation
    assert paired["attention_implementation"] == dense.config._attn_implementation
    assert "dense" not in standalone and "comparison" not in standalone
    assert "dense_model" not in standalone["storage"]
    assert standalone["storage"]["packed_model"] == paired["storage"]["packed_model"]
    assert standalone["packed"] == paired["packed"]
    counters = {
        "documents": 2,
        "windows": 4,
        "input_tokens": 11,
        "scored_tokens": 6,
        "model_input_tokens_per_variant": 17,
        "reused_context_tokens_per_variant": 6,
        "peak_window_tokens": 5,
    }
    assert {key: paired[key] for key in counters} == counters
    expected_dense, expected_packed = (
        _prefix_reference(dense),
        _prefix_reference(packed),
    )
    _assert_metrics(paired["dense"], expected_dense)
    _assert_metrics(paired["packed"], expected_packed)
    difference = [
        packed_loss - dense_loss
        for packed_loss, dense_loss in zip(
            expected_packed[0], expected_dense[0], strict=True
        )
    ]
    assert paired["comparison"]["mean_nll_delta"] == pytest.approx(
        fsum(difference) / 6, abs=1e-7
    )
    assert paired["comparison"]["mean_abs_target_nll_delta"] == pytest.approx(
        fsum(map(abs, difference)) / 6,
        abs=1e-7,
    )
    assert paired["comparison"]["top1_agreement_count"] == sum(
        a == b for a, b in zip(expected_dense[1], expected_packed[1], strict=True)
    )
    json.dumps(paired, allow_nan=False)


@pytest.mark.parametrize(
    "family,changes,field",
    [
        ("mistral", {"sliding_window": 3}, "sliding_window"),
        ("mistral", {"rope_theta": 30_000.0}, "rope_theta"),
        ("gpt2", {"scale_attn_weights": False}, "scale_attn_weights"),
        ("gpt2", {"attn_implementation": "eager"}, "attention_implementation"),
    ],
)
def test_reference_preflights_inference_configuration_before_corpus(
    tmp_path, monkeypatch, family, changes, field
):
    _, _, paths = _files(tmp_path, family)
    reference, _ = _fixture(family, **changes)
    directory = tmp_path / "dense"
    _stock_loader(monkeypatch, reference, directory)

    def unexpected_corpus(*args, **kwargs):
        raise AssertionError("Read corpus with an incompatible reference")

    monkeypatch.setattr(_stock_inputs, "iter_stock_token_documents", unexpected_corpus)
    with pytest.raises(ValueError, match=f"inference configurations differ.*{field}"):
        score_stock_checkpoint(
            *paths, workload="mismatch", context_size=5, reference=directory
        )


@pytest.mark.parametrize(
    "record,limit,error",
    [
        (b'{"tokens":[1,2],"tokens":[1,2]}', 10, "JSON contains duplicate"),
        (b'{"tokens":[1,2],"score_mask":[true,1]}', 10, "Boolean"),
        (b"[true,2]", 10, "nonnegative int64"),
        (b"[1,2,9223372036854775808]", 10, "nonnegative int64"),
        (b"[1,2,3]", 2, "token limit"),
        (b'{"tokens":[1,2],"score_mask":null}', 10, "JSON array"),
    ],
)
def test_invalid_records_report_physical_line(tmp_path, record, limit, error):
    tokens = tmp_path / "tokens.jsonl"
    tokens.write_bytes(b"\n" + record + b"\n")
    with pytest.raises(ValueError, match=f"JSONL line 2.*{error}"):
        list(iter_stock_token_documents(tokens, max_document_tokens=limit))
    with pytest.raises(ValueError, match="JSONL line 2 exceeds its byte limit"):
        list(iter_stock_token_documents(tokens, max_line_bytes=2))


@pytest.mark.parametrize(
    "record",
    [
        [37],
        {"tokens": [2, 37], "score_mask": [False, False]},
        [1, 2, 3, 4, 5, 37],
    ],
)
def test_vocabulary_validation_covers_unscored_tokens_and_unconsumed_windows(
    tmp_path, record
):
    _, _, (archive, config, tokens) = _files(tmp_path)
    tokens.write_text(json.dumps(record) + "\n[1,2]\n")
    with pytest.raises(
        ValueError, match="JSONL line 1.*outside the model vocabulary of 37"
    ):
        score_stock_checkpoint(
            archive,
            config,
            tokens,
            workload="masked",
            context_size=5,
            max_windows=1,
        )


def test_window_limit_never_requests_second_jsonl_record(tmp_path, monkeypatch):
    _, _, paths = _files(tmp_path)

    class Counted(io.BytesIO):
        def __init__(self):
            super().__init__(b"[1,2,3,4,5,6]\ninvalid JSON\n")
            self.reads = 0

        def readline(self, limit):
            self.reads += 1
            assert self.reads == 1 and limit == 65
            return super().readline(limit)

    stream = Counted()
    monkeypatch.setattr(
        _token_records, "open", lambda path, mode: stream, raising=False
    )
    report = score_stock_checkpoint(
        *paths,
        workload="bounded",
        context_size=5,
        stride=2,
        max_windows=1,
        max_line_bytes=64,
    )
    assert stream.closed and stream.reads == 1
    assert report["documents"] == report["windows"] == 1
    assert report["input_tokens"] == 5 and report["scored_tokens"] == 4


@pytest.mark.parametrize("limit", [None, 103, 65536])
def test_cli_handler_reports_stock_checkpoint_without_reference(
    tmp_path, capsys, limit
):
    _, _, paths = _files(tmp_path)
    parser = argparse.ArgumentParser()
    add_stock_evaluation_command(parser.add_subparsers(required=True))
    args = parser.parse_args(
        [
            "score-stock",
            *map(str, paths),
            "--workload",
            "cli",
            "--context-size",
            "5",
            "--stride",
            "2",
            "--max-windows",
            "1",
            *([] if limit is None else ["--max-logit-bytes", str(limit)]),
        ]
    )
    args.handler(args)
    report = json.loads(capsys.readouterr().out)
    assert report["windows"] == 1 and report["packed"]["scored_tokens"] == 3
    if limit is None:
        assert "logit_blocks" not in report
    else:
        assert report["logit_blocks"]["max_logit_bytes"] == limit
        assert report["logit_blocks"]["projected_rows"] == 3
        assert report["logit_blocks"]["peak_logit_bytes"] <= limit


@pytest.mark.parametrize("fails", [False, True])
def test_loaded_pair_isolates_windows_and_restores_both_model_modes(fails):
    dense, packed = nn.Sequential(nn.Identity()), nn.Sequential(nn.Identity())
    dense[0].eval()
    packed.eval()
    packed[0].train()
    states = [
        [module.training for module in model.modules()] for model in (dense, packed)
    ]
    calls = []

    def forward(model, window):
        assert window.input_ids.tolist() == [1, 2, 3]
        assert not any(module.training for module in model.modules())
        calls.append(model)
        window.input_ids.fill_(0)
        vocab = 4 if not (fails and model is packed) else 5
        return torch.zeros((1, 3, vocab), dtype=torch.float32)

    arguments = (
        dense,
        packed,
        [CausalDocument([1, 2, 3], [True, True, True])],
    )
    options = dict(workload="states", context_size=3, forward=forward)
    if fails:
        with pytest.raises(ValueError, match="same vocabulary"):
            compare_causal_lm(*arguments, **options)
    else:
        report = compare_causal_lm(*arguments, **options)
        assert report["comparison"]["top1_agreement_count"] == 2
        assert report["comparison"]["mean_nll_delta"] == 0
    assert calls == [dense, packed]
    assert [
        [module.training for module in model.modules()] for model in (dense, packed)
    ] == states


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_score_reports_selected_attention_after_checkpoint_loading(tmp_path, attention):
    _, _, (weights, config, documents) = _files(tmp_path)
    settings = json.loads(config.read_bytes())
    settings["attn_implementation"] = attention
    config.write_text(json.dumps(settings), encoding="utf-8")
    result = score_stock_checkpoint(
        weights, config, documents, workload="decoder-config", context_size=5
    )
    assert result["attention_implementation"] == attention


@pytest.mark.parametrize("family,storage", [("gpt2", "file"), ("mistral", "shards")])
@pytest.mark.parametrize("paired", [False, True])
def test_bounded_score_visits_only_target_states_and_matches_full_model(
    tmp_path, monkeypatch, family, storage, paired
):
    dense, _, paths = _files(tmp_path, family, storage)
    reference = tmp_path / "reference" if paired else None
    if paired:
        _stock_loader(monkeypatch, dense, reference)
    settings = dict(
        workload="sparse-answers",
        context_size=_CONTEXT,
        stride=_STRIDE,
        max_shard_bytes=509,
        reference=reference,
    )
    expected = score_stock_checkpoint(*paths, **settings)
    assert "logit_blocks" not in expected
    for limit in (72, 960, 1 << 20):
        report = score_stock_checkpoint(*paths, **settings, max_logit_bytes=limit)
        blocks = report.pop("logit_blocks")
        assert blocks["max_logit_bytes"] == limit
        assert blocks["peak_logit_bytes"] <= limit
        assert blocks["projected_rows"] == report["scored_tokens"] * (
            2 if paired else 1
        )
        assert blocks["head_blocks"] >= report["scored_windows"] * (2 if paired else 1)
        for key in ("dense", "packed", "comparison"):
            if key in expected:
                current = report.pop(key)
                for metric, value in expected[key].items():
                    if isinstance(value, float):
                        assert current[metric] == pytest.approx(
                            value, abs=1e-6, rel=1e-6
                        )
                    else:
                        assert current[metric] == value
        assert report == {
            k: v
            for k, v in expected.items()
            if k not in ("dense", "packed", "comparison")
        }


@pytest.mark.parametrize("invalid", [11, 0, -1, 16.0, True])
def test_invalid_logit_budget_fails_before_opening_any_files(invalid):
    with pytest.raises(ValueError, match="Logit"):
        score_stock_checkpoint(
            "model",
            "config",
            "text",
            workload="bounded",
            context_size=16,
            max_logit_bytes=invalid,
        )


def test_token_reader_handles_limits_beyond_native_file_sizes(tmp_path):
    path = tmp_path / "large-limit.jsonl"
    path.write_bytes(b"\n[1,2,3]\n")
    records = iter_stock_token_documents(path, max_line_bytes=1 << 128)
    assert list(records) == [CausalDocument([1, 2, 3])]


def test_incremental_token_reader_uses_physical_lines_and_keeps_stream_open():
    stream = io.BytesIO(b'\r\n[1,2]\n\n{"tokens":[9],"tokens":[]}\n')
    records = _token_records._token_records(stream, 64, 10, 8)
    assert next(records).tokens == [1, 2]
    assert stream.tell() == len(b"\r\n[1,2]\n")
    with pytest.raises(ValueError, match="JSONL line 4"):
        next(records)
    assert not stream.closed


def _split_inputs(tmp_path):
    _, _, (weights, config, raw) = _files(tmp_path)
    raw.write_bytes(b"[1,2]\n[12,2]\n[0,2]\n[1,23]\n")
    folder = tmp_path / "split"
    report = split_token_documents(
        raw, folder, split=TokenSplit(fit=9, ranking=0, seed=23313), vocabulary_size=37
    )
    return weights, config, folder, report


@pytest.mark.parametrize("limit", [None, 400])
def test_scoring_a_verified_split_reads_only_held_out_targets(tmp_path, limit):
    weights, config, folder, report = _split_inputs(tmp_path)
    options = dict(workload="evaluation", context_size=4, max_logit_bytes=limit)
    plain = score_stock_checkpoint(weights, config, folder / "heldout.jsonl", **options)
    verified = score_stock_checkpoint(
        weights,
        config,
        token_split=folder,
        expected_split_sha256=report.sha256,
        **options,
    )
    assert verified.pop("token_split_role") == "held_out"
    assert verified.pop("token_split_sha256") == report.sha256
    assert verified == plain
    assert verified["scored_tokens"] == report.outputs.held_out.scored_tokens == 2


def test_scorer_rechecks_fit_files_even_when_only_scoring_one_window(tmp_path):
    weights, config, folder, _ = _split_inputs(tmp_path)
    (folder / "fit.jsonl").write_bytes(b"[0,2]\n[1,2]\n")
    with pytest.raises(ValueError, match="bytes or counts differ for fit"):
        score_stock_checkpoint(
            weights,
            config,
            token_split=folder,
            workload="eval",
            context_size=4,
            max_windows=1,
        )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"documents": "a", "token_split": "b"},
        {"documents": "a", "expected_split_sha256": "c" * 64},
    ],
)
def test_scorer_rejects_ambiguous_sources_before_loading(options):
    with pytest.raises(ValueError, match="token split"):
        score_stock_checkpoint(
            "absent", "unknown", workload="test", context_size=16, **options
        )


def test_score_cli_accepts_and_enforces_split_limits(tmp_path, capsys):
    weights, config, folder, split = _split_inputs(tmp_path)
    parser = argparse.ArgumentParser()
    add_stock_evaluation_command(parser.add_subparsers(required=True))
    base = [
        "score-stock",
        str(weights),
        str(config),
        "--token-split",
        str(folder),
        "--workload",
        "test",
        "--context-size",
        "4",
        "--max-logit-bytes",
        "128",
    ]
    for option, message in (
        (["--expect-split-sha256", "a" * 64], "Manifest SHA"),
        (["--max-split-bytes", "12"], "combined output"),
    ):
        args = parser.parse_args(base + option)
        with pytest.raises(ValueError, match=message):
            args.handler(args)
        assert not capsys.readouterr().out

    args = parser.parse_args(base + ["--expect-split-sha256", split.sha256])
    args.handler(args)
    result = json.loads(capsys.readouterr().out)
    assert result["token_split_role"] == "held_out"
    assert result["token_split_sha256"] == split.sha256
    assert result["scored_tokens"] == 2
    assert result["logit_blocks"]["peak_logit_bytes"] <= 128


@pytest.mark.parametrize(
    "options, message",
    [
        ({"max_split_bytes": 0}, "output byte limit"),
        ({"expected_split_sha256": "invalid"}, "Manifest SHA-256"),
        ({"max_line_bytes": True}, "JSONL line byte limit"),
        ({"max_document_tokens": 3.5}, "token limit"),
    ],
)
def test_split_constraints_are_checked_before_loading_weights(options, message):
    with pytest.raises(ValueError, match=message):
        score_stock_checkpoint(
            "absent",
            "unknown",
            token_split="folder",
            workload="bounds",
            context_size=16,
            **options,
        )


@pytest.mark.parametrize("storage", ["file", "shards"])
def test_paired_scores_reject_valid_but_unexpected_sources_before_reading_tokens(
    tmp_path, storage
):
    dense, _, paths = _files(tmp_path, "gpt2", storage)
    reference = tmp_path / "origin"
    save_stock_model(reference, dense)
    options = dict(workload="validation", context_size=5, reference=reference)
    initial = score_stock_checkpoint(*paths, **options)
    identity = inspect_stock_model(reference, verify_weights=True)["model_sha256"]
    assert identity == initial["reference_sha256"]
    required = dict(
        expected_checkpoint_sha256=initial["checkpoint_sha256"],
        expected_reference_sha256=identity,
    )
    assert score_stock_checkpoint(*paths, **options, **required) == initial

    paths[2].unlink()
    with pytest.raises(ValueError, match="Checkpoint SHA-256"):
        score_stock_checkpoint(*paths, **options, expected_checkpoint_sha256="0" * 64)
    changed = tmp_path / "changed"
    with torch.no_grad():
        dense.get_input_embeddings().weight[0].add_(1)
    save_stock_model(changed, dense)
    with pytest.raises(ValueError, match="Stock model SHA-256"):
        score_stock_checkpoint(
            *paths, workload="validation", context_size=5, reference=changed, **required
        )


@pytest.mark.parametrize(
    "options,message",
    [
        ({"expected_checkpoint_sha256": "0" * 63}, "lowercase checkpoint"),
        ({"expected_reference_sha256": "1" * 64}, "requires a reference"),
        (
            {"expected_reference_sha256": "A" * 64, "reference": "missing"},
            "lowercase stock model",
        ),
    ],
)
def test_score_weight_constraints_precede_configuration_io(options, message):
    with pytest.raises(ValueError, match=message):
        score_stock_checkpoint(
            "missing", "missing", "missing", workload="check", context_size=4, **options
        )


def test_score_cli_checks_both_weight_pins_before_reporting(tmp_path, capsys):
    from slatequant.cli import main

    dense, _, paths = _files(tmp_path, "gpt2", "shards")
    directory = tmp_path / "stock"
    save_stock_model(directory, dense)
    args = [
        "score-stock",
        *map(str, paths),
        "--context-size",
        "5",
        "--workload",
        "paired",
        "--reference",
        str(directory),
        "--max-logit-bytes",
        "512",
    ]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    pins = [
        "--expect-checkpoint-sha256",
        report["checkpoint_sha256"],
        "--expect-reference-sha256",
        report["reference_sha256"],
    ]
    assert main([*args, *pins]) == 0
    assert json.loads(capsys.readouterr().out) == report
    for index, label in [(1, "Checkpoint SHA-256"), (3, "Stock model SHA-256")]:
        bad = pins.copy()
        bad[index] = "a" * 64
        with pytest.raises(SystemExit) as error:
            main([*args, *bad])
        result = capsys.readouterr()
        assert error.value.code == 2 and not result.out and label in result.err


@torch.no_grad()
def _independent_variation(dense, packed):
    expected = []
    for doc, (tokens, mask) in enumerate(_DOCUMENTS, 1):
        for position in range(1, len(tokens)):
            if not mask[position]:
                continue
            start = max(0, 1 + (position - _CONTEXT) // _STRIDE) * _STRIDE
            prefix = torch.tensor([tokens[start:position]])
            p, q = [
                model(input_ids=prefix, use_cache=False)
                .logits[0, -1]
                .double()
                .softmax(-1)
                for model in (dense, packed)
            ]
            expected.append(
                (
                    float((p - q).abs().sum() / 2),
                    {"document": doc, "target": position, "window_start": start},
                )
            )
    return expected


@pytest.mark.parametrize("family,storage", [("gpt2", "file"), ("mistral", "shards")])
def test_paired_distribution_matches_independent_prefix_distributions(
    tmp_path, family, storage
):
    dense, packed, paths = _files(tmp_path, family, storage)
    reference = tmp_path / "source"
    save_stock_model(reference, dense)
    oracle = _independent_variation(dense, packed)
    expected_peak, where = max(oracle, key=lambda item: item[0])
    options = dict(
        workload="texts", context_size=_CONTEXT, stride=_STRIDE, reference=reference
    )
    ordinary = score_stock_checkpoint(*paths, **options)
    assert "distribution" not in ordinary
    for limit in (None, 144):
        report = score_stock_checkpoint(
            *paths, **options, compare_distributions=True, max_logit_bytes=limit
        )
        metrics = report.pop("distribution")
        counters = report.pop("logit_blocks")
        assert counters["max_logit_bytes"] == (limit or 4 << 20)
        assert counters["peak_logit_bytes"] <= counters["max_logit_bytes"]
        assert metrics["scored_tokens"] == report["scored_tokens"] == len(oracle)
        assert counters["projected_rows"] == len(oracle) * (4 if limit else 2)
        total = metrics["total_variation"]
        assert total["mean"] == pytest.approx(
            fsum(v for v, _ in oracle) / len(oracle), abs=5e-7
        )
        assert total["maximum"] == pytest.approx(expected_peak, abs=5e-7)
        assert total["first_maximum"] == where
        for key in ("dense", "packed"):
            assert report[key]["perplexity"] == pytest.approx(
                ordinary[key]["perplexity"], rel=1e-6
            )
            assert report[key]["top1_correct"] == ordinary[key]["top1_correct"]


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"compare_distributions": 1}, "boolean"),
        ({"compare_distributions": True}, "dense reference"),
        (
            {
                "compare_distributions": True,
                "reference": "absent",
                "max_logit_bytes": 23,
            },
            "at least 24",
        ),
    ],
)
def test_distribution_options_checked_before_model_access(settings, match):
    with pytest.raises(ValueError, match=match):
        score_stock_checkpoint(
            "absent", "absent", "absent", workload="test", context_size=8, **settings
        )


def test_score_cli_full_distribution_respects_logit_limit(tmp_path, capsys):
    from slatequant.cli import main

    dense, _, paths = _files(tmp_path)
    directory = tmp_path / "dense"
    save_stock_model(directory, dense)
    args = [
        "score-stock",
        *map(str, paths),
        "--workload",
        "decoder",
        "--context-size",
        "5",
        "--compare-distributions",
    ]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    failure = capsys.readouterr()
    assert "dense reference" in failure.err and not failure.out

    args.extend(["--reference", str(directory)])
    assert main(args) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["logit_blocks"]["max_logit_bytes"] == 4 << 20
    assert main([*args, "--max-logit-bytes", "24"]) == 0
    tiled = json.loads(capsys.readouterr().out)
    assert tiled["logit_blocks"]["peak_logit_bytes"] == 24
    assert tiled["distribution"]["scored_tokens"] == 6
    assert tiled["logit_blocks"]["head_blocks"] == 6 * 4 * 37
    for metric in (
        "dense_to_packed_kl",
        "packed_to_dense_kl",
        "squared_hellinger",
        "total_variation",
        "max_probability_delta",
    ):
        assert tiled["distribution"][metric]["mean"] == pytest.approx(
            full["distribution"][metric]["mean"], abs=1e-7
        )


@pytest.mark.parametrize("family", ["gpt2", "mistral"])
def test_distribution_skips_masked_windows_and_reuses_decoder_states(
    tmp_path, monkeypatch, family
):
    dense, _, paths = _files(tmp_path, family, "shards")
    reference = tmp_path / "reference"
    save_stock_model(reference, dense)
    hidden_class = type(dense.base_model)
    original = hidden_class.forward
    calls = []

    def observe(model, *args, **kwargs):
        calls.append((id(model), kwargs["input_ids"].tolist()))
        return original(model, *args, **kwargs)

    monkeypatch.setattr(hidden_class, "forward", observe)
    # Entire document 1 and the first window of document 2 supply no targets.
    paths[2].write_text(
        json.dumps({"tokens": [1, 2], "score_mask": [True, False]})
        + "\n"
        + json.dumps(
            {
                "tokens": [3, 4, 5, 6, 7, 8, 9, 10],
                "score_mask": [False] * 6 + [True, True],
            }
        )
        + "\n"
        + "must not read the suffix\n"
    )
    result = score_stock_checkpoint(
        *paths,
        context_size=5,
        stride=2,
        workload="suffix",
        reference=reference,
        compare_distributions=True,
        max_windows=3,
        max_logit_bytes=24,
    )
    assert result["documents"] == 2 and result["windows"] == 3
    assert result["scored_windows"] == result["scored_tokens"] == 1
    assert result["logit_blocks"]["head_blocks"] == 4 * 37
    assert len(calls) == 2 and calls[0][0] != calls[1][0]
    assert calls[0][1] == calls[1][1] == [[5, 6, 7, 8, 9]]
    for name, summary in result["distribution"].items():
        if name != "scored_tokens":
            assert summary["mean"] == summary["maximum"]
            assert summary["first_maximum"] == {
                "document": 2,
                "window_start": 2,
                "target": 6,
            }


def test_distribution_report_binds_heldout_role_and_both_weight_identities(tmp_path):
    weights, config, folder, split = _split_inputs(tmp_path)
    reference = tmp_path / "reference"
    dense, _ = _fixture("gpt2")
    save_stock_model(reference, dense)
    settings = dict(
        workload="evaluation",
        context_size=4,
        reference=reference,
        compare_distributions=True,
        max_logit_bytes=240,
    )
    unpinned = score_stock_checkpoint(
        weights, config, folder / "heldout.jsonl", **settings
    )
    pinned = dict(
        expected_checkpoint_sha256=unpinned["checkpoint_sha256"],
        expected_reference_sha256=unpinned["reference_sha256"],
        token_split=folder,
        expected_split_sha256=split.sha256,
    )
    result = score_stock_checkpoint(weights, config, **settings, **pinned)
    assert result.pop("token_split_role") == "held_out"
    assert result.pop("token_split_sha256") == split.sha256
    assert result == unpinned
    assert (
        result["distribution"]["scored_tokens"] == split.outputs.held_out.scored_tokens
    )
    # Even a prefix run validates the files that are excluded from scoring.
    fit = folder / "fit.jsonl"
    original = fit.read_bytes()
    changed = b"".join(reversed(original.splitlines(keepends=True)))
    assert changed != original and len(changed) == len(original)
    fit.write_bytes(changed)
    with pytest.raises(ValueError, match="bytes or counts differ for fit"):
        score_stock_checkpoint(weights, config, **settings, **pinned, max_windows=1)
