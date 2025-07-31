"""Score saved stock QUIK checkpoints on local token documents."""

import json
from contextlib import ExitStack, closing
from pathlib import Path

import torch

from ._logit_blocks import _HeadScorer
from ._token_records import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
    _record_limits,
    _token_records,
)
from .causal import (
    _evaluate_windows,
    _window_scorer,
    _window_sizes,
)
from .checkpoint import (
    _DEFAULT_TENSOR_LIMIT,
    _load_owned_model_checkpoint,
    _metadata,
    _model_architecture,
)
from .generation import _configuration
from .model_calibration import _positive_integer
from .split_validation import open_token_split
from .text_cli import _split_arguments
from .text_preparation import _DEFAULT_OUTPUT_BYTES
from .transformers_cli import (
    _CONFIG_LIMIT,
    _TEMPLATE_LIMIT,
    _build_template,
    _json_file,
    _stock_config,
)


def iter_stock_token_documents(
    path,
    *,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
    vocabulary_size=None,
):
    """Read bounded JSONL records with optional token masks.

    The vocabulary limit applies to every token in each consumed record.
    """
    limits = _record_limits(max_line_bytes, max_document_tokens, vocabulary_size)
    with open(path, "rb") as stream:
        yield from _token_records(stream, *limits)


def stock_causal_forward(model, window):
    """Run one stock causal window on CPU with fresh positions and no cache."""
    inputs = window.input_ids.unsqueeze(0)
    if int(inputs.max()) >= model.config.vocab_size:
        raise ValueError("Token ID is outside the model vocabulary")
    return model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        use_cache=False,
        return_dict=True,
    )


def _check_reference(dense, packed, context_size):
    reference = _model_architecture(dense)
    expected = _model_architecture(packed)
    if reference is None or expected is None:
        raise ValueError(
            "Reference scoring requires supported stock model architectures"
        )
    if reference["name"] != expected["name"]:
        raise ValueError("Reference and QUIK models have different stock model types")
    if reference["vocab_size"] != expected["vocab_size"]:
        raise ValueError("Reference and QUIK models have different vocabulary sizes")
    reference_context = reference["max_position_embeddings"]
    if context_size > reference_context:
        raise ValueError(
            f"Context size exceeds the reference context limit of {reference_context}"
        )
    reference["attention_implementation"] = dense.config._attn_implementation
    expected["attention_implementation"] = packed.config._attn_implementation
    changed = sorted(
        key
        for key in reference.keys() | expected.keys()
        if _metadata(reference.get(key)) != _metadata(expected.get(key))
    )
    if changed:
        raise ValueError(
            "Reference and QUIK model inference configurations differ for "
            + ", ".join(changed)
        )


def _load_score_pair(
    checkpoint,
    config,
    reference,
    context_size,
    *,
    max_template_bytes,
    max_tensor_bytes,
    max_shard_bytes,
):
    """Check the requested context before allocating a matching reference model."""
    template_limit = _positive_integer(max_template_bytes, "Template tensor byte limit")
    tensor_limit = _positive_integer(max_tensor_bytes, "Checkpoint tensor byte limit")
    if max_shard_bytes is not None:
        max_shard_bytes = _positive_integer(
            max_shard_bytes, "Checkpoint shard byte limit"
        )
    model_class, model_config = _stock_config(
        _json_file(Path(config), _CONFIG_LIMIT, "model configuration")
    )
    geometry = _configuration(model_config, 4)
    if context_size > geometry.context:
        raise ValueError(
            f"Context size exceeds the model context limit of {geometry.context}"
        )
    packed = _load_owned_model_checkpoint(
        checkpoint,
        lambda: _build_template(model_class, model_config, template_limit),
        max_tensor_bytes=tensor_limit,
        max_shard_bytes=max_shard_bytes,
    )
    if reference is not None:
        from .stock_import import load_stock_model

        dense = load_stock_model(
            reference, max_template_bytes=template_limit, max_tensor_bytes=tensor_limit
        )
    else:
        dense = None
    return packed, dense, geometry


def score_stock_checkpoint(
    checkpoint,
    config,
    documents=None,
    *,
    workload,
    context_size,
    stride=None,
    max_windows=None,
    reference=None,
    token_split=None,
    expected_split_sha256=None,
    max_split_bytes=_DEFAULT_OUTPUT_BYTES,
    max_logit_bytes=None,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Score an on-disk checkpoint, optionally paired with a local dense model.

    Set max_logit_bytes to bound the two concurrent scoring matrices (FP32
    head output and FP64 reduction block). This excludes model parameters,
    hidden states, attention, per-target vectors and library workspace.

    Pass token_split instead of documents to score only the held-out role
    after verifying the complete directory against the model vocabulary.
    """
    if (documents is None) == (token_split is None):
        raise ValueError("Specify either token documents or a token split directory")
    if expected_split_sha256 is not None and token_split is None:
        raise ValueError("A split digest requires a token split directory")
    scorer = None if max_logit_bytes is None else _HeadScorer(max_logit_bytes)
    context_size, stride = _window_sizes(context_size, stride)
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    if max_windows is not None:
        max_windows = _positive_integer(max_windows, "Window limit")
    max_line_bytes = _positive_integer(
        max_line_bytes, "Token document JSONL line byte limit"
    )
    max_document_tokens = _positive_integer(
        max_document_tokens, "Token document token limit"
    )
    packed, dense, geometry = _load_score_pair(
        checkpoint,
        config,
        reference,
        context_size,
        max_template_bytes=max_template_bytes,
        max_tensor_bytes=max_tensor_bytes,
        max_shard_bytes=max_shard_bytes,
    )
    if dense is not None:
        _check_reference(dense, packed, context_size)
    options = {
        "workload": workload,
        "context_size": context_size,
        "stride": stride,
        "max_windows": max_windows,
        "score_window": scorer or _window_scorer(stock_causal_forward, None),
    }
    with ExitStack() as stack:
        if token_split is None:
            records = iter_stock_token_documents(
                documents,
                max_line_bytes=max_line_bytes,
                max_document_tokens=max_document_tokens,
                vocabulary_size=geometry.vocabulary,
            )
        else:
            checked = stack.enter_context(
                open_token_split(
                    token_split,
                    expected_manifest_sha256=expected_split_sha256,
                    vocabulary_size=geometry.vocabulary,
                    max_output_bytes=max_split_bytes,
                    max_record_bytes=max_line_bytes,
                    max_document_tokens=max_document_tokens,
                )
            )
            records = checked.documents("held_out")
        corpus = stack.enter_context(closing(records))
        report = _evaluate_windows(
            dense if dense is not None else packed,
            None,
            corpus,
            packed_model=packed if dense is not None else None,
            **options,
        )
        if dense is None:
            report["packed"] = report.pop("dense")
            report["storage"]["packed_model"] = report["storage"].pop("dense_model")
    report["model_type"] = packed.config.model_type
    report["attention_implementation"] = packed.config._attn_implementation
    if token_split is not None:
        report["token_split_sha256"] = checked.report.sha256
        report["token_split_role"] = "held_out"
    if scorer is not None:
        report["logit_blocks"] = scorer.report()
    return report


def _score_stock(args):
    report = score_stock_checkpoint(
        args.checkpoint,
        args.config,
        args.documents,
        workload=args.workload,
        context_size=args.context_size,
        stride=args.stride,
        max_windows=args.max_windows,
        reference=args.reference,
        token_split=args.token_split,
        expected_split_sha256=args.expect_split_sha256,
        max_split_bytes=args.max_split_bytes,
        max_logit_bytes=args.max_logit_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
        max_shard_bytes=args.max_shard_bytes,
        max_template_bytes=args.max_template_bytes,
        max_line_bytes=args.max_line_bytes,
        max_document_tokens=args.max_document_tokens,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


def add_stock_evaluation_command(commands):
    parser = commands.add_parser(
        "score-stock", help="Score a saved QUIK model on local next-token documents."
    )
    parser.add_argument(
        "checkpoint", type=Path, help="QUIK checkpoint file or shard directory."
    )
    parser.add_argument(
        "config", type=Path, help="Local Transformers configuration JSON."
    )
    parser.add_argument(
        "documents", type=Path, nargs="?", help="Local JSONL token documents."
    )
    _split_arguments(
        parser, "Score the held-out role of a verified split instead of a JSONL file."
    )
    parser.add_argument(
        "--workload", required=True, help="Name of the evaluation workload."
    )
    parser.add_argument("--context-size", type=int, required=True)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument(
        "--max-logit-bytes",
        type=int,
        help=(
            "Project only selected targets. Limit the paired FP32 and FP64 logit "
            "matrices in bytes (minimum 12). Excludes the model and attention."
        ),
    )
    parser.add_argument(
        "--reference", type=Path, help="Local original stock Safetensors directory."
    )
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    parser.add_argument("--max-shard-bytes", type=int)
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--max-line-bytes", type=int, default=_DEFAULT_LINE_BYTES)
    parser.add_argument(
        "--max-document-tokens", type=int, default=_DEFAULT_DOCUMENT_TOKENS
    )
    parser.set_defaults(handler=_score_stock)
