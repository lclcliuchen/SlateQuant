"""Score saved stock QUIK checkpoints on local token documents."""

import json
import sys
from contextlib import closing
from pathlib import Path

import torch

from ._logit_blocks import _HeadScorer
from .archive import _unique_object
from .causal import (
    _MAX_TOKEN_ID,
    CausalDocument,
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
from .transformers_cli import (
    _CONFIG_LIMIT,
    _TEMPLATE_LIMIT,
    _bad_constant,
    _build_template,
    _json_file,
    _stock_config,
)

_DEFAULT_LINE_BYTES = 16 << 20
_DEFAULT_DOCUMENT_TOKENS = 1 << 20


def _token_document(data, maximum, vocabulary):
    if isinstance(data, list):
        tokens, mask = data, None
    elif isinstance(data, dict) and data.keys() in (
        {"tokens"},
        {"tokens", "score_mask"},
    ):
        tokens = data["tokens"]
        mask = data.get("score_mask")
        if "score_mask" in data and not isinstance(mask, list):
            raise ValueError("Score mask must be a JSON array")
    else:
        raise ValueError(
            "Expected a token array or an object with tokens and optional score_mask"
        )
    if not isinstance(tokens, list):
        raise ValueError("Tokens must be a JSON array")
    if len(tokens) > maximum:
        raise ValueError(f"Token document exceeds its {maximum}-token limit")
    if any(
        type(token) is not int or not 0 <= token <= _MAX_TOKEN_ID for token in tokens
    ):
        raise ValueError("Token IDs must be nonnegative int64 values")
    if vocabulary is not None and any(token >= vocabulary for token in tokens):
        raise ValueError(f"Token ID is outside the model vocabulary of {vocabulary}")
    if mask is not None and (
        len(mask) != len(tokens) or any(type(score) is not bool for score in mask)
    ):
        raise ValueError("Score mask must contain one Boolean per token")
    return CausalDocument(tokens, mask)


def _record_limits(max_line_bytes, max_document_tokens, vocabulary_size):
    width = _positive_integer(max_line_bytes, "Token document JSONL line byte limit")
    maximum = _positive_integer(max_document_tokens, "Token document token limit")
    vocabulary = (
        None
        if vocabulary_size is None
        else _positive_integer(vocabulary_size, "Model vocabulary size")
    )
    return min(width, sys.maxsize - 1), maximum, vocabulary


def _token_records(stream, width, maximum, vocabulary):
    """Apply the same bounded JSONL protocol to file and corpus readers."""
    line_number = 0
    while line := stream.readline(width + 1):
        line_number += 1
        if len(line) > width:
            raise ValueError(
                f"Token document JSONL line {line_number} exceeds its byte limit"
            )
        if not line.strip():
            continue
        try:
            data = json.loads(
                line.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_bad_constant,
            )
            document = _token_document(data, maximum, vocabulary)
        except (ValueError, RecursionError) as error:
            raise ValueError(
                f"Invalid token document JSONL line {line_number}: {error}"
            ) from error
        yield document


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
    documents,
    *,
    workload,
    context_size,
    stride=None,
    max_windows=None,
    reference=None,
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
    """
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
    with closing(
        iter_stock_token_documents(
            documents,
            max_line_bytes=max_line_bytes,
            max_document_tokens=max_document_tokens,
            vocabulary_size=geometry.vocabulary,
        )
    ) as corpus:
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
    parser.add_argument("documents", type=Path, help="Local JSONL token documents.")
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
