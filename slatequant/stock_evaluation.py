"""Score saved stock SlateQuant checkpoints on local token documents."""

import json
from pathlib import Path

import torch

from ._distribution import _DistributionScorer
from ._logit_blocks import _HeadScorer
from ._stock_inputs import StockInput
from ._token_records import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
)
from ._token_records import (
    iter_stock_token_documents as iter_stock_token_documents,
)
from .causal import (
    _evaluate_windows,
    _window_scorer,
    _window_sizes,
)
from .checkpoint import (
    _DEFAULT_TENSOR_LIMIT,
    _check_checkpoint_pin,
    _load_owned_model_checkpoint,
    _metadata,
    _model_architecture,
)
from .checkpoint_cli import _checkpoint_digest_argument
from .generation import _configuration
from .model_calibration import _positive_integer
from .text_cli import _split_arguments
from .transformers_cli import (
    _CONFIG_LIMIT,
    _TEMPLATE_LIMIT,
    _build_template,
    _json_file,
    _stock_config,
)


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
        raise ValueError(
            "Reference and SlateQuant models have different stock model types"
        )
    if reference["vocab_size"] != expected["vocab_size"]:
        raise ValueError(
            "Reference and SlateQuant models have different vocabulary sizes"
        )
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
            "Reference and SlateQuant model inference configurations differ for "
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
    expected_checkpoint_sha256=None,
    expected_reference_sha256=None,
):
    """Check the requested context before allocating a matching reference model."""
    from .stock_import import _check_model_pin, load_verified_stock_model

    _check_checkpoint_pin(expected_checkpoint_sha256)
    if expected_reference_sha256 is not None and reference is None:
        raise ValueError("A reference digest requires a reference model directory")
    _check_model_pin(expected_reference_sha256)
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
    packed, checkpoint_sha256 = _load_owned_model_checkpoint(
        checkpoint,
        lambda: _build_template(model_class, model_config, template_limit),
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        max_tensor_bytes=tensor_limit,
        max_shard_bytes=max_shard_bytes,
    )
    identities = {"checkpoint_sha256": checkpoint_sha256}
    dense = None
    if reference is not None:
        dense, identities["reference_sha256"] = load_verified_stock_model(
            reference,
            max_template_bytes=template_limit,
            max_tensor_bytes=tensor_limit,
            expected_model_sha256=expected_reference_sha256,
        )
    return packed, dense, geometry, identities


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
    expected_checkpoint_sha256=None,
    expected_reference_sha256=None,
    token_split=None,
    expected_split_sha256=None,
    max_split_bytes=None,
    max_logit_bytes=None,
    compare_distributions=False,
    max_tensor_bytes=_DEFAULT_TENSOR_LIMIT,
    max_shard_bytes=None,
    max_template_bytes=_TEMPLATE_LIMIT,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Score an on-disk checkpoint, optionally paired with a local dense model.

    Use expected_checkpoint_sha256 for the complete SlateQuant checkpoint and
    expected_reference_sha256 for the original stock model. Both refer to
    the data used during restoration. Weight checks precede corpus access.

    Set max_logit_bytes to bound the two concurrent scoring matrices (FP32
    head output and FP64 reduction block). This excludes model parameters,
    hidden states, attention, per-target vectors and library workspace.

    With compare_distributions=True, supply a dense reference. The scorer
    measures the full vocabulary at each selected target in natural log
    units. It budgets three FP64 matrices, defaulting to 4 MiB combined.

    Pass token_split instead of documents to score only the held-out role
    after verifying the complete directory against the model vocabulary.
    """
    inputs = StockInput(
        documents=documents,
        token_split=token_split,
        expected_split_sha256=expected_split_sha256,
        max_split_bytes=max_split_bytes,
        max_line_bytes=max_line_bytes,
        max_document_tokens=max_document_tokens,
    )
    if type(compare_distributions) is not bool:
        raise ValueError("compare_distributions must be a boolean")
    scoring_pair = scorer = None
    if compare_distributions:
        if reference is None:
            raise ValueError("Distribution comparison requires a dense reference")
        scoring_pair = _DistributionScorer(
            (4 << 20) if max_logit_bytes is None else max_logit_bytes
        )
    elif max_logit_bytes is not None:
        scorer = _HeadScorer(max_logit_bytes)
    context_size, stride = _window_sizes(context_size, stride)
    if not isinstance(workload, str) or not workload.strip():
        raise ValueError("Workload must be a nonempty name")
    if max_windows is not None:
        max_windows = _positive_integer(max_windows, "Window limit")
    packed, dense, geometry, identities = _load_score_pair(
        checkpoint,
        config,
        reference,
        context_size,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_reference_sha256=expected_reference_sha256,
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
        "score_pair": scoring_pair,
    }
    with inputs.open("held_out", geometry.vocabulary) as (corpus, provenance):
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
    report.update(provenance)
    report.update(identities)
    if scorer is not None:
        report["logit_blocks"] = scorer.report()
    if scoring_pair is not None:
        report["logit_blocks"] = scoring_pair.heads.report()
        report["distribution"] = scoring_pair.summary.report()
    return report


def _score_options(args):
    return dict(
        workload=args.workload,
        context_size=args.context_size,
        stride=args.stride,
        max_windows=args.max_windows,
        reference=args.reference,
        expected_checkpoint_sha256=args.expect_checkpoint_sha256,
        expected_reference_sha256=args.expect_reference_sha256,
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


def _score_stock(args):
    report = score_stock_checkpoint(
        args.checkpoint,
        args.config,
        args.documents,
        **_score_options(args),
        compare_distributions=args.compare_distributions,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


def _comparison_arguments(parser, *, require_reference=False):
    _checkpoint_digest_argument(parser)
    parser.add_argument(
        "--reference",
        type=Path,
        required=require_reference,
        help="Local original stock Safetensors directory.",
    )
    parser.add_argument(
        "--expect-reference-sha256",
        help="Require this verified stock model digest for the dense reference.",
    )


def _score_arguments(parser, *, role, require_reference=False):
    parser.add_argument(
        "checkpoint", type=Path, help="SlateQuant checkpoint file or shard directory."
    )
    parser.add_argument(
        "config", type=Path, help="Local Transformers configuration JSON."
    )
    parser.add_argument(
        "documents", type=Path, nargs="?", help="Local JSONL token documents."
    )
    _split_arguments(
        parser, f"Score the {role} role of a verified split instead of a JSONL file."
    )
    parser.add_argument(
        "--workload", required=True, help="Name of the evaluation workload."
    )
    parser.add_argument("--context-size", type=int, required=True)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--max-windows", type=int)
    _comparison_arguments(parser, require_reference=require_reference)
    parser.add_argument("--max-tensor-bytes", type=int, default=_DEFAULT_TENSOR_LIMIT)
    parser.add_argument("--max-shard-bytes", type=int)
    parser.add_argument("--max-template-bytes", type=int, default=_TEMPLATE_LIMIT)
    parser.add_argument("--max-line-bytes", type=int, default=_DEFAULT_LINE_BYTES)
    parser.add_argument(
        "--max-document-tokens", type=int, default=_DEFAULT_DOCUMENT_TOKENS
    )


def add_stock_evaluation_command(commands):
    parser = commands.add_parser(
        "score-stock",
        help="Score a saved SlateQuant model on local next-token documents.",
    )
    _score_arguments(parser, role="held-out")
    parser.add_argument(
        "--max-logit-bytes",
        type=int,
        help=(
            "Project only selected targets. Bound scoring matrices in bytes "
            "(minimum 12, or 24 for distribution comparison). Excludes the "
            "model and attention."
        ),
    )
    parser.add_argument(
        "--compare-distributions",
        action="store_true",
        help=(
            "Measure full-vocabulary distances against --reference. "
            "Defaults to a 4 MiB scoring matrix budget."
        ),
    )
    parser.set_defaults(handler=_score_stock)
