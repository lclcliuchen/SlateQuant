"""Token JSONL wire format shared by stock evaluation and corpus preparation."""

import json
import sys

from .archive import _unique_object
from .causal import _MAX_TOKEN_ID, CausalDocument
from .model_calibration import _positive_integer
from .transformers_cli import _bad_constant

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
