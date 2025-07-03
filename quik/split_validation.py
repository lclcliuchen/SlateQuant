"""Validate the stored token split against both its bytes and partition rule."""

import json
from hashlib import sha256

from ._shards import _valid_hash
from .archive import _unique_object
from .model_calibration import _positive_integer
from .text_preparation import TokenFile
from .token_split import (
    _SCHEMA,
    TokenPartitions,
    TokenSplit,
    TokenSplitReport,
    _check_pin,
)

_MANIFEST_LIMIT = 64 << 10


def _token_summary(record):
    summary = TokenFile(**record)
    for key, value in record.items():
        if key != "sha256" and (type(value) is not int or value < 0):
            raise ValueError(f"Invalid token file count for {key}")
    nonempty = summary.documents - summary.empty_documents
    if (
        not _valid_hash(summary.sha256)
        or not 0 < nonempty <= summary.tokens <= summary.size_bytes
        or not 0 < summary.longest_document <= summary.tokens
        or summary.tokens > summary.longest_document * nonempty
        or summary.tokens < summary.longest_document + nonempty - 1
        or summary.scored_tokens > summary.tokens - nonempty
        or summary.documents * 3 > summary.size_bytes
    ):
        raise ValueError("Inconsistent token file summary")
    return summary


def _parse_manifest(encoded, expected=None):
    if len(encoded) > _MANIFEST_LIMIT:
        raise ValueError("Token split manifest exceeds its byte limit")
    _check_pin("Manifest", expected)
    if expected is not None and expected != sha256(encoded).hexdigest():
        raise ValueError("Manifest SHA-256 does not match")
    try:
        data = json.loads(encoded.decode("ascii"), object_pairs_hook=_unique_object)
        if data["schema"] != _SCHEMA:
            raise ValueError("Unsupported token split schema")
        split = TokenSplit(**data["split"])
        outputs = TokenPartitions(
            **{role: _token_summary(data["outputs"][role]) for role in split.roles}
        )
        outputs._check_usable()
        vocabulary = data["vocabulary_size"]
        if vocabulary is not None:
            vocabulary = _positive_integer(vocabulary, "Model vocabulary size")
        report = TokenSplitReport(
            split,
            _positive_integer(data["input_bytes"], "Input bytes"),
            _positive_integer(data["input_lines"], "Input lines"),
            data["input_sha256"],
            vocabulary,
            outputs,
        )
        count = sum(getattr(outputs, role).documents for role in split.roles)
        if (
            not _valid_hash(report.input_sha256)
            or not count <= report.input_lines <= report.input_bytes
        ):
            raise ValueError("Invalid token split source summary")
    except (KeyError, TypeError, ValueError, RecursionError) as error:
        raise ValueError("Invalid token split manifest") from error
    # Re-encode using the fixed role names, file names and field types. Never
    # pass a path taken directly from an unverified document to the filesystem.
    if encoded != report._encoded():
        raise ValueError("Noncanonical token split manifest")
    return report
