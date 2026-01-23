"""Stable document assignment for calibration, ranking and held-out scoring."""

import json
import os
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np

from ._corpus_io import _DEFAULT_CORPUS_BYTES, _open_corpus
from ._shards import _publish_new_directory, _sync_directory, _valid_hash
from ._token_records import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
    _record_limits,
    _token_records,
)
from .causal import CausalDocument, _document_entries
from .model_calibration import _positive_integer
from .projection import _integer
from .text_preparation import _DEFAULT_OUTPUT_BYTES, TokenFile, _TokenWriter

_DOMAIN = b"slatequant.tokens.v1\0"


@dataclass(frozen=True)
class TokenSplit:
    """Integer shares for routing whole token sequences by content.

    Shares are expected proportions of distinct documents. Repeated inputs
    retain their multiplicity and stay in one partition even when the score
    mask changes. Use a zero ranking share to omit the precision search.
    """

    fit: int = 8
    ranking: int = 1
    held_out: int = 1
    seed: int = 0

    def __post_init__(self):
        for field in ("fit", "ranking", "held_out", "seed"):
            value = _integer(getattr(self, field), field)
            object.__setattr__(self, field, value)
        if self.fit <= 0 or self.ranking < 0 or self.held_out <= 0:
            raise ValueError(
                "Fit and held-out shares must be positive. Ranking can be zero"
            )
        if self.total >= 1 << 32:
            raise ValueError("Split shares must sum to less than 2^32")
        if not 0 <= self.seed < 1 << 64:
            raise ValueError("Split seed must fit an unsigned 64-bit integer")

    @property
    def total(self):
        return self.fit + self.ranking + self.held_out

    @property
    def roles(self):
        return ("fit", "ranking", "held_out") if self.ranking else ("fit", "held_out")

    def role(self, document):
        """Select the same role regardless of order, source path and score mask."""
        if not isinstance(document, CausalDocument):
            document = CausalDocument(document)
        ids = np.fromiter(
            (token for token, _ in _document_entries(document)), dtype="<i8"
        )
        return self._route(ids)

    def _route(self, tokens):
        """Route an already validated record without hashing JSON syntax."""
        digest = sha256(_DOMAIN)
        digest.update(pack("<Q", self.seed))
        digest.update(np.asarray(tokens, dtype="<i8"))
        code = int.from_bytes(digest.digest()[:8], "big")
        ticket = (code * self.total) >> 64
        if ticket < self.fit:
            return "fit"
        return "ranking" if ticket < self.fit + self.ranking else "held_out"


@dataclass(frozen=True)
class TokenPartitions:
    """Counts and byte digests for the independent JSONL outputs."""

    fit: TokenFile
    held_out: TokenFile
    ranking: TokenFile | None = None

    def _check_usable(self):
        if not self.fit.tokens:
            raise ValueError("Fit partition has no calibration tokens")
        if self.ranking is not None and not self.ranking.scored_tokens:
            raise ValueError("Ranking partition has no next-token targets")
        if not self.held_out.scored_tokens:
            raise ValueError("Held-out partition has no next-token targets")


def _route_records(
    records,
    outputs,
    split,
    *,
    max_record_bytes=_DEFAULT_LINE_BYTES,
    max_output_bytes=_DEFAULT_OUTPUT_BYTES,
):
    """Partition a verified stream in one pass under a combined byte limit."""
    if set(outputs) != set(split.roles):
        raise ValueError("Expected one stream per enabled partition")
    remaining = _positive_integer(max_output_bytes, "Token output byte limit")
    writers = {
        role: _TokenWriter(outputs[role], max_record_bytes, remaining)
        for role in split.roles
    }
    for record in records:
        role = split._route(record.tokens)
        remaining -= writers[role].write(record, remaining_bytes=remaining)
    summary = TokenPartitions(
        **{role: writer.summary() for role, writer in writers.items()}
    )
    summary._check_usable()
    return summary


_SCHEMA = "slatequant-token-split/1"
_INDEX = "manifest.json"
_FILENAMES = {
    "fit": "fit.jsonl",
    "ranking": "ranking.jsonl",
    "held_out": "heldout.jsonl",
}


@dataclass(frozen=True)
class TokenSplitReport:
    """Identity of one decompressed source and each resulting token file."""

    split: TokenSplit
    input_bytes: int
    input_lines: int
    input_sha256: str
    vocabulary_size: int | None
    outputs: TokenPartitions

    def manifest(self):
        """Describe the complete split without recording paths or raw documents."""
        return {
            "schema": _SCHEMA,
            "files": {role: _FILENAMES[role] for role in self.split.roles},
            **asdict(self),
        }

    def _encoded(self):
        return (json.dumps(self.manifest(), sort_keys=True, indent=2) + "\n").encode(
            "ascii"
        )

    @property
    def sha256(self):
        return sha256(self._encoded()).hexdigest()


def _check_pin(name, expected):
    if expected is not None and not _valid_hash(expected):
        raise ValueError(f"{name} SHA-256 must be 64 lowercase hex digits")


def _sync_file(stream):
    stream.flush()
    os.fsync(stream.fileno())


def split_token_documents(
    source,
    destination,
    *,
    split=TokenSplit(),
    vocabulary_size=None,
    expected_input_sha256=None,
    expected_manifest_sha256=None,
    max_input_bytes=_DEFAULT_CORPUS_BYTES,
    max_line_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
    max_record_bytes=_DEFAULT_LINE_BYTES,
    max_output_bytes=_DEFAULT_OUTPUT_BYTES,
):
    """Publish a content-routed token directory only when every role is usable.

    The source may be plain or gzip JSONL. Its digest includes the complete
    uncompressed input, including empty lines. The combined output budget counts
    token files only. A source-order change leaves membership fixed but changes
    the input digest and potentially the order of records within each file.
    """
    if not isinstance(split, TokenSplit):
        raise TypeError("Expected a TokenSplit plan")
    _check_pin("Input", expected_input_sha256)
    _check_pin("Manifest", expected_manifest_sha256)
    limits = _record_limits(max_line_bytes, max_document_tokens, vocabulary_size)
    target = Path(destination)
    if os.path.lexists(target):
        raise FileExistsError(f"Token split destination already exists: {target}")
    with TemporaryDirectory(dir=target.parent, prefix=".slatequant-split-") as folder:
        stage = Path(folder)
        with ExitStack() as files:
            streams = {
                role: files.enter_context((stage / _FILENAMES[role]).open("xb"))
                for role in split.roles
            }
            with _open_corpus(source, max_input_bytes) as reader:
                outputs = _route_records(
                    _token_records(reader, *limits),
                    streams,
                    split,
                    max_record_bytes=max_record_bytes,
                    max_output_bytes=max_output_bytes,
                )
            if (
                expected_input_sha256 is not None
                and expected_input_sha256 != reader.sha256
            ):
                raise ValueError("Input SHA-256 does not match")
            report = TokenSplitReport(
                split, reader.size, reader.lines, reader.sha256, limits[2], outputs
            )
            if (
                expected_manifest_sha256 is not None
                and expected_manifest_sha256 != report.sha256
            ):
                raise ValueError("Manifest SHA-256 does not match")
            for stream in streams.values():
                _sync_file(stream)
        data = report._encoded()
        with (stage / _INDEX).open("xb") as stream:
            if stream.write(data) != len(data):
                raise OSError("Incomplete split manifest write")
            _sync_file(stream)
        _sync_directory(stage)
        _publish_new_directory(stage, target)
    return report
