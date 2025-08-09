"""Validate the stored token split against both its bytes and partition rule."""

import json
import os
from contextlib import ExitStack, contextmanager
from hashlib import sha256

from ._corpus_io import _DocumentBytes, _revision
from ._members import _local_directory, _open_regular_member
from ._shards import _valid_hash
from ._token_records import (
    _DEFAULT_DOCUMENT_TOKENS,
    _DEFAULT_LINE_BYTES,
    _record_limits,
    _token_records,
)
from .archive import _unique_object
from .model_calibration import _positive_integer
from .text_preparation import _DEFAULT_OUTPUT_BYTES, TokenFile, _TokenWriter
from .token_split import (
    _FILENAMES,
    _INDEX,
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


class _Discard:
    """Reuse canonical byte accounting while keeping no second copy on disk."""

    @staticmethod
    def write(record):
        return len(record)


def _verify_partition(stream, role, split, expected, limits):
    revision = _revision(stream)
    if revision[2] != expected.size_bytes:
        raise ValueError(f"Token file size differs for {role}")
    source = _DocumentBytes(stream, expected.size_bytes, False)
    audit = _TokenWriter(_Discard(), limits[0], expected.size_bytes)
    for record in _token_records(source, *limits):
        if split._route(record.tokens) != role:
            raise ValueError(
                f"Misplaced token document in {role} at line {source.lines}"
            )
        audit.write(record)
    if revision != _revision(stream):
        raise ValueError(f"Token file changed while reading {role}")
    if source.sha256 != expected.sha256 or audit.summary() != expected:
        raise ValueError(f"Token file bytes or counts differ for {role}")

    stream.seek(0)
    return revision


class VerifiedTokenSplit:
    """Pinned readers for one verified split, valid for the lifetime of its context."""

    def __init__(self, report, streams, limits):
        self.report = report
        self._streams = streams
        self._limits = limits
        self._opened = set()

    def documents(self, role):
        """Read a role once. Each role retains an independent stream position."""
        if role not in self._streams:
            raise ValueError(f"Unknown or disabled token split role: {role!r}")
        stream = self._streams[role]
        if stream.closed:
            raise ValueError("Token split is closed")
        if role in self._opened:
            raise ValueError(f"Token split role {role!r} has already been opened")
        self._opened.add(role)
        return _token_records(stream, *self._limits)


def _check_inventory(folder, roles):
    remaining = {_INDEX, *(_FILENAMES[role] for role in roles)}
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name not in remaining:
                raise ValueError(
                    f"Token split inventory has an unexpected entry {entry.name!r}"
                )
            remaining.remove(entry.name)
    if remaining:
        missing = ", ".join(sorted(remaining))
        raise ValueError(f"Token split inventory is missing {missing}")


@contextmanager
def open_token_split(
    directory,
    *,
    expected_manifest_sha256=None,
    expected_input_sha256=None,
    vocabulary_size=None,
    max_output_bytes=_DEFAULT_OUTPUT_BYTES,
    max_record_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Check every partition before exposing independent read-once streams.

    When vocabulary_size is provided, require a matching declared size and
    check every token, including masked and unconsumed records. An undeclared
    vocabulary can be checked against the supplied size directly. Changes to
    open files invalidate the result when the context exits normally.
    """
    _check_pin("Input", expected_input_sha256)
    _check_pin("Manifest", expected_manifest_sha256)
    bound = _positive_integer(max_output_bytes, "Token output byte limit")
    with _local_directory(directory, "Token split") as folder:
        with _open_regular_member(folder, _INDEX, "Token split") as index:
            buffer = index.read(_MANIFEST_LIMIT + 1)
            report = _parse_manifest(buffer, expected_manifest_sha256)
        if (
            expected_input_sha256 is not None
            and expected_input_sha256 != report.input_sha256
        ):
            raise ValueError("Input SHA-256 does not match the manifest")
        roles = report.split.roles
        _check_inventory(folder, roles)
        if sum(getattr(report.outputs, role).size_bytes for role in roles) > bound:
            raise ValueError("Token split exceeds combined output byte limit")
        if vocabulary_size is not None:
            vocabulary_size = _positive_integer(
                vocabulary_size, "Model vocabulary size"
            )
            if report.vocabulary_size not in (None, vocabulary_size):
                raise ValueError("Split and model vocabulary sizes differ")
        limits = _record_limits(
            max_record_bytes,
            max_document_tokens,
            vocabulary_size or report.vocabulary_size,
        )
        with ExitStack() as files:
            streams = {}
            revisions = {}
            for role in roles:
                streams[role] = files.enter_context(
                    _open_regular_member(folder, _FILENAMES[role], "Token split")
                )
                revisions[role] = _verify_partition(
                    streams[role],
                    role,
                    report.split,
                    getattr(report.outputs, role),
                    limits,
                )
            yield VerifiedTokenSplit(report, streams, limits)
            for role, stream in streams.items():
                if _revision(stream) != revisions[role]:
                    raise ValueError(f"Token file changed while consuming {role}")


def verify_token_split(
    directory,
    *,
    expected_manifest_sha256=None,
    expected_input_sha256=None,
    vocabulary_size=None,
    max_output_bytes=_DEFAULT_OUTPUT_BYTES,
    max_record_bytes=_DEFAULT_LINE_BYTES,
    max_document_tokens=_DEFAULT_DOCUMENT_TOKENS,
):
    """Recheck file digests, canonical counts and routing for every record.

    The input pin compares the source digest stored at preparation time.
    To authenticate the complete set, supply a previously retained manifest
    digest. The original corpus is not required for this operation.
    """
    with open_token_split(
        directory,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_input_sha256=expected_input_sha256,
        vocabulary_size=vocabulary_size,
        max_output_bytes=max_output_bytes,
        max_record_bytes=max_record_bytes,
        max_document_tokens=max_document_tokens,
    ) as verified:
        return verified.report
