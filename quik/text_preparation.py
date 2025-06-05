"""Write bounded, independent token documents for stock decoder workflows."""

import json
import os
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice

from ._corpus_io import _DEFAULT_CORPUS_BYTES, _open_corpus
from .archive import atomic_output
from .model_calibration import _positive_integer
from .stock_evaluation import _DEFAULT_LINE_BYTES
from .text_corpus import TextFormat, _iter_documents

_DEFAULT_OUTPUT_BYTES = 8 << 30


@dataclass(frozen=True)
class TokenFile:
    """Size and next-token potential of an uncompressed JSONL token file."""

    documents: int
    empty_documents: int
    tokens: int
    scored_tokens: int
    longest_document: int
    size_bytes: int
    sha256: str


class _TokenWriter:
    """Serialize documents produced by LocalTokenizer, one record at a time."""

    def __init__(
        self,
        stream,
        max_record_bytes=_DEFAULT_LINE_BYTES,
        max_output_bytes=_DEFAULT_OUTPUT_BYTES,
    ):
        self._stream = stream
        self._record_limit = _positive_integer(
            max_record_bytes, "Token record byte limit"
        )
        self._limit = _positive_integer(max_output_bytes, "Token output byte limit")
        self._digest = sha256()
        self._size = self._documents = self._empty = 0
        self._tokens = self._scored = self._longest = 0

    def write(self, document):
        ids = document.tokens
        mask = document.score_mask
        count = len(ids)
        record = ids if mask is None else {"tokens": ids, "score_mask": mask}
        line = (json.dumps(record, separators=(",", ":")) + "\n").encode("ascii")
        if len(line) > self._record_limit:
            raise ValueError(
                f"Token record {self._documents + 1} exceeds its byte limit"
            )
        if len(line) > self._limit - self._size:
            raise ValueError("Token output exceeds the total byte limit")
        if self._stream.write(line) != len(line):
            raise OSError("Incomplete token record write")
        self._size += len(line)
        self._digest.update(line)
        self._documents += 1
        self._empty += int(not count)
        self._tokens += count
        # The initial token supplies context even when the mask selects it.
        self._scored += (
            max(0, count - 1) if mask is None else sum(islice(mask, 1, None))
        )
        self._longest = max(self._longest, count)

    def summary(self):
        return TokenFile(
            documents=self._documents,
            empty_documents=self._empty,
            tokens=self._tokens,
            scored_tokens=self._scored,
            longest_document=self._longest,
            size_bytes=self._size,
            sha256=self._digest.hexdigest(),
        )


@dataclass(frozen=True)
class TextPreparation:
    """Reproducible input identity and token counts without source paths or text."""

    input_lines: int
    input_bytes: int
    input_sha256: str
    compression: str
    tokenizer_kind: str
    tokenizer_sha256: str | None
    vocabulary_size: int
    options: TextFormat
    output: TokenFile


def prepare_text_documents(
    source,
    destination,
    tokenizer,
    *,
    options=TextFormat(),
    max_input_bytes=_DEFAULT_CORPUS_BYTES,
    max_record_bytes=_DEFAULT_LINE_BYTES,
    max_output_bytes=_DEFAULT_OUTPUT_BYTES,
):
    """Publish an independent token JSONL file once all records validate.

    The input digest covers uncompressed bytes including line endings and
    skipped lines. The output digest covers the exact bytes on disk. A target
    that already exists or appears during conversion is never replaced.
    """
    if os.path.lexists(destination):
        raise FileExistsError(f"Token destination already exists: {destination}")
    with atomic_output(destination, overwrite=False) as output:
        writer = _TokenWriter(output, max_record_bytes, max_output_bytes)
        with _open_corpus(source, max_input_bytes) as reader:
            for document in _iter_documents(reader, tokenizer, options):
                writer.write(document)
        summary = writer.summary()
        if not summary.tokens:
            raise ValueError("Text corpus produced no tokens")
        report = TextPreparation(
            input_lines=reader.lines,
            input_bytes=reader.size,
            input_sha256=reader.sha256,
            compression=reader.compression,
            tokenizer_kind=tokenizer.kind,
            tokenizer_sha256=tokenizer.tokenizer_sha256,
            vocabulary_size=tokenizer.vocabulary_size,
            options=options,
            output=summary,
        )
    return report
