"""Write bounded, independent token documents for stock decoder workflows."""

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice

from .model_calibration import _positive_integer
from .stock_evaluation import _DEFAULT_LINE_BYTES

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
