"""Stable document assignment for calibration, ranking and held-out scoring."""

from dataclasses import dataclass
from hashlib import sha256
from struct import pack

import numpy as np

from .causal import CausalDocument, _document_entries
from .model_calibration import _positive_integer
from .projection import _integer
from .stock_evaluation import _DEFAULT_LINE_BYTES
from .text_preparation import _DEFAULT_OUTPUT_BYTES, TokenFile, _TokenWriter

_DOMAIN = b"quik.tokens.v1\0"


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
