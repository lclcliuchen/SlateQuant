"""Stable document assignment for calibration, ranking and held-out scoring."""

from dataclasses import dataclass
from hashlib import sha256
from struct import pack

import numpy as np

from .causal import CausalDocument, _document_entries
from .projection import _integer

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
