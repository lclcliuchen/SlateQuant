"""Own one decoder input for the duration of a fit or evaluation pass."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from os import PathLike

from ._token_records import _record_limits, iter_stock_token_documents
from .model_calibration import _positive_integer
from .split_validation import open_token_split
from .token_split import _check_pin


@dataclass(frozen=True, kw_only=True)
class StockInput:
    documents: str | PathLike | None
    token_split: str | PathLike | None
    expected_split_sha256: str | None
    max_split_bytes: int
    max_line_bytes: int
    max_document_tokens: int

    def __post_init__(self):
        if (self.documents is None) == (self.token_split is None):
            raise ValueError(
                "Specify either token documents or a token split directory"
            )
        if self.expected_split_sha256 is not None and self.token_split is None:
            raise ValueError("A split digest requires a token split directory")
        _record_limits(self.max_line_bytes, self.max_document_tokens, None)
        _check_pin("Manifest", self.expected_split_sha256)
        _positive_integer(self.max_split_bytes, "Token output byte limit")

    @contextmanager
    def open(self, role, vocabulary_size):
        """Yield a single iterator and the provenance fields for its report."""
        if self.token_split is None:
            with closing(
                iter_stock_token_documents(
                    self.documents,
                    max_line_bytes=self.max_line_bytes,
                    max_document_tokens=self.max_document_tokens,
                    vocabulary_size=vocabulary_size,
                )
            ) as records:
                yield records, {}
            return
        with (
            open_token_split(
                self.token_split,
                expected_manifest_sha256=self.expected_split_sha256,
                vocabulary_size=vocabulary_size,
                max_output_bytes=self.max_split_bytes,
                max_record_bytes=self.max_line_bytes,
                max_document_tokens=self.max_document_tokens,
            ) as checked,
            closing(checked.documents(role)) as records,
        ):
            yield (
                records,
                {
                    "token_split_sha256": checked.report.sha256,
                    "token_split_role": role,
                },
            )
