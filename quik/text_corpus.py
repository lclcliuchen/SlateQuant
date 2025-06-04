"""Stream local text records into bounded, independent causal documents."""

import json
from dataclasses import dataclass

from ._corpus_io import _DEFAULT_CORPUS_BYTES, _open_corpus
from .archive import _unique_object
from .model_calibration import _positive_integer
from .stock_evaluation import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .text_codec import LocalTokenizer
from .transformers_cli import _bad_constant


@dataclass(frozen=True)
class TextFormat:
    """The schema and token policy for one document per line."""

    format: str = "jsonl"
    text_field: str = "text"
    score_from_field: str = "score_from"
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    max_line_bytes: int = _DEFAULT_LINE_BYTES
    max_document_tokens: int = _DEFAULT_DOCUMENT_TOKENS

    def __post_init__(self):
        if self.format not in ("jsonl", "lines"):
            raise ValueError("Expected jsonl or lines text input")
        fields = (self.text_field, self.score_from_field)
        if not all(isinstance(k, str) and k for k in fields) or len(set(fields)) != 2:
            raise ValueError(
                "Text and prediction fields must be distinct nonempty names"
            )
        if self.format == "lines" and fields != ("text", "score_from"):
            raise ValueError("Custom text fields require JSONL input")
        _positive_integer(self.max_line_bytes, "Text line byte limit")
        _positive_integer(self.max_document_tokens, "Document token limit")

    def _fields(self, raw):
        line = raw.decode("utf-8")
        if self.format == "lines":
            if line.endswith("\n"):
                line = line[:-1].removesuffix("\r")
            return line, 0
        if not line.strip():
            return None
        record = json.loads(
            line, object_pairs_hook=_unique_object, parse_constant=_bad_constant
        )
        if not isinstance(record, dict) or self.text_field not in record:
            raise ValueError(f"Expected a JSON object with field {self.text_field!r}")
        return record[self.text_field], record.get(self.score_from_field, 0)


def _iter_documents(stream, codec, options):
    if not isinstance(codec, LocalTokenizer):
        raise TypeError("Expected a LocalTokenizer")
    if not isinstance(options, TextFormat):
        raise TypeError("Expected a TextFormat")
    codec._special(options.bos_token_id)
    codec._special(options.eos_token_id)
    maximum = options.max_line_bytes
    number = 0
    while raw := stream.readline(maximum + 1):
        number += 1
        if len(raw) > maximum:
            raise ValueError(f"Text line {number} exceeds its byte limit")
        try:
            fields = options._fields(raw)
            if fields is None:
                continue
            text, start = fields
            doc = codec.document(
                text,
                score_from=start,
                bos_token_id=options.bos_token_id,
                eos_token_id=options.eos_token_id,
                max_tokens=options.max_document_tokens,
            )
        except (ValueError, TypeError, RecursionError) as error:
            raise ValueError(
                f"Invalid text record on line {number}: {error}"
            ) from error
        yield doc


def iter_text_documents(
    path, tokenizer, *, options=TextFormat(), max_input_bytes=_DEFAULT_CORPUS_BYTES
):
    """Yield one independent token sequence per line of a local UTF-8 file.

    JSONL input permits unrelated metadata. A missing score offset selects
    the full text. In lines mode, LF and CRLF are separators and other
    whitespace is preserved. Empty text produces an empty token sequence
    unless explicit document markers are requested. Gzip streams are detected
    from the file header. The cumulative input cap counts uncompressed bytes.
    """
    with _open_corpus(path, max_input_bytes) as stream:
        yield from _iter_documents(stream, tokenizer, options)
