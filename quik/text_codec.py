"""Offline text-to-token conversion for stock decoders."""

from hashlib import sha256
from pathlib import Path
from stat import S_ISREG

from ._corpus_io import _open_local, _revision
from .causal import _MAX_TOKEN_ID, CausalDocument
from .model_calibration import _positive_integer
from .projection import _integer
from .stock_evaluation import _DEFAULT_DOCUMENT_TOKENS

_DEFAULT_TOKENIZER_BYTES = 64 << 20


def _read_tokenizer(path, maximum):
    """Use one bounded snapshot for the tokenizer and its provenance digest."""
    path = Path(path)
    if not S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a local tokenizer JSON file")
    with open(path, "rb", opener=_open_local) as handle:
        before = _revision(handle)
        size = before[2]
        if size > maximum:
            raise ValueError("Local tokenizer exceeds its byte limit")
        source = handle.read(size)
        if len(source) != size or handle.read(1) or _revision(handle) != before:
            raise ValueError("Local tokenizer changed during reading")
    if not source:
        raise ValueError("Empty tokenizer JSON")
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ValueError(
            "Install the text or stock extra to load a tokenizer JSON file"
        ) from error
    try:
        tokenizer = Tokenizer.from_buffer(source)
    except Exception as error:
        raise ValueError("Invalid local tokenizer JSON") from error
    if getattr(tokenizer.model, "dropout", None):
        raise ValueError(
            "Stochastic tokenizer dropout cannot be used for reproducible encoding"
        )
    # Dataset limits are explicit. Never inherit silent truncation or pad examples
    # in a way that would add prediction targets.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, sha256(source).hexdigest()


class LocalTokenizer:
    """Load a local tokenizer.json or map each UTF-8 byte to its integer value."""

    def __init__(
        self, path, *, vocabulary_size, max_tokenizer_bytes=_DEFAULT_TOKENIZER_BYTES
    ):
        size = _positive_integer(vocabulary_size, "Decoder vocabulary size")
        if size > _MAX_TOKEN_ID + 1:
            raise ValueError("Decoder IDs must fit signed int64")
        maximum = _positive_integer(max_tokenizer_bytes, "Tokenizer byte limit")
        self._size = size
        if path is None:
            if size < 256:
                raise ValueError("A byte decoder needs at least 256 vocabulary entries")
            self._tokenizer = None
            self._digest = None
        else:
            tokenizer, digest = _read_tokenizer(path, maximum)
            ids = tokenizer.get_vocab(with_added_tokens=True).values()
            if not ids or min(ids) < 0 or max(ids) >= size:
                raise ValueError("Tokenizer IDs do not fit the decoder vocabulary")
            self._tokenizer = tokenizer
            self._digest = digest

    @property
    def kind(self):
        return "utf8-bytes" if self._tokenizer is None else "tokenizer-json"

    @property
    def vocabulary_size(self):
        return self._size

    @property
    def tokenizer_sha256(self):
        return self._digest

    def _encode(self, text, max_tokens):
        if not isinstance(text, str):
            raise TypeError("Expected Unicode text")
        try:
            raw = text.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("Text must contain valid Unicode scalar values") from error
        if self._tokenizer is None:
            if len(raw) > max_tokens:
                raise ValueError("Document exceeds the token limit")
            return tuple(raw), None
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        if encoding.overflowing:
            raise ValueError("Local tokenizer truncated the document")
        if len(encoding) > max_tokens:
            raise ValueError("Document exceeds the token limit")
        ids = tuple(encoding.ids)
        if any(not 0 <= token < self._size for token in ids):
            raise ValueError("Encoded token outside the decoder vocabulary")
        return ids, encoding

    def encode(self, text, *, max_tokens=_DEFAULT_DOCUMENT_TOKENS):
        """Encode one Unicode string without padding or automatic special tokens."""
        maximum = _positive_integer(max_tokens, "Document token limit")
        return self._encode(text, maximum)[0]

    def decode(self, tokens, *, max_tokens=_DEFAULT_DOCUMENT_TOKENS):
        """Decode one sequence, preserving registered special tokens.

        Raw bytes must form a complete UTF-8 string. A local tokenizer uses
        its configured decoder, whose whitespace and normalization policies
        may prevent an exact round trip. Reserved embedding rows without a
        token definition are rejected before decoding.
        """
        maximum = _positive_integer(max_tokens, "Document token limit")
        ids = []
        for token in tokens:
            if len(ids) == maximum:
                raise ValueError("Document exceeds the token limit")
            identifier = _integer(token, "Decoded token ID")
            if not 0 <= identifier < self._size:
                raise ValueError("Token outside the decoder vocabulary")
            if self._tokenizer is None:
                if identifier > 255:
                    raise ValueError("Raw byte decoding requires IDs from 0 to 255")
            elif (
                identifier >= 1 << 32 or self._tokenizer.id_to_token(identifier) is None
            ):
                raise ValueError("Token ID has no entry in the local tokenizer")
            ids.append(identifier)
        if self._tokenizer is None:
            return bytes(ids).decode("utf-8")
        return self._tokenizer.decode(ids, skip_special_tokens=False)

    def _special(self, value):
        if value is None:
            return ()
        identifier = _integer(value, "Special token ID")
        if not 0 <= identifier < self._size:
            raise ValueError("Special token outside the decoder vocabulary")
        return (identifier,)

    def document(
        self,
        text,
        *,
        score_from=0,
        bos_token_id=None,
        eos_token_id=None,
        max_tokens=_DEFAULT_DOCUMENT_TOKENS,
    ):
        """Score a suffix beginning at a Unicode character offset.

        Encode the complete text once so the prompt cannot change how the
        first target is segmented. A subword spanning the boundary requires
        a different boundary or an explicit separator in the source text.
        A requested BOS supplies context and an explicit EOS is always a target
        when it has a preceding token.
        """
        start = _integer(score_from, "Prediction boundary")
        maximum = _positive_integer(max_tokens, "Document token limit")
        if not isinstance(text, str):
            raise TypeError("Expected Unicode text")
        if not 0 <= start <= len(text):
            raise ValueError("Prediction boundary must lie inside the text")
        bos, eos = self._special(bos_token_id), self._special(eos_token_id)
        tokens, encoding = self._encode(text, maximum - len(bos) - len(eos))
        if start == 0:
            return CausalDocument(bos + tokens + eos)
        if start == len(text):
            mask = (False,) * len(tokens)
        elif encoding is None:
            prefix = len(text[:start].encode("utf-8"))
            mask = (False,) * prefix + (True,) * (len(tokens) - prefix)
        else:
            offsets = encoding.offsets
            if len(offsets) != len(tokens) or any(
                not 0 <= first < end <= len(text) for first, end in offsets
            ):
                raise ValueError(
                    "Prediction masks require unambiguous tokenizer offsets"
                )
            if any(first < start < end for first, end in offsets):
                raise ValueError("Prediction boundary crosses a token")
            mask = tuple(first >= start for first, _ in offsets)
            if any(previous and not flag for previous, flag in zip(mask, mask[1:])):
                raise ValueError(
                    "Tokenizer offsets do not define one prediction suffix"
                )
        mask = (False,) * len(bos) + mask + (True,) * len(eos)
        return CausalDocument(bos + tokens + eos, mask)
