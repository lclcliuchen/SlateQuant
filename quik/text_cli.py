"""Build stock decoder inputs from local UTF-8 documents."""

import json
from dataclasses import asdict
from pathlib import Path

from ._corpus_io import _DEFAULT_CORPUS_BYTES
from ._token_records import _DEFAULT_DOCUMENT_TOKENS, _DEFAULT_LINE_BYTES
from .model_calibration import _positive_integer
from .split_validation import verify_token_split
from .text_codec import _DEFAULT_TOKENIZER_BYTES, LocalTokenizer
from .text_corpus import TextFormat
from .text_preparation import _DEFAULT_OUTPUT_BYTES, prepare_text_documents
from .token_split import TokenSplit, split_token_documents
from .transformers_cli import _CONFIG_LIMIT, _json_file


def _split_arguments(parser, purpose, *, max_bytes=_DEFAULT_OUTPUT_BYTES):
    group = parser.add_argument_group("verified input")
    group.add_argument("--token-split", type=Path, help=purpose)
    group.add_argument(
        "--expect-split-sha256",
        metavar="HEX",
        help="Require this split manifest digest before reading any role.",
    )
    group.add_argument(
        "--max-split-bytes",
        type=int,
        default=max_bytes,
        help="Combined token file limit for a verified split.",
    )


def _vocabulary_size(args):
    if args.config is None:
        return args.vocabulary_size
    data = _json_file(args.config, _CONFIG_LIMIT, "decoder config")
    if not isinstance(data, dict) or "vocab_size" not in data:
        raise ValueError("Expected a decoder config with an explicit vocab_size")
    return _positive_integer(data["vocab_size"], "Decoder vocabulary size")


def _prepare(args):
    codec = LocalTokenizer(
        args.tokenizer,
        vocabulary_size=_vocabulary_size(args),
        max_tokenizer_bytes=args.max_tokenizer_bytes,
    )
    options = TextFormat(
        format=args.format,
        text_field=args.text_field,
        score_from_field=args.score_from_field,
        bos_token_id=args.bos_token_id,
        eos_token_id=args.eos_token_id,
        max_line_bytes=args.max_line_bytes,
        max_document_tokens=args.max_document_tokens,
    )
    report = prepare_text_documents(
        args.source,
        args.destination,
        codec,
        options=options,
        expected_input_sha256=args.expect_input_sha256,
        expected_tokenizer_sha256=args.expect_tokenizer_sha256,
        expected_output_sha256=args.expect_output_sha256,
        max_input_bytes=args.max_input_bytes,
        max_record_bytes=args.max_record_bytes,
        max_output_bytes=args.max_output_bytes,
    )
    print(json.dumps(asdict(report), indent=2, allow_nan=False))


def _vocabulary_arguments(parser):
    vocabulary = parser.add_mutually_exclusive_group(required=True)
    vocabulary.add_argument(
        "--vocabulary-size",
        type=int,
        help="Number of rows in the decoder embedding.",
    )
    vocabulary.add_argument(
        "--config",
        type=Path,
        help="Read vocab_size from local config.json without constructing a model.",
    )


def _input_limits(limits):
    limits.add_argument(
        "--max-input-bytes",
        type=int,
        default=_DEFAULT_CORPUS_BYTES,
        help="Uncompressed input size (default 1 GiB).",
    )
    limits.add_argument(
        "--max-line-bytes",
        type=int,
        default=_DEFAULT_LINE_BYTES,
        help="Input line size including the separator.",
    )


def _token_limits(limits):
    limits.add_argument(
        "--max-document-tokens", type=int, default=_DEFAULT_DOCUMENT_TOKENS
    )
    limits.add_argument(
        "--max-record-bytes",
        type=int,
        default=_DEFAULT_LINE_BYTES,
        help="Token JSONL line size including the separator.",
    )
    limits.add_argument("--max-output-bytes", type=int, default=_DEFAULT_OUTPUT_BYTES)


def add_text_command(commands):
    parser = commands.add_parser(
        "prepare-text",
        help="Turn local text or gzip into independent token documents.",
    )
    parser.add_argument("source", type=Path, help="UTF-8 documents, one per line.")
    parser.add_argument("destination", type=Path, help="New JSONL token file.")
    _vocabulary_arguments(parser)
    encoding = parser.add_mutually_exclusive_group(required=True)
    encoding.add_argument("--tokenizer", type=Path, help="Local tokenizer.json.")
    encoding.add_argument(
        "--utf8-bytes",
        action="store_true",
        help="Use raw byte values as IDs. Requires a byte-trained decoder.",
    )
    fields = parser.add_argument_group("document boundaries")
    fields.add_argument("--format", choices=("lines", "jsonl"), default="jsonl")
    fields.add_argument("--text-field", default="text", help="JSONL text key.")
    fields.add_argument(
        "--score-from-field",
        default="score_from",
        help="JSONL key for a zero-based Unicode character index.",
    )
    fields.add_argument("--bos-token-id", type=int, help="Prepend a context token.")
    fields.add_argument("--eos-token-id", type=int, help="Append a target token.")
    pins = parser.add_argument_group("required file identities")
    pins.add_argument(
        "--expect-input-sha256",
        metavar="HEX",
        help="Check all decompressed bytes, including line separators.",
    )
    pins.add_argument(
        "--expect-tokenizer-sha256",
        metavar="HEX",
        help="Check the tokenizer file used for encoding.",
    )
    pins.add_argument(
        "--expect-output-sha256",
        metavar="HEX",
        help="Publish only if the complete JSONL matches this digest.",
    )
    limits = parser.add_argument_group("resource limits")
    limits.add_argument(
        "--max-tokenizer-bytes", type=int, default=_DEFAULT_TOKENIZER_BYTES
    )
    _input_limits(limits)
    _token_limits(limits)
    parser.set_defaults(handler=_prepare)

    split = commands.add_parser(
        "split-tokens", help="Partition token JSONL by complete token sequence."
    )
    split.add_argument("source", type=Path, help="Plain or gzip token JSONL.")
    split.add_argument("destination", type=Path, help="New split directory.")
    _vocabulary_arguments(split)
    split.add_argument(
        "--shares",
        nargs=3,
        type=int,
        metavar=("FIT", "RANKING", "HELD_OUT"),
        default=(8, 1, 1),
        help="Relative shares of distinct documents (default 8 1 1). Set RANKING to 0 to omit it.",
    )
    split.add_argument("--seed", type=int, default=0, help="Unsigned 64-bit seed.")
    _split_limits(split)
    _input_limits(split)
    split.set_defaults(handler=_split)

    verify = commands.add_parser(
        "verify-token-split",
        help="Read every token file and check its digest, counts and partition.",
    )
    verify.add_argument("directory", type=Path, help="Published token split directory.")
    _split_limits(verify)
    verify.set_defaults(handler=_verify_split)


def _verify_split(args):
    _print_split(verify_token_split(args.directory, **_split_options(args)))


def _split_limits(parser):
    parser.add_argument(
        "--expect-input-sha256",
        metavar="HEX",
        help="Require this decompressed token input digest.",
    )
    parser.add_argument(
        "--expect-manifest-sha256",
        metavar="HEX",
        help="Require this canonical split manifest digest.",
    )
    _token_limits(parser)


def _split_options(args):
    return dict(
        expected_input_sha256=args.expect_input_sha256,
        expected_manifest_sha256=args.expect_manifest_sha256,
        max_record_bytes=args.max_record_bytes,
        max_document_tokens=args.max_document_tokens,
        max_output_bytes=args.max_output_bytes,
    )


def _print_split(report):
    print(
        json.dumps(
            {**report.manifest(), "manifest_sha256": report.sha256},
            indent=2,
            allow_nan=False,
        )
    )


def _split(args):
    report = split_token_documents(
        args.source,
        args.destination,
        split=TokenSplit(*args.shares, seed=args.seed),
        vocabulary_size=_vocabulary_size(args),
        max_input_bytes=args.max_input_bytes,
        max_line_bytes=args.max_line_bytes,
        **_split_options(args),
    )
    _print_split(report)
