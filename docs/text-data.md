# Prepare text for calibration and scoring

[Project guide](../README.md) · [Decoder workflow](stock-models.md) · [Input profiles](input-profiles.md)

Each source record becomes one independent token sequence. A prompt can
supply context while the score covers only its answer. For decoder training,
calibration, precision selection and final measurement, use separate data.
After tokenization, [split the token file](token-splits.md) to keep repeated
sequences together. Match the preparation report's `output.sha256` against
the split report's `input_sha256`, including when the file is gzip compressed.

## Score only the answer

Start in `byte-run` after [training and packing a byte model](stock-models.md#run-the-whole-pipeline).
That model uses the UTF-8 byte value as the embedding ID. The command reads
the vocabulary size from `dense/config.json`. The weight files stay closed
during text preparation.

```sh
python - <<'PY'
import gzip
import json
from pathlib import Path

pairs = [("The sky is", " blue."), ("城市", "上海"), ("Route\n", "north 🧭")]
raw = "".join(
    json.dumps({"text": question + answer, "score_from": len(question)},
               ensure_ascii=False) + "\n"
    for question, answer in pairs
)
Path("answers.jsonl.gz").write_bytes(gzip.compress(raw.encode("utf-8"), mtime=0))
PY
slatequant prepare-text answers.jsonl.gz answers.tokens \
  --config dense/config.json --utf8-bytes > answers.json
slatequant score-stock packed dense/config.json answers.tokens \
  --reference dense --workload answers --context-size 8 --stride 4 > answer-score.json
```

Verify every selected byte after overlapping windows are formed. The
multibyte characters occupy more than one prediction position.

```python
import hashlib
import json
from pathlib import Path

from slatequant import LocalTokenizer, iter_causal_windows, iter_stock_token_documents

token_file = Path("answers.tokens")
report = json.loads(Path("answers.json").read_text(encoding="utf-8"))
score = json.loads(Path("answer-score.json").read_text(encoding="utf-8"))
assert report["output"]["sha256"] == hashlib.sha256(token_file.read_bytes()).hexdigest()
answers = [" blue.", "上海", "north 🧭"]
codec = LocalTokenizer(None, vocabulary_size=256)
for doc, answer in zip(iter_stock_token_documents(token_file), answers, strict=True):
    ids = [
        token
        for window in iter_causal_windows(doc, context_size=8, stride=4)
        for token in window.input_ids[window.score_mask].tolist()
    ]
    assert codec.decode(ids) == answer
count = sum(len(answer.encode("utf-8")) for answer in answers)
assert report["output"]["scored_tokens"] == score["scored_tokens"] == count == 22
```

## Limit vocabulary projection memory

Use `--max-logit-bytes` to project selected targets in blocks. The decoder
still reads the full context. Each selected target competes against every
vocabulary ID, even when one logit row exceeds the byte budget.

```sh
slatequant score-stock packed dense/config.json answers.tokens \
  --reference dense --workload answers --context-size 8 --stride 4 \
  --max-logit-bytes 1536 > answer-blocks.json
```

```python
import json
import math
from pathlib import Path

full = json.loads(Path("answer-score.json").read_bytes())
bounded = json.loads(Path("answer-blocks.json").read_bytes())
blocks = bounded["logit_blocks"]
assert blocks["peak_logit_bytes"] <= blocks["max_logit_bytes"] == 1536
assert blocks["projected_rows"] == 2 * full["scored_tokens"] == 44
for model in ("dense", "packed"):
    key = "negative_log_likelihood"
    assert math.isclose(bounded[model][key], full[model][key], abs_tol=1e-4)
```

Budget 12 bytes per live target and vocabulary entry, with a minimum
of 12 bytes. This counts the FP32 output and FP64 reduction matrices.
It excludes model weights, attention, decoder states, per-target vectors
and library workspace. For example, 4 MiB fits a tile of 32 targets and
10,922 vocabulary columns. Smaller tiles reduce the peak but run more
matrix multiplications. Check `head_blocks` for the actual count across
both models. Changes to matrix shape can slightly change FP32 rounding,
including the winning ID for nearly tied logits.

## Match a local subword tokenizer

Use `--tokenizer dense/tokenizer.json` in place of `--utf8-bytes` for
a model trained with that tokenizer. Install the `text` or `stock` extra.
The local tokenizer must be complete, including its normalizer, added tokens
and decoder. A compatible vocabulary size by itself cannot establish that
two tokenizers assign the same IDs. For a config without an explicit
`vocab_size`, pass `--vocabulary-size N` in place of `--config`.

`LocalTokenizer` reads one bounded file, disables implicit padding and
truncation, and requests encoding without automatic special tokens. A BPE
model with active dropout is rejected. Add markers explicitly with
`--bos-token-id` and `--eos-token-id`. These IDs must fit the model.
The initial token supplies context. An appended EOS is a prediction target
if a preceding token exists. When decoding, a padded embedding row with no
token definition raises an error. Normalization inside a tokenizer can
change spacing or spelling on a round trip.

## Define the prediction boundary

- The default input is UTF-8 JSON Lines. Blank lines are skipped. An object
  with empty `text` is a document. Choose keys with `--text-field` and
  `--score-from-field`.
- `score_from` is a zero-based Unicode code point offset into the original
  string. Python's `len(prompt)` gives that offset. Omitting it selects the
  whole document. The first token is never scored without previous context.
- The tokenizer sees the full string once. If a subword spans the boundary,
  choose an offset at a token edge. For a tokenizer that merges a leading
  space into the following word, include that space in the answer.
- `--format lines` treats each line as one complete document. LF and CRLF
  separate lines. Other whitespace stays in the text.
- Score masks select targets in `score-stock`. All rows, including the
  prompt, are still available to `pack-stock` and `profile-stock`.

## Repeat a conversion

Record the JSON report with the original model configuration. The report
contains no source text or file paths. Choose a fresh destination and pass
the original digests to enforce identical bytes.

| Option | Checked bytes |
| --- | --- |
| `--expect-input-sha256` | Decompressed source including separators and skipped lines |
| `--expect-tokenizer-sha256` | Exact tokenizer JSON file, applicable to subword mode |
| `--expect-output-sha256` | Complete token JSONL including the final LF |

Use lowercase hex. Gzip is detected from file contents. A failed conversion
discards the temporary output. An existing destination is never replaced,
including when a second producer creates it during the run.

The default limits are 1 GiB of decompressed source, 64 MiB of tokenizer
JSON, 16 MiB per source or output line, 1,048,576 tokens per document
including markers and 8 GiB of total output. See `slatequant prepare-text --help`
for independent overrides. An all-empty result is rejected. If the report
has tokens but zero targets, check the document lengths and prompt offsets
before scoring. The count assumes all windows are consumed.
