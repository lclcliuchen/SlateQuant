# Compare probability distributions after quantization

A compressed decoder can keep the same winning token and still move
probability between alternatives. Perplexity only observes the mass assigned
to the recorded target. To inspect the other tokens too, compare the two
conditional distributions at each scored position.

## Run a paired evaluation

Complete the [local decoder example](stock-models.md#run-the-whole-pipeline)
and stay in `byte-run`. Reuse the same dense and packed weights, token
file, context size and stride. Set `--max-logit-bytes` to 24,576 to give
four complete 256-token vocabulary rows room in the scoring matrices.

```sh
slatequant score-stock packed dense/config.json heldout.jsonl \
  --reference dense --workload byte-suffix --context-size 64 --stride 32 \
  --compare-distributions --max-logit-bytes 24576 > distribution.json
```

Compare the model identities with the fit record before interpreting the
results. To require these identities before scoring, pass
`--expect-checkpoint-sha256` and `--expect-reference-sha256` using the
digests from a separately retained fit record.

```python
import json
from pathlib import Path

report = json.loads(Path("distribution.json").read_text())
fit = json.loads(Path("fit-report.json").read_text())
assert report["checkpoint_sha256"] == fit["checkpoint_sha256"]
assert report["reference_sha256"] == fit["model_sha256"]
distances = report["distribution"]
assert distances["scored_tokens"] == report["scored_tokens"] == 511
assert report["logit_blocks"]["peak_logit_bytes"] <= 24576
for name, metric in distances.items():
    if name == "scored_tokens":
        continue
    print(name, metric["mean"], metric["maximum"], metric["first_maximum"])
    assert 0 <= metric["mean"] <= metric["maximum"] + 1e-12
    where = metric["first_maximum"]
    assert where["document"] == 1
    assert where["window_start"] < where["target"] < where["window_start"] + 64
```

## Read the numbers

Let `p` denote the dense probability vector and `q` the packed vector.
Each expression sums over the whole vocabulary for one target.

| Field | Expression | Interpretation |
| --- | --- | --- |
| `dense_to_packed_kl` | Σ p log(p / q) | Expected additional loss in nats under the dense model |
| `packed_to_dense_kl` | Σ q log(q / p) | Reverse direction, giving more weight to alternatives favored after packing |
| `total_variation` | ½ Σ abs(p − q) | Largest absolute probability shift over any set of tokens |
| `squared_hellinger` | ½ Σ (√p − √q)² | Symmetric distance in square-root coordinates, squared |
| `max_probability_delta` | max abs(p − q) | Largest absolute change for one token |

The last three values range from zero to one. Each `mean` weights scored
targets equally across windows and documents. The `maximum` is accompanied
by its first occurrence in evaluation order. `document` starts at one,
while `window_start` and `target` are zero-based token offsets within that
document. For a verified split these offsets refer to the held-out file.
The location omits token IDs and source text. Use the same input to look
up the target locally. A prefix run with `--max-windows` covers only the
selected windows, including windows whose targets are all masked.

## Choose the memory budget

Set `compare_distributions=True` and `reference=...` on
`score_stock_checkpoint` for the Python API. The comparison uses the CPU
backbone once per model per scored window. It selects the requested
positions and projects them through the dense FP32 output heads.

The default limit is 4 MiB for the logit and distance matrices. Each
element needs space for up to three simultaneous FP64 values, so the
minimum is 24 bytes. At least `24 × vocabulary_size` bytes lets the scorer
normalize and reduce each complete row with one projection per model.
Smaller budgets require a first pass for normalization and a second
projection of each vocabulary tile to measure distances. Different tile
shapes can change the low bits of FP32 matrix products.

`logit_blocks` reports the configured limit, peak budgeted matrix bytes,
number of head multiplications and logical rows projected. The limit
excludes model parameters, hidden states for both decoders, attention,
per-target vectors and library workspace. Measure resident memory on the
deployment host separately.
