# Reuse activation statistics across packing runs

[Start here](../README.md) · [Stock models](stock-models.md) · [Precision search](precision-search.md)

A fixed set of floating columns helps isolate the effect of a new weight
fitting method. Collect the input statistics once on the dense model.
Then choose columns by peak or root mean square (RMS) across all observed
rows. The collection step keeps two vectors per projection. Fitting
uses a separate, bounded reservoir of actual examples.

With [verified token splits](token-splits.md), use
`slatequant profile-stock dense stats.ap --token-split parts --all-blocks --context-size 64`.
Only fit rows contribute. The profile records both model and data digests,
context size and the ranges of windows that actually reached the model.
See [pooling disjoint windows](token-splits.md#pool-disjoint-windows)
to combine separate runs while preserving this information.

## Profile two token partitions

First run the [stock decoder walkthrough](stock-models.md#run-the-whole-pipeline)
to train the byte decoder. Start in its `byte-run` directory with one CPU
thread. The calibration file contains a single array of 512 token IDs.
The example divides it at a window boundary. Neither partition contains
ranking or held-out examples.

```sh
python - <<'PY'
import json
from pathlib import Path

tokens = json.loads(Path("fit.jsonl").read_text(encoding="utf-8"))
assert len(tokens) == 512
for name, part in [("first", tokens[:192]), ("second", tokens[192:])]:
    with Path(name + ".jsonl").open("x", encoding="utf-8") as output:
        print(json.dumps(part), file=output)
PY
slatequant profile-stock dense first.jsonl first.ap --all-blocks \
  --context-size 64 --max-windows 3 > first.json
slatequant profile-stock dense second.jsonl second.ap --all-blocks \
  --context-size 64 --max-windows 5 > second.json
slatequant merge-profiles pooled.ap first.ap second.ap > pooled.json
slatequant inspect-profiles pooled.ap --top 4 \
  --layer transformer.h.0.attn.c_attn > attention.json
slatequant pack-stock dense fit.jsonl profiled \
  --all-blocks --progressive --int8-down --context-size 64 \
  --max-rows 64 --bits 4 --activation-bits 4 --group-size 32 \
  --weight-method gptq --keep 2 --seed 1294 \
  --input-profile pooled.ap --profile-metric weighted-rms > profile-fit.json
slatequant score-stock profiled dense/config.json heldout.jsonl \
  --reference dense --workload byte-suffix --context-size 64 \
  --stride 32 > profile-loss.json
```

The next check independently runs one uninterrupted collection. It compares
each column with the merged result and checks the actual columns in the
saved model. Tiny rounding differences in square sums are possible when
adding independent partitions.

```python
import json
from pathlib import Path
import torch
from slatequant import (
    load_input_profiles,
    load_model_checkpoint,
    load_stock_model,
    profile_stock_inputs,
    rank_profile_columns,
)

def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))

pooled = load_input_profiles("pooled.ap")
whole = profile_stock_inputs("dense", "fit.jsonl", context_size=64)
assert pooled.keys() == whole.keys() and len(pooled) == 8
for name, item in pooled.items():
    assert item.rows == 512 and item.calls == 8
    torch.testing.assert_close(item.peaks, whole[name].peaks, rtol=0, atol=0)
    torch.testing.assert_close(item.rms, whole[name].rms, rtol=1e-12, atol=0)

dense = load_stock_model("dense")
expected = rank_profile_columns(dense, pooled, count=2, metric="weighted-rms")
model = load_model_checkpoint("profiled", dense)
report = read("profile-fit.json")
for name, columns in expected.items():
    assert model.get_submodule(name).residual_columns.tolist() == list(columns)
    assert report["layers"][name]["sampled_rows"] == 64

attention = read("attention.json")["layers"]["transformer.h.0.attn.c_attn"]
loss = read("profile-loss.json")
assert loss["scored_tokens"] == 511
print("Profile vector bytes", read("pooled.json")["payload_bytes"])
print("Top RMS columns", [item["column"] for item in attention["top_rms"]])
print("Profiled perplexity", loss["dense"]["perplexity"], loss["packed"]["perplexity"])
```

## Choose the statistic

| `--profile-metric` | Score for one column |
| --- | --- |
| `peak` | Largest absolute activation |
| `rms` | Square root of the sum of squares divided by observed rows |
| `weighted-peak` (default) | Peak times the largest absolute weight in the column |
| `weighted-rms` | RMS times the largest absolute weight in the column |

Each layer keeps the larger of `--keep` and the input width times
`--keep-fraction` rounded down. A tie goes to the lower column index.
For progressive fitting, selection uses the original dense weights.
The next block still sees the packed prefix during fitting.

A profile file can cover a superset of the layers being packed. For a
[precision menu](precision-search.md#configure-a-run), supply the same
`--input-profile` and `--profile-metric` to `estimate-stock` and
`budget-stock`. Each projection uses a single ranking for all automatic
widths. Dense choices, zero-width choices and explicit `residual_columns`
stay fixed. Set a positive automatic width on at least one candidate.

## Collection and file limits

- Pick `--all-blocks`, repeated `--block` indices or repeated `--layer`
  paths. The default collection limit is 32 windows per file. Increase
  `--max-windows` for longer inputs and check the recorded rows and calls.
  Short windows contribute every token, including unscored prompts.
- Split at document or window boundaries. Merging pools squared values
  before dividing by the total row count. It checks repeated input files,
  layer paths, dimensions, aliases and selected parameter hashes.
  Separate files can still contain overlapping text. Changes to embeddings
  or earlier blocks can change the observed statistics without changing a
  selected layer's own parameters. Record the model and corpus revisions.
- Each feature uses 12 bytes for the retained FP32 peak and FP64 square sum.
  The default `--max-profile-bytes` limit is 64 MiB per set. A merge can
  hold an accumulated set and one incoming set plus temporary arithmetic
  buffers. Weights, decoder activations and metadata have separate costs.
- Archives store a bounded JSON header and little-endian vectors followed
  by a SHA-256 checksum. Read them with `load_input_profiles`. Publication
  requires a new output path. A checksum detects corruption. It cannot
  identify the publisher or establish how the input data was collected.

## Coverage and file versions

`--start-window 20 --max-windows 8` processes window indices 20 through
27 if available. Windows are zero-based and never span two documents.
An empty document contributes no windows. A short tail counts as one.
The reported stop is exclusive and can be earlier than requested.
A selection entirely beyond the last window fails without writing output.

| Input mode | Format version | Checks when merging statistics |
| --- | --- | --- |
| Plain JSONL or direct model input | 1 | Projection names, aliases, parameters and geometry |
| Fit partitions with a split digest | 2 | The same checks plus manifest equality, equal context sizes and disjoint window ranges |
| Fit partitions with split and model digests | 3 | All previous checks and an equal model digest across every partition |

The verified header has an additional `origin` entry shared by all layers.
It records `token_split_sha256`, the `fit` role, `context_size` and
`window_ranges`. Adjacent ranges coalesce. Gaps remain visible in
`inspect-profiles` and in `LayerInputProfile.origin.window_ranges`.
An archive with gaps covers only its listed windows. All three formats
use the same vector layout and can be read with `load_input_profiles`.
Merging across versions would discard provenance and is rejected.

The third version adds `model_sha256` to the origin. Consider an embedding
update that leaves a downstream projection untouched. Its parameter digest
will still match even though its observed inputs may have changed.
`estimate-stock`, `budget-stock`, `pack-stock` and `smooth-stock` check the
full source digest automatically when supplied with a version-three profile.
An explicit `--expect-model-sha256` must agree with that digest. Capture new
statistics from the original fit split to upgrade an older archive.

For plain input files, supply an expected digest on each command. The
archive preserves only per-projection bindings in this mode. The in-memory
`rank_profile_columns` API checks those bindings on the actual module.
It has no access to the serialized source. To verify the original weights,
use [a pinned loader](stock-inspection.md#verify-the-weights-and-reuse-the-result)
and avoid changing the loaded model before ranking.

The range checks detect double counting the same window. Repeated
documents at distinct positions in a source still contribute separately.
An exact manifest digest pins dataset order and input formatting, so
rewriting whitespace can require fresh statistics. Use stable paths to
unchanged data across workers.
