# Allocate decoder precision under two byte limits

[Project guide](../README.md) · [Model files](stock-models.md) · [Python planner](calibration.md#select-mixed-precision-under-a-byte-budget)

Use `estimate-stock` to check a layer menu against actual local Safetensors.
Use `budget-stock` to fit the menu, rank whole models on new documents, and
optionally export one model after a held-out check. Both commands support
GPT-2, Llama, Mistral, OPT and Falcon.

## Choose which bytes to verify

By default, estimation checks every weight and any tied copies. It reads
the payload in chunks and prices the model using
only shapes, aliases and dtypes. The model byte limits still apply. The
full search loads actual decoder weights for calibration and scoring.

- Add `--headers-only` for a preliminary estimate. It checks configuration,
  file sizes, shard ownership, shapes and names. It cannot detect nonfinite
  values or mismatched copies of tied parameters. The source report has
  `payload_verified` set to false and omits the model digest.
- Use `--with-source` for a verified estimate with the model SHA-256.
  Use that digest with `--expect-model-sha256` in later runs. A requested
  digest is incompatible with a header-only estimate.
- With `--input-profile`, add `--with-source` to include the metric,
  projection fingerprints and any fit window ranges. This mode requires
  the payload and cannot use `--headers-only`. The
  estimator verifies the parameter fingerprints against streamed FP32
  values, including widened FP16 and BF16 parameters. The residual width
  sets the storage price. The search ranks actual columns during fitting.

With a [verified token split](token-splits.md#choose-precision-then-measure-the-saved-checkpoint),
replace the two document paths and `--held-out` with `--token-split parts`.
This mode requires all three roles. Set `--expect-split-sha256` to the
digest recorded at preparation. All partitions are checked before fitting,
even if `--max-windows` uses only their first few records.

## Run a complete search

Run these commands from a checkout after installing the stock dependencies.
The two-block decoder uses the same [text](../examples/byte-corpus.txt)
as the stock decoder walkthrough. Training consumes
the leading bytes. The last 1,024 bytes supply disjoint regions of 256 fit,
256 ranking and 512 held-out tokens. Each byte is one token. The first
decoder block has four projections, giving 16 assignments before filtering.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
python examples/train_byte_model.py examples/byte-corpus.txt allocation-run \
  --split-ranking --steps 32 --seed 1294
cd allocation-run
python - <<'PY'
import json
from pathlib import Path

menu = {
    "compact": {"bits": 4, "activation_bits": 4, "group_size": 32},
    "wide": {"bits": 8, "activation_bits": 8, "group_size": 32},
}
Path("menu.json").write_text(json.dumps(menu), encoding="utf-8")
PY
slatequant estimate-stock dense --menu menu.json --block 0 \
  --max-rows 64 --headers-only --count-checkpoints \
  --max-model-bytes 112000 --max-checkpoint-bytes 160000 > preview.json
slatequant estimate-stock dense --menu menu.json --block 0 \
  --max-rows 64 --with-source --checkpoint-prices > estimate.json
slatequant budget-stock dense fit.jsonl ranking.jsonl \
  --held-out heldout.jsonl --workload byte-suffix \
  --menu menu.json --block 0 --search checkpoint --max-trials 6 \
  --context-size 64 --stride 32 --max-rows 64 --max-windows 16 \
  --ranking-metric logit_kl --seed 1294 --max-held-out-mse 1 \
  --max-model-bytes 112000 --max-checkpoint-bytes 160000 \
  --output chosen --max-shard-bytes 32768 > selection.json
slatequant score-stock chosen dense/config.json heldout.jsonl \
  --reference dense --context-size 64 --stride 32 \
  --workload byte-suffix > losses.json
```

Read the reports in `allocation-run`. The ranking score measures how closely
the selected model reproduces the original predictive distribution. The
separate loss report measures predictions against the observed tokens.

```python
import json
from pathlib import Path
from slatequant import inspect_sharded_model_checkpoint

def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))

preview = read("preview.json")
estimate = read("estimate.json")
selected = read("selection.json")
loss = read("losses.json")
summary = preview.pop("source")
counts = preview.pop("checkpoint_counts")
verified = estimate.pop("source")
price_table = estimate.pop("checkpoint_counts")
assert sum(int(row["assignments"]) for row in price_table["prices"]) == 16
assert not summary["payload_verified"] and "model_sha256" not in summary
assert verified["payload_verified"]
assert preview == estimate
assert verified["model_sha256"] == selected["model_sha256"] == loss["reference_sha256"]
assert selected["checkpoint_sha256"] == loss["checkpoint_sha256"]
inventory = inspect_sharded_model_checkpoint("chosen", max_shard_bytes=32768)
assert selected["status"] == "selected" and selected["search_complete"]
assert len(selected["allocation"]) == 4
assert selected["streams"]["ranking"]["targets"] == 255
assert selected["streams"]["held_out"]["targets"] == loss["scored_tokens"] == 511
assert selected["held_out_report"]["error"]["mean_squared_error"] <= 1
assert estimate["minimum_model_bytes"] <= selected["measured_model_bytes"] <= 112000
assert selected["measured_checkpoint_bytes"] == inventory["checkpoint_bytes"] <= 160000
assert counts["total_assignments"] == "16"
assert counts["menu_sha256"] == price_table["menu_sha256"] == selected["menu_sha256"]
assert int(counts["eligible_assignments"]) == len(selected["trials"]) == 6
assert counts["minimum_checkpoint_bytes"] <= inventory["checkpoint_bytes"]
assert counts["maximum_checkpoint_bytes"] >= inventory["checkpoint_bytes"]
print(selected["allocation"])
print("Complete models scored", len(selected["trials"]))
print("Logical tensor bytes", selected["measured_model_bytes"])
print("Checkpoint bytes", selected["measured_checkpoint_bytes"])
print("Held-out perplexity", loss["dense"]["perplexity"], loss["packed"]["perplexity"])
```

## Restore selected layers

To decide which layer to return to FP32, use `sensitivity-stock` with the
original packing source and ranking records. The command checks every
unpacked tensor against that source. Each trial starts from the unchanged
checkpoint. In this example all four projections in the first block are
packed. Stay in `allocation-run` and run the following commands.

```sh
slatequant sensitivity-stock chosen dense/config.json ranking.jsonl \
  --reference dense --workload byte-ranking --context-size 64 --stride 32 \
  --group-by layer --max-trials 4 --objective mean_kl \
  --max-model-bytes 125000 --max-checkpoint-bytes 160000 \
  --max-logit-bytes 24576 --output restored --output-shard-bytes 16384 \
  > sensitivity.json
slatequant score-stock restored dense/config.json heldout.jsonl \
  --reference dense --workload byte-suffix --context-size 64 --stride 32 \
  --compare-distributions > restored-scores.json
```

```python
import json
from pathlib import Path
from slatequant import inspect_model_checkpoint

ranking = json.loads(Path("sensitivity.json").read_text())
scores = json.loads(Path("restored-scores.json").read_text())
winner = ranking["selection"]["winner"]
saved = inspect_model_checkpoint("restored", max_shard_bytes=16384)
assert len(ranking["trials"]) == 4
assert ranking["baseline"]["scored_tokens"] == 255
assert scores["scored_tokens"] == 511
assert saved["tensor_bytes"] == winner["tensor_bytes"] <= 125000
assert saved["checkpoint_bytes"] == winner["checkpoint_bytes"] <= 160000
assert ranking["reference_sha256"] == scores["reference_sha256"]
assert ranking["output"]["checkpoint_sha256"] == scores["checkpoint_sha256"]
print("Restored paths", winner["layers"])
print("Ranking KL", winner["score"])
print("Held-out KL", scores["distribution"]["dense_to_packed_kl"]["mean"])
```

Trial zero retains the packed checkpoint. Other trials start at one in
report order. The objective minimizes forward KL averaged over targets
(`mean_kl`), its maximum (`peak_kl`), mean total variation (`mean_tv`), or
mean observed token loss (`mean_nll`). Ties favor smaller tensor payloads,
then smaller logical files and lexicographic layer paths. See the
[distribution definitions](distribution-comparison.md#read-the-numbers).
Changes in the report are restored minus packed. A negative KL change
means improved agreement with the dense model. Check the held-out loss
separately after freezing the selection.

Repeat `--layer PATH` to select individual packed projections. Use
`--group-by block` to restore the selected projections within each block
together, or `--group-by joint` for a single combined trial. A fully dense
trial provides a control and cannot be written as a packed checkpoint.
The entire request must fit `--max-trials`. The tool reads ranking records
once and shares the dense backbone pass across trials. Each extra trial
adds one candidate forward pass per scored window.

With `--token-split`, sensitivity analysis requires a ranking partition.
Use `score-stock` with the same manifest for the held-out partition.
For repeatable runs pass the three expected SHA-256 digests for the split,
checkpoint and reference. The Python entry point is
`slatequant.analyze_stock_sensitivity`. Keep the input and output paths separate.
`--max-shard-bytes` limits incoming parts. Omit `--output-shard-bytes`
for a single output file. The checkpoint cap excludes the shard index.
If no checkpoint fits, `selection.winner` is null and no file is created.
Requesting `--output` or `--require-eligible` makes that case exit with 1.

## Count the assignments that fit

The preview above counts complete label assignments before fitting. All
16 combinations include a packed layer. Six fit both caps. Setting
`--search checkpoint --max-trials 6` scores all six. The search checks
the predicted file length against each bound model before scoring it.
If the smallest possible file exceeds the cap, the search can stop
before reading any fit or ranking windows.

Use `--count-checkpoints` without byte limits to include every assignment
that can be serialized. The counter skips entirely dense allocations and
manifests over 4 MiB. It counts different labels with equal prices
separately. The assignment counts are decimal strings, so a reader can
recover large integers without rounding. If no assignment fits, the two
checkpoint size bounds are null.

The counter merges equal partial prices. Its default work limits are
32,768 distinct states per layer and 2,000,000 transitions overall.
Adjust `--max-count-states` or `--max-count-transitions` if needed.
Exceeding either aborts the estimate without publishing partial counts.
For Python pass `checkpoint_budget=CheckpointBudget(112000, 160000)` to
`inspect_stock_model` with the same precision plan and read
`report["precision"]["checkpoint_counts"]`.

## Pin the requested layer choices

The `menu_sha256` in `checkpoint_counts` binds the expanded layer paths,
labels, resolved geometry, fitting settings and residual policy. It has
the same value in the header preview, verified price table and selection
above. Key ordering does not matter. Automatic defaults and equivalent
explicit settings such as an activation width of eight for symmetric W4
produce the same identity.

Pass this value as `--expect-menu-sha256` to `budget-stock` to reject a
changed menu before consuming calibration windows. In Python, use
`expected_menu_sha256` with `plan_stock_budget`. For example, moving
from clipping to GPTQ may leave all byte counts unchanged. The two menus
still have distinct identities.

The digest describes the menu before resolving columns from saved input
profiles. It does not cover profile values, source weights, input tokens
or search limits. Keep the profile with your run and pin the model and
split separately using `--expect-model-sha256` and `--expect-split-sha256`.

## Test several limits with one price table

`--checkpoint-prices` adds a sorted distribution to the count. Each row
specifies a tensor size, a checkpoint size and the number of assignments
with those exact prices. The [grid example](../examples/budget_grid.py)
uses only the Python standard library and the verified estimate. Run it
inside `allocation-run` to compare two file limits at a fixed tensor cap.

```sh
python ../examples/budget_grid.py estimate.json --target 6 \
  --limit 112000,117000 --limit 112000,160000 --limit 0,160000 > grid.json
```

```python
import json
from pathlib import Path

small, large, empty = json.loads(Path("grid.json").read_bytes())["limits"]
assert int(small["eligible_assignments"]) + int(small["excluded_by_file_limit"]) == 6
assert large["eligible_assignments"] == "6"
assert large["target_checkpoint_bytes"] == small["target_checkpoint_bytes"]
assert small["additional_checkpoint_bytes"] == small["target_checkpoint_bytes"] - 117000
assert empty["target_checkpoint_bytes"] is None
print("Bytes needed for all six assignments", small["target_checkpoint_bytes"])
```

The target price is the smallest file cap admitting the requested number
of labels. Tied prices count all matching labels. A null price means the
table has too few matches at that model limit. The grid refuses requests
outside the original filters. Use an unfiltered estimate to explore larger
budgets. Each input report is limited to 32 MiB and each count to 32,768
decimal digits.

## Look up the best precision at tighter limits

A complete checkpoint search can answer new questions about the same
scored models without refitting. Stay in `allocation-run`. First compare
both reports using the [search checker](../examples/check_budget_report.py).
Then compute the [frontier](../examples/precision_frontier.py).

```sh
python ../examples/check_budget_report.py estimate.json selection.json > checked.json
python ../examples/precision_frontier.py estimate.json selection.json \
  --limit 112000,160000 --limit 112000,117000 --limit 0,0 > frontier.json
```

```python
import json
from pathlib import Path

audit = json.loads(Path("checked.json").read_bytes())
curve = json.loads(Path("frontier.json").read_bytes())
grid = json.loads(Path("grid.json").read_bytes())
assert curve["search"]["search_sha256"] == audit["search_sha256"]
assert grid["estimate_sha256"] == audit["estimate_sha256"]
original, reduced, empty = curve["limits"]
assert original["scored_assignments"] == 6
assert original["best_ranked"] == audit["winning_trial"]
assert reduced["scored_assignments"] == int(grid["limits"][0]["eligible_assignments"])
assert reduced["best_ranked"]["checkpoint_bytes"] <= 117000
assert empty["best_ranked"] is None
for trial in curve["frontier"]:
    print(trial["tensor_bytes"], trial["checkpoint_bytes"], trial["ranking_score"])
```

The checker requires a verified estimate and an accepted, complete
`checkpoint` search. It checks source and menu identities, layer prices,
unique assignments, the file-size distribution, additive losses and the
recorded winner. Preserve trusted copies of the two files. Agreement
between the reports alone cannot authenticate their origin or prove that
the reported scores reproduce on another machine.

Each frontier item wins for at least one pair of byte limits. Lower
ranking loss wins first. Ties prefer fewer tensor bytes, then a smaller
checkpoint and finally the alphabetically first label vector in sorted
layer order. Limits outside the original search are rejected. The script
does not open a model or choose by held-out scores. A different winner
still needs its own export and evaluation on independent data.

## Predict the exact checkpoint size

Choose one menu label for each selected layer. The assignment JSON must
be a nonempty object of at most 1 MiB. Here the search result supplies a
known assignment so the predicted number can be checked against a
published file. Before training, write your proposed labels directly.

```sh
python - <<'PY'
import json
from pathlib import Path

selected = json.loads(Path("selection.json").read_bytes())
with Path("assignment.json").open("x", encoding="utf-8") as output:
    json.dump(selected["allocation"], output)
PY
slatequant estimate-stock dense --menu menu.json --block 0 --max-rows 64 \
  --allocation assignment.json --headers-only > assigned.json
```

```python
import json
from pathlib import Path
from slatequant import inspect_model_checkpoint

priced = json.loads(Path("assigned.json").read_bytes())
saved = inspect_model_checkpoint("chosen")
receipt = priced["checkpoint"]
assert receipt["tensor_bytes"] == saved["tensor_bytes"]
assert receipt["checkpoint_bytes"] == saved["checkpoint_bytes"]
assert receipt["manifest_bytes"] + 16 == saved["header_bytes"]
assert receipt["packed_projections"] == saved["projections"]
assert receipt["manifest_within_limit"]
```

The calculation includes the compact JSON manifest, framing and checksum
of a complete checkpoint. Repartitioning leaves this length unchanged.
File names and the separate shard index are excluded. The encoded manifest
must fit 4 MiB. An assignment that keeps all layers dense has no portable
packed representation, so its manifest and checkpoint lengths are null.
Prices do not predict which choice will score best.

## Fit just one assignment

Reuse the chosen labels with the original settings. The same fit rows
are sampled for each layer from a seed and its registered path. Restricting
the menu avoids fitting the remaining choices. This example rebuilds the
previous winner as a single file and checks its digest against the
earlier shards. It uses the ranking partition to check reproduction and
leaves the held-out file closed.

```sh
slatequant budget-stock dense fit.jsonl ranking.jsonl \
  --search fixed --allocation assignment.json --menu menu.json --block 0 \
  --context-size 64 --stride 32 --max-rows 64 --max-windows 16 \
  --workload byte-suffix --ranking-metric logit_kl --seed 1294 \
  --max-model-bytes 112000 --max-checkpoint-bytes 160000 \
  --output refit.qmc > refit.json
```

```python
import json
from pathlib import Path
from slatequant import inspect_model_checkpoint

original = json.loads(Path("selection.json").read_bytes())
refit = json.loads(Path("refit.json").read_bytes())
assert refit["search"] == "fixed" and refit["allocations_considered"] == 1
assert refit["fixed_allocation"] == original["allocation"]
assert refit["trials"][0] in original["trials"]
for key in ("menu_sha256", "model_sha256", "ranking_report", "checkpoint_sha256"):
    assert refit[key] == original[key]
assert "held_out" not in refit["streams"]
saved = inspect_model_checkpoint("refit.qmc", expected_checkpoint_sha256=original["checkpoint_sha256"])
assert saved["checkpoint_bytes"] == original["measured_checkpoint_bytes"]
```

For a different budget, use the `allocation` inside the selected
`best_ranked` entry in `frontier.json`. A fixed run must pack at least
one projection. Its `search_complete` refers to the requested assignment.
Use the original menu and both identity pins when rebuilding from a
saved report. In Python pass `search="fixed"` and `fixed_allocation`
to `plan_stock_budget`. The reported sample capacity includes only the
chosen options, while the menu digest covers all the original labels.

## Configure a run

- Repeat `--layer` with individual backbone paths, repeat `--block` with
  zero-based indices, or use `--all-blocks`. Each selected projection can
  receive a different precision. Embeddings and the vocabulary head remain
  unchanged.
- Each key in `--menu` names a choice. Its value supplies
  `LayerCalibrationOptions` fields, including the residual policy, weight
  method and activation format. Use JSON `null` to allow a dense choice.
  Without a menu the choices are W4A4 and W8A8, each with group size 128.
  The menu size limit is 64 KiB.
- Keep fit, ranking and held-out files separate. The reader rejects aliases
  of the same file. Check your own split for duplicate content across files.
  Fit consumes all tokens in disjoint chunks. Ranking and held-out scoring
  use [the JSONL target mask](stock-models.md#use-an-existing-model) and
  exclude previously scored overlap. Prompt-only windows consume part of
  the per-file window limit.
- `--search pareto` shortlists models by the sum of isolated errors and
  tensor bytes. `--search joint` retains competing assignments of the
  same size. Its trial count includes models rejected by the file limit.
  `--search checkpoint` applies that limit before spending a trial and
  always requires a packed layer, even without an output path or a cap.
  All three modes rank complete models on logit KL or MSE. A small trial
  limit can leave viable alternatives unexplored.
- `--max-held-out-mse` requires an independent held-out file. It gates the
  chosen model after ranking. A rejection ends the run without trying a
  different model on those held-out tokens. A zero limit requires exact
  equality.

## Read the budgets

| Control | Includes | Excludes |
| --- | --- | --- |
| `--max-model-bytes` | Unique registered model tensors, including untouched layers | Archive metadata and runtime buffers outside the model |
| `--max-checkpoint-bytes` | Complete portable file including its manifest and checksum | Shard index and filesystem overhead |
| `--max-shard-bytes` | Each output shard individually | Index size and sum of all shards |
| `--max-sample-bytes` | Peak fit reservoirs and replay capacity for IDs and masks | Deep copies of the decoder, packed candidates, fitting workspaces and logits |
| `--max-rows` | Reservoir rows per projection | Total tokens consumed from the fit file |
| `--max-windows` | Window count per file | Token count before parsing each JSONL line |

The planner holds several independent model copies while ranking. For a
large decoder, test a short context and a small selection first. Keep the
input files unchanged until the process exits. A budget on logical tensor
bytes cannot guarantee that an entire run fits in memory.

## Diagnose a missing checkpoint

A run without `--output` writes its report to standard output. Requesting
an output or a checkpoint cap requires at least one packed projection.
Provide a fresh destination. Existing files and directories are preserved.

| Exit | Status | Meaning |
| ---: | --- | --- |
| 0 | `selected` | One allocation passed the requested checks |
| 1 | `infeasible` | The smallest full-model payload exceeds the tensor limit |
| 1 | `checkpoint_infeasible` | A byte bound or a complete search ruled out every packed assignment |
| 1 | `search_exhausted` | No examined allocation qualified within the search limits |
| 1 | `held_out_rejected` | The independent error gate rejected the selected allocation |
| 2 | Argument or execution error | Check standard error for the invalid input or I/O failure |

If a shard publication reports a durability error after renaming, inspect
the directory before retrying. A directory may exist even when syncing its
parent failed.
