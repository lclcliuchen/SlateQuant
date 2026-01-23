# From a local decoder to a packed checkpoint

This workflow uses CPU PyTorch and local Safetensors. It supports the stock
GPT-2, Llama, Mistral, OPT and Falcon causal language model classes. Use model
weights you already have or train a small model with the included example.
The loader reads local files and selects built-in classes. It does not fetch a
tokenizer, load a Python module from the model directory, or load pickle files.

For a corpus of separate documents, the [token split guide](token-splits.md)
shows how to use a single manifest for fitting and evaluation. Two-way splits
support fixed precision. Three-way splits add an independent ranking set.
The [distribution guide](distribution-comparison.md) uses the same files
to measure probability shifts at the scored positions.

## Run the whole pipeline

From the repository root, install the optional dependencies, then keep the
following run on one CPU thread. Start with a new output directory. The
training example reads a [fixed text](../examples/byte-corpus.txt) as bytes and writes a small GPT-2
and three disjoint data regions. The training region supplies random windows
and a prompt. The two suffix regions supply calibration and held-out scoring.

```sh
python -m pip install '.[stock]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
python examples/train_byte_model.py examples/byte-corpus.txt byte-run --steps 32 --seed 1294
cd byte-run
slatequant pack-stock dense fit.jsonl packed \
  --all-blocks --progressive --int8-down --context-size 64 \
  --max-rows 64 --bits 4 --activation-bits 4 --group-size 32 \
  --weight-method gptq --keep 2 --seed 1294 > fit-report.json
slatequant score-stock packed dense/config.json heldout.jsonl \
  --reference dense --workload byte-suffix --context-size 64 \
  --stride 32 > evaluation.json
slatequant decode packed dense/config.json prompt.json \
  --max-new-tokens 4 > generation.jsonl
slatequant benchmark-stock packed dense/config.json heldout.jsonl \
  --reference dense --workload fixed-prefix --prompt-length 16 \
  --max-targets 8 --warmup 1 --repeats 5 > timing.json
```

The example uses 32 hidden units, four attention heads and two decoder
blocks. It trains on 8,192 next-byte targets. The input file must contain
256 to 1,048,576 bytes. The size of each suffix is the smaller of 512 bytes
and a quarter of the file. The first token in a document supplies context,
so a 512-byte held-out region yields 511 next-byte targets. The overlapped
windows provide context without counting any target twice.

To check the exported files, run the following in `byte-run`.

```python
import json
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))

fit = read("fit-report.json")
score = read("evaluation.json")
assert len(fit["layers"]) == 8
assert len(fit["stages"]) == 2
assert score["scored_tokens"] == read("training.json")["heldout_bytes"] - 1
assert score["comparison"]["top1_agreement_count"] <= score["scored_tokens"]
for variant in ["dense", "packed"]:
    print(variant, score[variant]["perplexity"], score[variant]["top1_accuracy"])
print("Mean change in target loss", score["comparison"]["mean_nll_delta"])
print("Logical bytes", fit["storage"])
timing = read("timing.json")
assert timing["scored_tokens"] == 8
for report in (score, timing):
    assert report["checkpoint_sha256"] == fit["checkpoint_sha256"]
    assert report["reference_sha256"] == fit["model_sha256"]
backend = fit["attention_implementation"]
assert backend == score["attention_implementation"] == timing["attention_implementation"]
print("Attention", backend)
for side in ["reference", "candidate"]:
    times = timing[side]["timings"]
    print(side, times["following_scores"]["scores_per_second"])
```

The training report includes the SHA-256 of the exact input bytes. Record
that digest, the seed, dependency versions and the run commands alongside
any numerical comparison. Editing the source text changes the training data.
A lower perplexity is better. `mean_nll_delta` is the packed mean loss minus
the dense mean loss. The byte counts sum registered tensor payloads and
exclude container metadata, temporary tensors and runtime overhead.

Compare `attention_implementation` in packing, search, scoring and cached
benchmark reports. A model trained with eager attention can select SDPA
when reloaded from a configuration that omits `attn_implementation`.
This can change low-order logits even when every weight is identical.
For a matched comparison, use the same local configuration throughout
and check this field after loading. Paired scoring rejects a reference
that uses a different attention implementation.

Here `heldout.jsonl` contains a single JSON array. The benchmark treats
its first 16 tokens as context and scores the next eight targets, always
feeding the observed token. The [benchmark protocol](benchmarks.md)
describes the intervals and the differences from free-running generation.

## Pin the weights for a later evaluation

Save the original fit report separately. On a rerun, pass its two digests
to check the checkpoint and the dense reference before scoring. For example,
from the same `byte-run` directory, verify the published file and move the
same logical checkpoint into temporary 8 KiB shards.

```python
import json
import subprocess
import sys
import tempfile
from pathlib import Path

fit = json.loads(Path("fit-report.json").read_text(encoding="utf-8"))
pin = ["--expect-checkpoint-sha256", fit["checkpoint_sha256"]]
source = ["--expect-reference-sha256", fit["model_sha256"]]
cli = [sys.executable, "-m", "slatequant"]
with tempfile.TemporaryDirectory() as work:
    shards = Path(work) / "checkpoint"
    subprocess.run([
        *cli, "shard-checkpoint", "packed", shards, *pin, "--max-shard-bytes", "8192"
    ], check=True)
    scored = json.loads(subprocess.check_output([
        *cli, "score-stock", shards, "dense/config.json", "heldout.jsonl",
        "--reference", "dense", *source, *pin, "--workload", "byte-suffix",
        "--context-size", "64", "--stride", "32",
    ]))
original = json.loads(Path("evaluation.json").read_text(encoding="utf-8"))
assert scored == original
```

The checkpoint digest covers every byte including the checksum footer.
For a directory, the reader verifies each shard and hashes the concatenated
bytes in manifest order. Changing part sizes preserves that digest. The
[dense digest](stock-inspection.md#reproduce-a-model-digest) instead covers
the stock configuration and every named weight. It has a different domain.
Keep the same trusted configuration, tokenizer and input data for reruns.

Use both options with `benchmark-stock` for paired latency comparisons.
`decode` accepts the checkpoint option alone and checks it before emitting
any tokens. A successful `budget-stock --output` also reports the saved
checkpoint digest. Rejected allocations have no output digest.

## Use an existing model

Start with [a header inspection](stock-inspection.md) to check the file layout,
estimate memory after loading and see how much key and value data the decoder
retains. A full scan can also check the tensors against a known digest.

Supply a local directory with a `config.json` and either `model.safetensors`
or a `model.safetensors.index.json` with its listed shards. Use flat shards
beside the index or one [complete TorchArchive generation](stock-inspection.md#shard-generations).
The reader validates the tensor names, shape, dtype,
region boundaries and shared weights against the model definition before
returning an evaluation-mode CPU model. Narrow floating data may be widened
to the template dtype. Keep the exact configuration file for decoding.

Convert [local text and prompts](text-data.md) or provide a UTF-8 JSON Lines
file of token IDs directly. Each nonempty line is a document. Specify a
list of token IDs or an object containing `tokens` and an optional Boolean
`score_mask` with one entry per token. These two records are independent.

```jsonl
[3, 1, 4, 1, 5, 9]
{"tokens":[2,6,5,3,5],"score_mask":[false,false,true,true,true]}
```

Use the same tokenizer and special-token policy for calibration, scoring
and prompts. A masked token still contributes context. Calibration consumes
disjoint windows and considers every activation row, even at masked
positions. Scoring honors the mask on prediction targets. Decoding takes
one JSON array rather than JSON Lines.

## Select projections

Choose exactly one of the three selection modes.

| Mode | What is fitted |
| --- | --- |
| `--layer PATH` | One registered backbone projection. Repeat for distinct paths. |
| `--block N` | All attention and feed-forward projections in zero-based block `N`. Repeat to select multiple blocks. |
| `--all-blocks` | Every supported decoder block, in model order. |

Block selection leaves embeddings, the vocabulary head and any input/output
adapters unchanged. The `--int8-down` option gives the feed-forward output
both eight-bit weights and eight-bit activations. It applies only to block
selection. Other projections retain the requested precision.

| Family | Prefix for block 0 | Projections per block | Feed-forward output |
| --- | --- | ---: | --- |
| GPT-2 | `transformer.h.0` | 4 | `mlp.c_proj` |
| Llama, Mistral | `model.layers.0` | 7 | `mlp.down_proj` |
| OPT | `model.decoder.layers.0` | 6 | `fc2` |
| Falcon | `transformer.h.0` | 4 | `mlp.dense_4h_to_h` |

Use `--progressive` with block selection to fit later blocks against earlier
packed blocks. Each stage reports paired activation counts and the mean
squared and maximum absolute differences between the dense and packed
prefixes. The first selected block has no packed prefix. Nonzero drift in
later stages measures the change reaching those inputs. Evaluate the final
model on held-out data to determine its effect on predictions.

The importer owns both decoder graphs. They have separate module registries
and share the unmodified dense weights and buffers. Each block replacement
changes only the packed graph. This avoids copying the full parameter set at
each stage. When you pass your own model and forward adapter to
[`calibrate_model_progressively`](calibration.md#calibrate-layers-in-forward-order),
the library isolates the copies so your adapter cannot modify the original
parameters through those graphs.

## Plan resources and recover from an error

Use [precision search](precision-search.md) to price several options on the
same weights. It can select different precisions for the attention and MLP
projections within a block and check the result on a separate token file.

| Limit | Default | Scope |
| --- | ---: | --- |
| `--max-template-bytes` | 4 GiB | Tensor capacity of the constructed CPU model |
| `--max-tensor-bytes` | 32 GiB | Serialized tensor data, aggregated across shards |
| `--max-sample-bytes` | 256 MiB | Activation samples, optional peak profiles and retained replay tokens |
| `--max-rows` | 128 | Sampled activation rows per selected projection |
| `--max-windows` on `pack-stock` | 32 | Input windows consumed before any progressive replay |
| `--max-line-bytes` | 16 MiB | Raw JSONL record bytes, including its line ending |
| `--max-document-tokens` | 1,048,576 | Tokens per consumed record |

One-pass calibration retains a sample for every selected projection.
Progressive calibration needs one set of samples for the first stage and
two for each later stage. The capacity check takes the largest stage and
adds eight bytes per possible replay token. It excludes model tensors, prompt
parsing, attention intermediates and the fitting workspace. Fit
fewer blocks or decrease the row and window limits to reduce memory use.

With `--max-shard-bytes N` the output is a new directory of shards. Without it
the output is a new file. Keep a previous checkpoint intact by choosing a
fresh destination. A failed load or calibration produces no checkpoint. If
the operation reports a durability error after a rename, inspect the published
directory before retrying. Keep the input files unchanged throughout a run.

See the [project guide](../README.md) for projection-level controls, the
packed representation and CUDA inference.
