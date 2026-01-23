# Train, repack and score two byte decoders

Use this workflow to test a local checkpoint handoff before spending time
on a larger model. A single CPU process trains GPT-2 and Llama with the
same input regions, verifies both exports, changes the shard layout and
fits eight packing policies per model. The script locks in both selections
before scoring either one on held-out text.

## Prepare the environment

Use Python 3.11 or newer in an isolated environment. Install the local
hlb-gpt 2 project with its `stock` extra and the local TorchArchive 3 project.
The command below assumes all three checkouts share one parent directory.
Run from the SlateQuant root. These additional projects are needed for this
example only.

```sh
python -m pip install '.[stock]' '../hlb-gpt[stock]' ../torcharchive
```

For an existing stock model without these two projects, start with the
[local decoder workflow](stock-models.md). The exchange uses the
[byte corpus](../examples/byte-corpus.txt) and requires no downloaded
weights. Both training and scoring use one CPU thread.

## Run the comparison

Choose a new destination. Each model has its own upper limit on the
checkpoint directory in bytes. This includes the JSON shard manifest.
Fitting logs, the original weights and the intermediate archive are kept
outside that directory.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/run_decoder_exchange.py examples/byte-corpus.txt exchange \
  --steps 24 --seed 419 --gpt2-bytes 80000 --llama-bytes 62000
```

Use `--family llama` or `--family gpt2` to run just one decoder.
The [runner](../examples/run_decoder_exchange.py) rejects an existing
destination. It writes `exchange.json` last. Failed runs can leave useful
intermediate artifacts. Keep them separately and use a fresh destination
for the next comparison.

## Verify the saved artifacts

At the end of a trusted run, record the digest of the final report. Save it
separately if you will transfer the folder. Recomputing this value from
received data cannot establish where the artifacts came from.

```sh
EXCHANGE_SHA=$(python -c 'from hashlib import sha256; from pathlib import Path; print(sha256(Path("exchange/exchange.json").read_bytes()).hexdigest())')
python examples/check_decoder_exchange.py exchange \
  --expected-exchange-sha256 "$EXCHANGE_SHA"
```

The [checker](../examples/check_decoder_exchange.py) reads the source and
repacked Safetensors weights, archive digest, policy inventories, fit reports,
ranking, held-out trace and drift statistics. It does not retrain or run
inference. The original training checkpoints and token caches are outside
this check. Run the scorer again to repeat model execution.

## Read the test data

The [trainer](../examples/train_stock_pair.py) accepts UTF-8 input with
at least 2,048 characters and at most 1 MiB. It preserves complete
characters at every boundary, then encodes each byte as an ID in 0–255.
The [corpus audit](../examples/verify_byte_corpus.py) reconstructs the
source in role order. Its start offsets are inclusive and stop offsets
are exclusive, measured in bytes.

| Region | Characters | Consumer |
| --- | ---: | --- |
| Training | All except the last 1,280 | Model updates |
| Validation | 256 | Training metrics and the export logit check |
| Fit | 256 | Activation reservoirs and layer calibration |
| Ranking | 256 | Storage-constrained policy selection |
| Held out | 512 | Evaluation of the frozen winner |

The split isolates positions. Repeated phrases can still appear in several
regions. For separate documents with duplicate handling, see
[verified token splits](token-splits.md).

## Interpret the comparison

[Weight transfer](../examples/transfer_stock_weights.py) reopens a
compressed TorchArchive archive, emits a new Safetensors index, compares
each named tensor hash and verifies the logical model identity. A 49,152
byte shard budget here applies to tensor payloads. The directory limit
used during ranking applies to a complete SlateQuant model with its manifest.

[Calibration](../examples/fit_byte_candidates.py) uses 32-feature groups
and up to 64 sampled input rows per projection. Each later block sees
the packed prefix. The candidates cover W8A8, W4A8, W4A4, affine A4,
GPTQ, two floating residual columns, an FP16 minimum-offset variant with
W8A8 MLP outputs, and 2:4 SparseGPT. A fitted layer may retain clipped
weights when compensation does not help. Check `selected_methods` in
`candidates/candidates.json` for the actual choices.

[Verification](../examples/check_byte_candidates.py) accounts for every
packed projection. [Ranking](../examples/rank_byte_candidates.py) excludes
oversized models, then chooses the lowest mean next-byte negative log
likelihood. Ties prefer the smaller directory, then fewer registered
bytes, then the policy name. [Final scoring](../examples/score_byte_winner.py)
requires an exact replay of that ranking. Use the same runtime and CPU
backend for replay. Report files include the selected checkpoint digest.

The [full-logit check](../examples/trace_byte_loss.py) independently
computes cross entropy in FP64 with 64-token contexts and stride 32.
It counts every target after the first byte once. `top1_agreement_count`
compares packed predictions with dense predictions. `top1_correct` counts
matches to the actual next byte.

The [paired summary](../examples/summarize_byte_loss.py) subtracts dense
loss from packed loss at each target. It draws 2,000 resamples using
circular blocks of 32 adjacent targets and truncates the final block to
the original length. The reported 2.5th and 97.5th percentiles describe
variation within this suffix. They do not capture uncertainty over
training seeds or new text sources.
