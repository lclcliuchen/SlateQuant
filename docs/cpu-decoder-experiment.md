# Compare packed and dense GPT-2 on CPU

[CPU inference](cpu.md) · [Projection experiment](cpu-projection-experiment.md) · [Stock models](stock-models.md) · [Decoder experiment](../examples/cpu_decoder.py)

Install SlateQuant with the stock runtime dependencies available locally. The
experiment loads or constructs a GPT-2 model on CPU, packs its attention
and MLP projections, and scores the same fixed continuation against the
dense model. The example uses one PyTorch math thread and needs no model
download.

## Run the seeded decoder

The default model is a small GPT-2 with deterministically initialized
weights. Its 129-feature hidden representation exercises an irregular
input width. Change the prefill chunk size to measure different row
counts on the same prompt.

```sh
python examples/cpu_decoder.py --prompt-length 128 --prefill-chunk-size 128 \
  --continuation-length 12 --repeats 7 > decoder.json
```

## Use local trained weights

Create a small trained byte model with the project's offline training
example. Its held-out byte array supplies the prompt and continuation.

```sh
python examples/train_byte_model.py examples/byte-corpus.txt cpu-byte-run --steps 32
python examples/cpu_decoder.py --model cpu-byte-run/dense \
  --tokens cpu-byte-run/heldout.jsonl --prompt-length 32 \
  --continuation-length 16 --prefill-chunk-size 32 > trained-decoder.json
```

The local model directory must contain a GPT-2 configuration and
Safetensors weights. The token file is one JSON array of vocabulary IDs.
The first requested IDs form the prompt and continuation. Use a local
token sequence from the model's vocabulary when benchmarking another
trained GPT-2. Model preparation runs before timing and keeps both the
dense and packed decoder in memory. `--max-model-bytes` bounds the local
template and serialized tensor sizes individually.

## Interpret the comparison

The default packed and dense measurements alternate in the paired
benchmark. The Torch-only packed trial runs separately on the same packed
weights and token IDs. The report checks that every packed continuation
score is identical across the two CPU backends. It also records actual
native projection calls by row count, precision and sparsity during
verification outside timing.

`first_score` includes request validation and prompt prefill.
`following_scores` measures cached continuation. Compare the reported
model tensor bytes and peak cache bytes alongside latency. The dense
comparison reports top-1 agreement and differences in negative log
likelihood. The seeded workload is a correctness and latency fixture.
Use trained weights with held-out tokens to study quality.

Match the model tensor and token fingerprints across runs before
comparing timing or score changes. The report includes each packed token
score, so you can count matching prediction IDs and compute the largest
absolute difference in negative log likelihood across PyTorch builds. The local-source
digest identifies the Safetensors configuration and values used to load
the dense model.
