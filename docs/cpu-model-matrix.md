# Compare packed CPU inference across decoder families

[CPU inference](cpu.md) · [Stock models](stock-models.md) · [Model matrix example](../examples/cpu_model_matrix.py)

Run the matrix with an installed SlateQuant build and its stock runtime dependencies. It
constructs small seeded GPT-2, Llama, OPT, Falcon, and Mistral models from local
Transformers classes. Each model has one decoder block and a 64-feature hidden
representation. The stock block plan selects the projections to pack, including
GPT-2 Conv1D and Falcon's combined query, key, and value projection. Every model
uses the same token IDs on one CPU math thread. No checkpoint download is needed.

```sh
python examples/cpu_model_matrix.py --prompt-length 32 --continuation-length 8 \
  --prefill-chunk-size 32 --repeats 7 > stock-matrix.json
```

The default uses dense packed W4A4 with 32-feature groups, float16 minimum-offset
activation quantization, and floating-point residual columns. Use `--family`
repeatedly to select a subset. For example, compare the 2:4 W8A8 path on the OPT
and Mistral fixtures with a smaller prefill chunk.

```sh
python examples/cpu_model_matrix.py --family opt --family mistral --bits 8 \
  --sparsity 2:4 --prefill-chunk-size 8 > sparse-matrix.json
```

The report compares the installed default backend and the Torch-only packed
backend. It requires identical packed continuation scores and records native
projection calls outside timing. The default and dense trials alternate. The
Torch-only timing samples run separately against the same packed tensors. Model
construction and weight packing finish before the first trial.

Inspect `peak_cached_tokens` with the configured `sliding_window`. The Mistral
fixture uses a 16-token attention window and retains at most 15 cached tokens.
The other fixtures grow the cache through the prompt and all but the final
scored target. The report also records model tensor bytes, peak cache bytes,
top-1 agreement against the dense reference, and negative log likelihood
differences. The seeded weights exercise the layouts and scoring paths. For a
held-out quality comparison with trained weights, use the [GPT-2 decoder
experiment](cpu-decoder-experiment.md).

When comparing wheels or PyTorch builds, match each family's tensor and token
fingerprints first. Native and Torch scores must match within a build. Across
builds, compare `predicted_id` and `negative_log_likelihood` in `packed_scores`
because floating-point attention can change score bits. Use the timing samples
and the observed dispatch together when interpreting performance.
