# Compare performance on the same inputs

Use `slatequant benchmark` for a saved projection and `slatequant benchmark-stock` for a
complete CPU decoder. Both commands report individual observations in
nanoseconds. Model loading and data transfer to the measured device happen
before the timed calls.

## A reproducible projection workload

Install SlateQuant from the repository root, choose a fresh working directory and
limit numerical libraries to the thread count you intend to compare. This
example uses one thread, a small seeded matrix and two separate batches for
fitting and measurement.

```sh
mkdir bench-run
cd bench-run
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import numpy as np

rng = np.random.default_rng(171)
for name, shape in [("weights", (128, 256)), ("fit", (64, 256)), ("heldout", (16, 256))]:
    values = rng.standard_normal(shape).astype("float32")
    np.save(name + ".npy", values, allow_pickle=False)
PY
slatequant pack weights.npy layer.sqpack --calibration fit.npy --keep 4 \
  --bits 4 --activation-bits 4 --group-size 64 --weight-method gptq
slatequant benchmark layer.sqpack weights.npy heldout.npy \
  --workload hidden --warmup 3 --repeats 17 > result.json
```

The report contains four measurements of the same 16 rows.

| Key under `timings` | Work inside one invocation |
| --- | --- |
| `direct` | Prepare floating-point inputs and run a packed projection. |
| `prepare` | Create a reusable quantized activation snapshot. |
| `prepared` | Apply the layer to that snapshot, excluding its construction. |
| `dense` | Evaluate a dense FP32 linear layer using the supplied weights and bias. |

Select a nondefault bundle member with `--name`. If the dense reference uses
a different bias, pass `--bias`. Otherwise SlateQuant uses the bias stored in the
projection. The direct and prepared paths must return equal tensors before
a result is emitted. The error section compares the direct output with
a dense calculation in CPU float64.

```python
import json
from pathlib import Path

result = json.loads(Path("result.json").read_text(encoding="utf-8"))
for operation, series in result["timings"].items():
    print(operation, series["median_ns"] / 1e3, "microseconds")
assert result["storage"]["dense_float32_payload_bytes"] == 131072
assert result["storage"]["packed_payload_bytes"] == 20512
print("Relative L2 error", result["error"]["relative_l2_error"])
```

The packed payload in this example has 16,384 code bytes, 2,048 scale
bytes, four 64-bit residual column indices and 2,048 bytes of residual
weights. The 2,560 prepared activation bytes belong to the input batch
and are reported separately. A stored payload ratio is a space measure.
Use `direct` to assess latency for a single layer and `prepared` when
several projections really do reuse the same snapshot.

On an NVIDIA device, pass `--device cuda:0` and, if needed, the same
[CUDA options](cuda.md) to `benchmark` and `evaluate`. The timer waits for
the current PyTorch CUDA stream immediately before each timed call and
again before stopping the clock. This measures synchronized host latency,
including dispatch. Requested options are recorded. A shape or architecture
can cause a kernel to fall back, so the option list alone cannot establish
which instructions executed.

## A fixed continuation for two models

Start with the [local decoder example](stock-models.md#run-the-whole-pipeline).
It creates a dense model, a packed model and a held-out token array. From
inside `byte-run`, change the prefill width to compare request shapes.

```sh
slatequant benchmark-stock packed dense/config.json heldout.jsonl \
  --workload eight-targets --reference dense \
  --prompt-length 16 --max-targets 8 --prefill-chunk-size 4 \
  --warmup 1 --repeats 5 > chunked.json
```

The input is a single JSON array. The first `--prompt-length` IDs are the
prompt. All remaining IDs are scored unless `--max-targets` limits how many
tokens are read immediately after the prompt. Every ID in the file must fit the
vocabulary. Check the prompt and target counts and the `token_sha256`
before comparing runs. The digest covers the exact two arrays of consumed
token IDs, serialized as compact JSON. The report omits the token arrays.

Each trial starts with a fresh cache. The models receive identical observed
tokens even if they disagree on the next prediction. They consume EOS as a
target and continue through the selected span. The last target is scored
without an extra model call. Trials must reproduce the same predictions,
target log probabilities and cache measurements within each model.

| Key under each model's `timings` | Interpretation |
| --- | --- |
| `first_score` | Request validation, prompt prefill and the first target score. |
| `following_scores` | Remaining cached updates and target scores. This field is null for a single target. |
| `complete` | Sum of the two intervals, ending before cache disposal. |

The reported rates count target scores. They exclude free-running sampling,
tokenization, loading a model from disk and network transfer. An optional
`--reference` enables comparison of the two models' top-1 predictions
and their per-target negative log likelihoods.

## Reading measurements

`first_call_ns` records the first call in this run. Libraries or kernels
may already be warm in the process. Warmup rounds are excluded from
`samples_ns`. Projection rounds rotate the first operation. Paired model
rounds alternate the first model. Each median uses the arithmetic mean of
the middle two samples when the count is even. The reported p95 uses the
nearest-rank convention, so for fewer than 20 observations it is the maximum.

Keep the original JSON, input digests, model revision, software versions
and device configuration together. Compare representative batch sizes,
include a single-token case for decoding, and repeat runs on an idle device
before using timings as a release threshold.

[Project guide](../README.md)
