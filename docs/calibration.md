# Calibration and evaluation

[Project guide](../README.md) · [Local decoder workflow](stock-models.md) · [Held-out and shifted input experiment](cpu-calibration-experiment.md)

## Calibrate a model in one pass

`calibrate_model` observes the inputs to selected CPU linear layers as a model
runs representative batches. Specify one dotted path per shared layer. Calls
through its other paths also enter the same bounded sample. The result contains
packed projections ready to save or bind and a calibration report for each layer.

```python
import torch
from slatequant import LayerCalibrationOptions, calibrate_model, evaluate_calibrated_model, save_bundle

model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
rng = torch.Generator().manual_seed(17)
calibration = [torch.randn(32, 8, generator=rng)]
held_out = [torch.randn(16, 8, generator=rng)]
options = LayerCalibrationOptions(bits=4, group_size=8)
result = calibrate_model(model, {"0": options, "2": options}, calibration, max_rows=32)
save_bundle("model.sqpack", result.projections)
report = evaluate_calibrated_model(model, result.projections, held_out, workload="held-out")
print(report["error"]["mean_squared_error"])
```

The held-out check compares the dense model with a packed copy on independent
copies of the same batches. The helpers restore training flags when they finish.
For models with multiple inputs, pass `forward(model, batch)`. Use `output(result)`
to select the output tensor from a structured model response.

During fitting, each projection tries multiple clipping thresholds against
the same sampled rows. When the prepared activations and FP64 reference
outputs together fit in 8 MiB of tensor payload and at most 128 batches,
the scorer reuses them for that projection. Larger samples stream through
each trial with the same row order and reduction. The limit covers these
retained tensors only. Weight packing, solver state and temporary outputs
also need memory.

### Calibrate layers in forward order

```python
from slatequant import calibrate_model_progressively

result = calibrate_model_progressively(
    model, layer_options, [("attn.query", "attn.key"), ("output",)], calibration_batches
)
```

Declare groups in their actual forward order. Members of a group see the same
already-packed prefix, and the group is installed together. Each subsequent
group is calibrated on the activations produced by that packed prefix. The
report includes sampled activation drift against the dense model. Preserve an
independent held-out set to compare output quality. The calibration uses private
model copies and returns a calibrated model and its packed projections.

## Select mixed precision under a byte budget

Start with `estimate_precision_budget` on an evaluation-mode CPU model to see
whether a proposed budget is feasible before reading a batch. This example
uses a 32-to-64 encoder and a 64-to-16 head. Each layer has two packed
options. The encoder may also keep its original floating-point weights.

```python
from collections import OrderedDict

import torch
from slatequant import LayerCalibrationOptions, estimate_precision_budget, plan_precision_budget

torch.manual_seed(41)
model = torch.nn.Sequential(OrderedDict([
    ("encoder", torch.nn.Linear(32, 64)),
    ("gate", torch.nn.SiLU()),
    ("head", torch.nn.Linear(64, 16)),
])).eval()
packed = {
    "w4": LayerCalibrationOptions(bits=4, group_size=32),
    "w8": LayerCalibrationOptions(bits=8, group_size=32),
}
choices = {"encoder": {**packed, "dense": None}, "head": packed}
estimate = estimate_precision_budget(model, choices, max_rows=16)
assert estimate.minimum_model_bytes == 2_240
assert estimate.fit_round_bytes == (6_144, 6_144)

fit, rank, held_out = [torch.randn(16, 32) for _ in range(3)]
result = plan_precision_budget(
    model,
    choices,
    [fit],
    [rank],
    max_rows=16,
    max_model_bytes=3_200,
    workload="encoder-head",
    held_out_batches=[held_out],
)
assert result.status == "selected"
assert estimate.minimum_model_bytes <= result.measured_model_bytes <= 3_200
print(result.allocation, result.held_out_report["error"]["mean_squared_error"])
```

Each replay fits at most one packed option per layer in label order.
`estimate.fit_round_bytes` counts the FP32 activation rows and optional peak
profiles for each replay. Use `estimate.sample_capacity_bytes` for the largest
round. Allow extra space for model copies, candidate tensors, replay inputs,
solver workspace and temporary outputs. The model budget applies to the
final registered tensors alone.

Use separate fit, ranking and held-out batches. The planner measures isolated
option errors, constructs the bounded exact additive frontier, then ranks up
to `max_trials` complete models on ranking inputs.

`result.status` reports whether the byte budget and any specified
`max_held_out_mse` gate passed. The result includes isolated and model-level
errors, selected options, and the measured tensor payload. Successful plans
provide a separate CPU model and its packed projections. Shared module aliases
have one allocation. The budget counts registered tensor bytes across the
whole model, including layers outside the requested options.

### Rank complete assignments on causal logits

Set `search="joint"` to evaluate distinct allocations even when their tensor
sizes are the same. The search prioritizes the isolated loss estimates and
scores complete models. With `ranking_metric="logit_kl"`, it minimizes the
mean KL divergence from the dense model's predictive distributions over the
ranking rows. Pass an `output` adapter for models that return structured
responses.

```python
result = plan_precision_budget(
    model,
    layer_options,
    fit_token_batches,
    ranking_token_batches,
    max_model_bytes=64_000,
    max_checkpoint_bytes=72_000,
    search="checkpoint",
    ranking_metric="logit_kl",
    workload="causal-decode",
    output=lambda response: response.logits,
)
```

The checkpoint cap includes the manifest and checksum. For a successful
selection, `result.measured_checkpoint_bytes` is the size that
`save_model_checkpoint` writes. The example uses `search="checkpoint"`.
It preserves the order of joint search, requires at least one packed layer
and spends `max_trials` only on assignments that fit both caps. For ordinary
joint search a tensor-feasible allocation consumes one trial even if its
file is too large. `search_complete` indicates whether the search covered
the corresponding set of assignments. `frontier_limit` bounds pending
states. If a size bound rules out the whole search, fit and ranking
streams stay unread. The status `checkpoint_infeasible` rules out a
packed selection under the current limits. With `search_exhausted`
only the examined candidates are known to have failed.

See the [offline search](precision-search.md#run-a-complete-search) for
a complete run with measured byte counts and a held-out check.

The rank report includes output MSE, mean logit KL, and top-1 agreement for
logit ranking. Held-out inputs enter after selection and can assess the chosen
allocation without reranking candidates.

## Reuse activations across projections

Prepare the group codes and residual columns once when several compatible layers use the same input. Compatibility requires the same device, input width, group size, activation quantization and residual column indices. The projections may have different output widths and dense or 2:4 storage.

```python
prepared = query.prepare_activations(values)
query_output = query(prepared)
key_output = key(prepared)
value_output = value(prepared)
```

For several compatible CPU projections, `run_projections` also shares each
group's quantization or A4 decode before running the individual products.
It accepts either raw values or a prepared snapshot and returns outputs in
mapping order.

```python
from slatequant import run_projections

outputs = run_projections({"query": query, "key": key, "value": value}, values)
```

`slatequant run-many` uses the joint CPU path for bounded output sizes and streams
one projection at a time for larger outputs or CUDA. It writes the same named
NumPy entries in either path.

`prepared.code_bytes` counts quantized codes, and `prepared.payload_bytes`
also includes activation metadata and retained residual inputs.

```sh
slatequant run-many attention.sqpack activations.npy outputs.npz --name query --name key --name value
```

The NumPy archive contains the array `names` and one array per projection named `output_0`, `output_1`, and so on in the selected order. Omit `--name` to use the bundle's projection order. A mismatched layout leaves any prior output file intact.

## Calibrate with channel smoothing

Fit positive channel factors that reparameterize a projection as `W * scale`
and `input / scale`. `calibrate_smoothed_projection` tries candidate `alpha`
values and an identity candidate on the same selection inputs. Use distinct
fit, selection, and held-out batches so each measurement has a defined role.

```python
from slatequant import (
    LayerCalibrationOptions,
    calibrate_smoothed_projection,
    evaluate_smoothed_projection,
    save_smoothed_projection,
)

result = calibrate_smoothed_projection(
    weight, fit_inputs, selection_inputs,
    options=LayerCalibrationOptions(bits=4, activation_bits=8),
)
save_smoothed_projection("smoothed.sqpack", result.projection)
report = evaluate_smoothed_projection(
    result.projection, weight, held_out_inputs, workload="held-out"
)
```

`load_smoothed_projection` restores the validated factors and the embedded
packed projection. The resulting `nn.Module` scales its input before the
normal packed forward pass. Use the held-out report to check whether smoothing
helps the intended workload and how it behaves on shifted inputs.

## Evaluate on held-out inputs

Compare a saved projection with the original dense weights on a named input set.
Choose the tolerances for that workload. Use a separate input set for calibration.

```sh
slatequant evaluate layer.sqpack weights.npy heldout.npy --workload held-out \
  --atol 0.05 --rtol 0.02 --require-within-tolerance
```

The JSON report compares the packed outputs with a dense CPU float64 projection
of the same float32 inputs. Pass `--device cuda:0` to measure the CUDA path with
the same CPU reference. The report records the execution device and includes
mean and maximum absolute error, mean
squared error, relative L2 error, and counts by multiple of the element's
tolerance. An element passes when its absolute error is at most
`atol + rtol * abs(reference)`. Both tolerances default to zero. The reference
uses the bias in the bundle unless you supply `--bias`. Relative L2 error is
`null` when the reference norm is zero. Pass `--diagnostics` to add p50,
p90, p95 and p99 quantiles of each row's maximum absolute error and each
output's mean absolute error, plus the five worst rows and output columns.
The error measurements and payload counts do not change. Set
`diagnostics=True` in `evaluate_projection` for the same fields.

Payload bytes count packed codes, scales, sparse masks, residual indices
and weights, and bias. The dense comparison uses float32 weights and bias.
Archive headers,
timings, and device memory usage are outside these measurements.
`--require-within-tolerance` returns exit status 1 when any element exceeds
tolerance while still printing the report.

The Python API returns the same measurements via
`slatequant.evaluate_projection(projection, weight, inputs, workload="held-out", atol=0.05, rtol=0.02)`.

### Evaluate next-token predictions

`evaluate_calibrated_causal_lm` compares a dense CPU model and a set of packed
linear projections on one stream of token documents. `evaluate_causal_lm`
evaluates a single CPU model with the same scoring rules.

```python
from slatequant import CausalDocument, evaluate_calibrated_causal_lm

documents = [CausalDocument(tokens=[2, 5, 6, 3], score_mask=[False, False, True, True])]
report = evaluate_calibrated_causal_lm(
    model, projections, documents, workload="held-out", context_size=128, stride=64
)
```

Each document starts a fresh context. New tokens are scored from their
predecessors at most once across overlapping windows. The optional mask selects
the target tokens. NLL and perplexity use float64 scoring. The comparison also
reports top-1 accuracy, dense-to-packed prediction agreement, and tensor payload.
Use `forward(model, window)` or `output(result)` for models with custom inputs or
outputs, and `max_windows` to bound evaluation of a stream.
