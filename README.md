# QUIK 2

QUIK 2 packs linear projection weights into INT4 or INT8 groups and runs
mixed-precision matrix multiplication on a CPU or an NVIDIA CUDA device.
It accepts PyTorch tensors and provides a command-line interface for NumPy
arrays.

## Install

```sh
python -m pip install .
```

### CUDA inference

Use a CUDA-enabled PyTorch build and a GPU supported by that build with
compute capability 6.1 or newer. Install the extra matching your CUDA
Toolkit, including NVRTC, and use a compatible NVIDIA driver.

```sh
python -m pip install '.[cuda12]'  # For CUDA 12.x
quik run layer.quik activations.npy output.npy --device cuda:0
```

For CUDA 13.x, install `.[cuda13]` in its own environment. Use only one
CuPy CUDA distribution per environment.
[CuPy installation](https://docs.cupy.dev/en/stable/install.html)

In Python, load the usual bundle, move the projection to the selected device
with `.to("cuda:0")`, and pass activations on that device. The projection
retains its integer codes and float32 scale buffers after the device move.
Pack weights and save bundles on a CPU.

The CUDA kernel uses signed integer group products on packed weights and
launches on the active PyTorch stream. CuPy compiles the kernel with NVRTC
and caches the result. The CLI defaults to CPU and writes the same NumPy
output format on either device.
[CUDA integer intrinsics](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html)

### Quantize and pack activations on CUDA

```sh
quik run attention.quik activations.npy query.npy --name query --device cuda --cuda-quantize --cuda-mma
```

`--cuda-quantize` fuses reduction, quantization, and packing for symmetric and
affine A4/A8 activations. It writes packed codes and group metadata directly
on the active PyTorch CUDA stream. The following projection consumes those
buffers on the same stream, and `run-many` prepares them once for all selected
projections. Pass `cuda_quantize=True` to a projection, `prepare_activations`,
or `run_projections` in Python.

The option retains the prelaunch finite-input check and uses the established
PyTorch path for min-offset activations. The fused quantizer follows PyTorch
CUDA's scalar-division rounding, including when calculating the activation
scale. [PyTorch CUDA division implementation](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu)

### Tile CUDA batches

```sh
quik run attention.quik activations.npy query.npy --name query --device cuda --cuda-tiled
```

The opt-in tiled kernels share packed activation and weight decoding inside a
block of up to four input rows and 32 output channels. They support dense and
2:4 W4/W8 and A4/A8 projections with at least four rows, 32 outputs, and a
logical group width of at least 32. The 2:4 kernel uses the packed masks to
select four activation bytes for each integer dot across two sparse blocks.
Smaller shapes use the existing CUDA route. Use `cuda_tiled=True` when
calling a `PackedProjection` or `run_projections` from Python.

### Run packed projections with CUDA warp MMA

```sh
quik run attention.quik activations.npy query.npy --name query --device cuda --cuda-mma
```

Use `--cuda-mma` with `run` or `run-many`, or pass `cuda_mma=True` to a
`PackedProjection` or `run_projections`. The opt-in path selects CUDA devices
with compute capability 8.x and dense W4/A4 or W8/A8 projections with at least
16 input rows and eight outputs. The minimum logical group width is 64 for
W4/A4 and 32 for W8/A8. Each warp loads signed codes directly from the packed
buffers and accumulates a 16 by 8 output tile in INT32. Partial rows, columns,
and K slices are zero padded. Affine and min-offset activations apply a widened
integer zero-point correction, then use float64 for group scaling, real minimums,
residuals, and bias.
[NVIDIA INT4 MMA fragments](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16864)
[NVIDIA INT8 MMA fragments](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16832)

The same option supports 2:4 W4/W8 and A4/A8 with at least eight input rows,
16 outputs, and a logical group width of at least 64. It uses the packed masks
to build hardware selectors for each 64-code slice. W4/A4 slices whose weights
retain adjacent pairs use native sparse INT4. Other slices use native 2:4 INT8,
sign-extending any INT4 operands in registers. Both retain integer group sums
and the existing float64 correction.
[NVIDIA sparse MMA storage formats](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#sparse-matrix-storage)

For other devices, smaller shapes, and dense projections with different
activation and weight precisions, execution uses the regular CUDA kernel.
Add `--cuda-tiled` or `cuda_tiled=True` to allow the tiled fallback. The register
mapping and group output have been checked against a CPU oracle. CUDA tests
compare with the regular kernel on compute capability 8.x. Device throughput
remains unmeasured.

### Fused CUDA residual and bias

Pass `fuse_cuda_epilogue=True` to a CUDA projection or add
`--fuse-cuda-epilogue` to `quik run`.

```python
output = projection(activations, fuse_cuda_epilogue=True)
```

With up to 128 residual columns or a bias-only epilogue, the grouped
kernel reads residual features from the source rows, reduces their
products in float64, adds the bias, and writes the final float32 output.
It can be combined with `--cuda-tiled`. Each tile hands its integer result
to the same warp-level residual reduction before writing the output.
This removes the separate residual matrix multiplication and output
conversion. Dense and 2:4 layouts work with all three activation modes.
The CPU, wider residual sets, and layers with neither residuals nor bias
use the regular projection path.

Eligible dense and 2:4 projections can combine `--cuda-mma` with
`--fuse-cuda-epilogue`. Bias-only tiles store directly from the MMA lanes.
For residuals, each warp stages its FP64 tile in output order in shared
memory, then applies the same lane order and reduction as the regular fused
kernel. This also handles the transposed accumulator layout used by sparse MMA.

Float16 and bfloat16 inputs follow the existing input conversion and
activation mode. The fused warp reduction can round its float64 residual
sum differently from the separate matrix multiplication when terms
nearly cancel. The original standalone dequantizer consumes an already
rounded FP16 or BF16 residual projection and returns that dtype. QUIK
keeps the residual and bias additions in float64 until the float32 store.
[Original residual projection and dequantization](https://github.com/IST-DASLab/QUIK/blob/9558d7121c698174fc93940e0b52c38c746c97ea/experiments/qlinear.py#L122-L145)
[Original CUDA arithmetic](https://github.com/IST-DASLab/QUIK/blob/9558d7121c698174fc93940e0b52c38c746c97ea/src/asymmetric/asymmetric.cu#L119-L162)

## Pack and run a projection

Save a floating-point NumPy weight matrix in `[outputs, inputs]` order. Input
arrays can have any number of leading dimensions, with the feature dimension
last.

```sh
quik pack weights.npy layer.quik --bits 4 --group-size 128
quik inspect layer.quik
quik run layer.quik activations.npy output.npy
```

Add `--bias bias.npy` when the projection has a bias. To keep selected
features in full precision, pass `--calibration calibration.npy --keep 8`.
QUIK ranks feature columns by the product of their largest observed
activation and largest weight magnitude. The kept columns bypass both
integer quantizers and contribute through a separate floating-point
projection.

## Affine activations

Pack a projection with `--activation-mode affine` to use a dynamic
integer zero point. The mode is stored in the bundle for later inference
and evaluation. Weight packing and the optional 2:4 layout are unchanged.

```sh
quik pack weights.npy affine.quik --bits 8 --activation-mode affine
quik run affine.quik activations.npy affine-output.npy
quik evaluate affine.quik weights.npy heldout.npy --workload affine-held-out
```

`PackedProjection.from_weight`, `PackedProjection.from_linear`, and
`calibrate_projection` all accept `activation_mode="affine"`. Symmetric
activations remain the default. Affine activations default to signed INT8
codes with either weight bit width. Each row and group gets a float32 scale from
its range including zero and a signed integer zero point. Inference
subtracts the zero point times the signed weight-code sum from the raw dot
in int64. The corrected product is then rescaled in float64. Padding and
residual columns contribute zero to the integer result.

For the shifted rows in `tests/test_affine.py`, affine activation MSE
against the original W8 projection fell from 16.005 to 4.807 at a shift of
+10 and from 20.254 to 4.791 at a shift of −10 on 256 separately seeded
rows. Error changes depend on the input distribution and the stored
weights.

The pinned upstream fake quantizer also includes real zero in its
interval. Its float32 divisions can select a different zero point at
rounding boundaries from QUIK 2's float64 divisions against the stored
scale. The original CUDA quantizer uses a floating minimum offset and
FP16 or BF16 arithmetic. These policies can produce different codes
and outputs on the same inputs.
[Upstream fake quantization](https://github.com/IST-DASLab/QUIK/blob/9558d7121c698174fc93940e0b52c38c746c97ea/experiments/fake_quant/quant.py#L151-L193)
[Original CUDA quantization](https://github.com/IST-DASLab/QUIK/blob/9558d7121c698174fc93940e0b52c38c746c97ea/src/asymmetric/asymmetric.cu#L340-L488)

### Choose the activation width

Symmetric and affine projections default to 8-bit activation codes with either
weight width. Set `--activation-bits 4` to evaluate an independent 4-bit
activation path on the same packed weights. Dense and 2:4 weights support both
widths. Use `activation_bits=4` with `PackedProjection.from_weight`,
`calibrate_projection`, or `LayerCalibrationOptions` in Python.

```sh
quik pack weights.npy w8a4.quik --bits 8 --activation-mode affine --activation-bits 4
quik inspect w8a4.quik
quik evaluate w8a4.quik weights.npy heldout.npy --workload affine-w8a4-held-out
```

This setting changes the quantizer's code range. Prepared A4 activations and
CUDA inputs store two signed codes per byte, with the first code in the low
nibble. A group with an odd input width has a zero high nibble in its last byte.
Compatible projections share the same activation width. Benchmark held-out
accuracy before choosing a width.

## Minimum-offset activations

Set `--activation-mode min-offset` to quantize only the integer lanes of
each row and group with a real minimum offset. The activation code width
follows `--bits`, so INT4 weights use four-bit activation codes and INT8
weights use eight-bit activation codes. The default arithmetic for this
mode is `float16`. Choose `--activation-dtype bfloat16` for BF16.

```sh
quik pack weights.npy offset.quik --bits 8 --group-size 128 \
  --activation-mode min-offset --activation-dtype bfloat16
quik run offset.quik activations.npy output.npy
```

The three Python packing entry points accept `activation_mode="min-offset"`
and `activation_dtype="bfloat16"`. The same settings apply when fitting
scales with `--calibration ... --fit-scales`. Dense and 2:4 weights are
supported.

The step is `(maximum - minimum) / (2^bits - 1)` in float32, floored at
`1e-6` and rounded to the chosen dtype. Subtraction and division round in
that dtype before integer ties-to-even rounding and clipping. The integer
dot removes the signed storage shift in int64. The floating correction
multiplies the real minimum by the packed weight-code sum and the weight
scale. Padding and residual lanes stay out of the minima and maxima.
Nonfinite intermediate values in the integer branch raise an error.

Use one group covering the input width to apply the original rowwise
indexing rule across the entire projection. The CPU tests compare codes,
metadata, and projection outputs against a separate emulator of the
pinned quantizer on the same packed weights. QUIK 2 uses float64 products,
correction, and accumulation with one float32 output conversion, including
the separate residual and bias contributions.
[Original indexed quantizer](https://github.com/IST-DASLab/QUIK/blob/9558d7121c698174fc93940e0b52c38c746c97ea/src/asymmetric/asymmetric.cu#L340-L488)

## Structured 2:4 projections

Set `--sparsity 2:4` to retain the two largest-magnitude weights in each
four-column block of the packed branch. Ties favor earlier input columns.
Residual columns still use their separate float32 projection. Choose a
group size that is a multiple of four so weight scales align with block
boundaries.

```sh
quik pack weights.npy sparse.quik --bits 4 --group-size 128 --sparsity 2:4
quik inspect sparse.quik
quik run sparse.quik activations.npy sparse-output.npy
quik evaluate sparse.quik weights.npy heldout.npy --workload sparse-held-out
```

In Python, set `sparsity="2:4"` when calling `PackedProjection.from_weight`,
`PackedProjection.from_linear`, or `calibrate_projection`. The CPU path
gathers only the selected activation lanes in bounded tiles. The CUDA
path gathers the same lanes in registers before the signed DP4A dot products.
The measured output error against the original weight includes pruning and
quantization. Evaluate this error on representative held-out inputs.

### Activation-aware 2:4 selection

Pass representative activation rows with `--calibration` and opt into
`--sparsity-selection activation` when ordinary magnitude pruning removes
important input features.

```sh
quik pack weights.npy sparse.quik --sparsity 2:4 \
  --calibration calibration.npy --sparsity-selection activation
quik evaluate sparse.quik weights.npy heldout.npy --workload held-out
```

Each four-column block considers all six retained pairs. It measures the
mean square of the omitted contribution using the uncentered second
moments of the calibration activations, including their correlations.
The weight values at selected positions are then quantized as usual. A
tie prefers the magnitude-selected pair, then the first pair in increasing
input order. Use `--fit-scales` when you also want to fit clipping on the
calibration outputs.

In Python, pass `sparsity="2:4"`, `sparsity_selection="activation"`, and
`calibration=rows` to `PackedProjection.from_weight` or
`PackedProjection.from_linear`. `calibrate_projection` takes the same
selection option with its calibration argument. Both selection methods
store the same codes, mask, and scale layout.

On held-out CPU fixtures the activation method improved correlated and
unequal-scale inputs, and increased the error on a separate independent
Gaussian fixture. The measurements compare with the unpruned float64
projection.

| Fixture | INT4 magnitude → activation MSE | INT8 magnitude → activation MSE |
| --- | ---: | ---: |
| Correlated input pair | 26.234 → 0.027 | 26.234 → 0.00028 |
| Unequal input scales | 115.962 → 0.567 | 115.963 → 0.150 |
| Independent inputs | 17.945 → 20.441 | 17.010 → 19.554 |

The first two fixtures use seeds 9021 and 9022 for 128 calibration and 192
held-out rows. The independent fixture uses 64 × 128 weights from seed
68141, 16 calibration rows from seed 3319 and 128 held-out rows from seed
3320. Use a separate input set to choose a pruning method for your model.

## Fit weight scales on representative activations

Pass `--fit-scales` when calibration rows represent the inputs the layer will
see during inference.

```sh
quik pack weights.npy layer.quik --bits 4 --group-size 128 \
  --calibration calibration.npy --keep 8 --fit-scales
```

The fitter compares the packed CPU output against the dense projection,
including any bias and full-precision columns. It evaluates several weight
clipping fractions, including the default max-absolute scale, and selects the
one with the lowest mean squared error on the supplied rows. Ties favor less
clipping. Fit on representative samples and measure error on held-out rows
before deployment.

### Retain floating-point input features

`--keep` sets a minimum count of retained columns. `--keep-fraction`
sets a second minimum based on the input width, rounded down. The larger
count applies. Use `--residual-selection activation-peak` to choose the
columns with the highest absolute calibration activations. The default
`weighted-peak` multiplies that peak by the column's largest absolute weight.

```bash
python -m quik pack weight.npy mixed.quik --bits 4 --activation-bits 4 \
  --activation-mode affine --calibration fit.npy --fit-scales \
  --keep-fraction 0.125 --residual-selection activation-peak
```

The same options are available as `keep`, `keep_fraction` and
`residual_selection` in `calibrate_projection` and
`LayerCalibrationOptions`. With `activation-peak`, model calibration
profiles every observed fit row in bounded chunks, including rows outside
the reservoir used to fit weight scales. Only the resulting columns are
persisted. The archive stores FP32 residual weights and sorted indices.
Retained lanes carry zero weight codes in the integer layout. Mixed
precision budgeting counts both payloads. Use independent held-out inputs
to assess quality at a given byte budget.

### Fit dense weights with GPTQ error feedback

```sh
quik pack weights.npy layer.quik --bits 4 --group-size 128 \
  --calibration calibration.npy --keep 8 --weight-method gptq \
  --gptq-block-size 128 --gptq-damping 0.01
```

GPTQ fits the weight codes on the selected clipping scales using blockwise,
damped Hessians from representative activations. It fits dense INT4 and INT8
weights and can retain full-precision residual columns. The block width
defaults to 128 and can be set between 1 and 512. Damping defaults to 0.01
and must be greater than zero and at most one.

The fitter compares clip and GPTQ candidates with the same packed forward
pass and keeps GPTQ when it reduces calibration error. Keep separate
evaluation inputs because a change in activation correlations can increase
error after fitting. Use `weight_method="gptq"` with `calibrate_projection`
or `LayerCalibrationOptions` for the Python API. Calibration results show
the selected method and both candidate errors.

### Fit structured 2:4 weights with SparseGPT

```sh
quik pack weights.npy layer.quik --bits 4 --group-size 128 --sparsity 2:4 \
  --calibration calibration.npy --weight-method sparsegpt
```

SparseGPT selects two positions per quartet using activation Hessian sensitivity. It compensates later weights for both pruning and rounding within each block. The fitter preserves residual columns and the packed 2:4 layout. It tries SparseGPT after the clipping fit and uses the candidate only if measured calibration error improves. The Python APIs accept `weight_method="sparsegpt"` on a single layer or in `LayerCalibrationOptions`. Keep a separate evaluation set to measure changes in activation distribution.

## Use from Python

```python
import torch
from quik import PackedProjection, load_bundle, save_bundle

linear = torch.nn.Linear(16, 8, device="cpu")
projection = PackedProjection.from_linear(linear, bits=4, group_size=8)
save_bundle("layer.quik", {"encoder": projection})
encoder = load_bundle("layer.quik")["encoder"]
output = encoder(torch.rand(4, 16))
assert output.shape == (4, 8)
```

Use `quik.calibrate_projection(weight, samples, bits=4, group_size=8)` to
access the fitted `projection`, its selected `weight_clip`, and the mean
squared errors with and without clipping. The fitted projection uses the
same bundle format and inference API.

## Bind a bundle to a model

Use dotted PyTorch child paths as the bundle keys. After loading the bundle,
validate its targets before changing the model.

```python
from quik import load_bundle, plan_projection_bindings

model.eval()
plan = plan_projection_bindings(model, load_bundle("model.quik"))
for binding in plan.bindings:
    print(binding.name, binding.paths)
plan.apply()
```

Targets must be plain, unhooked FP32 `torch.nn.Linear` or stock Transformers
`Conv1D` and `FalconLinear` projections in a CPU model. Packed shapes and
bias presence must match. Applying the plan sets the registered
children in place, leaving untouched children as they are.
Use the model on the CPU or move the entire bound model and inputs to the
same CUDA device for inference.

A shared module takes one bundle entry and gets one replacement at all of
its registered paths. The binder rejects a layer whose `Parameter` object
is also registered by a distinct module.
The plan copies the packed tensors and checks that the targets and aliases
still match before replacing anything. Configure the model before starting
concurrent inference.

### Pack stock GPT-2 projections

Stock GPT-2 stores Conv1D weights in input-by-output order. The binding
and calibration APIs handle that orientation using the original model
paths. Install Transformers separately to work with GPT-2.

```python
from quik import LayerCalibrationOptions, calibrate_model, plan_projection_bindings

path = "transformer.h.0.attn.c_attn"
result = calibrate_model(
    gpt2,
    {path: LayerCalibrationOptions(bits=4, activation_bits=8, group_size=64)},
    fit_token_batches,
)
plan_projection_bindings(gpt2.eval(), result.projections).apply()
```

This also works with progressive calibration, causal evaluation and
mixed-precision budget selection. To pack a projection without a fit
stream, pass the stock layer to `PackedProjection.from_linear`.

### Pack stock OPT and Falcon projections

Use the original projection paths with the same calibration API. For OPT,
`model.decoder.layers.0.self_attn.q_proj` selects a standard Linear query
projection. A configured `model.decoder.project_in` can bridge a narrower
token embedding to the decoder width. For Falcon,
`transformer.h.0.self_attention.query_key_value` selects the fused QKV
projection. FalconLinear uses output-by-input weights and preserves the
original fused output width. The checkpoint records the stock source
type, including the distinction between FalconLinear and Linear.

### Save and restore a packed model

Use a model checkpoint to save the bound projections together with the
remaining registered parameters and buffers. Construct the same dense
architecture, including its configuration and weight ties, before loading.

```python
from quik.checkpoint import load_model_checkpoint, save_model_checkpoint

save_model_checkpoint("model.qmc", model)
restored = load_model_checkpoint("model.qmc", build_same_dense_model())
```

Loading returns an isolated CPU model in evaluation mode. It verifies the
registered module hierarchy, alias groups, tensor dtypes and shapes, packed
projection invariants, exact byte count, and payload checksum. Tied tensor
objects and shared projection paths keep their identities within the restored
model. Checkpoints made from stock Conv1D or FalconLinear targets load
against the corresponding architecture. A new stock Mistral checkpoint
also records the attention window, context, rotary settings and KV
geometry so loading can verify the supplied configuration. The caller's
template is untouched on success and failure.

The checkpoint stores a bounded JSON manifest, little-endian tensor bytes,
and a SHA-256 checksum. Payloads stream in 1 MiB chunks with a configurable
`max_tensor_bytes` limit. The template supplies architecture code, configuration,
and any unregistered state. Registered tensors must be contiguous CPU tensors
with a supported Boolean, integer, or floating-point dtype. Distinct views
sharing storage require separate tensors before export. Use `save_bundle`
and `load_bundle` for projection-only files.

### Store checkpoints in shards

Save directly to a new shard directory or split an existing portable
checkpoint. The shards contain the original checkpoint byte stream.
The directory manifest records their order, sizes and SHA-256 hashes.
QUIK publishes the complete directory with an atomic exclusive rename
after all shards have been written. The destination filesystem must
support that operation.

```python
from quik import load_model_checkpoint, save_sharded_model_checkpoint

save_sharded_model_checkpoint("model-shards", model, max_shard_bytes=64 * 1024**2)
restored = load_model_checkpoint("model-shards", dense_template)
```

```sh
python -m quik shard-checkpoint model.qmc model-shards --max-shard-bytes 67108864
python -m quik inspect model-shards
```

The loader validates inventory, individual shard hashes, the complete
stream hash and the original checkpoint checksum. Reads and writes
cross shard boundaries without assembling a single file in memory or on
disk. The caller's template remains untouched. The restored model and
its tensors still need to fit in CPU memory.

### Stream cached greedy decoding

Use a local GPT-2, Llama, OPT, Falcon, or Mistral `config.json` and a JSON
array of token IDs.
The command loads the portable checkpoint into the stock architecture
and writes one JSON line per generated token.

```sh
python -m quik decode model.qmc config.json prompt.json \
  --max-new-tokens 16 --prefill-chunk-size 32
```

The command uses the built-in model classes, local configuration, and
eager or SDPA attention. Install Transformers separately. The Python
path accepts an independently
constructed or restored FP32 CPU model in evaluation mode.
Pass `model-shards` in place of `model.qmc` to read a shard directory.

```python
from quik import iter_cached_greedy, load_model_checkpoint

model = load_model_checkpoint("model.qmc", dense_template)
for step in iter_cached_greedy(
    model, token_ids, max_new_tokens=16, prefill_chunk_size=32
):
    print(step.token_id, step.cache_bytes)
```

Prefill processes one prompt chunk at a time. Each continuation step
reuses the model's KV cache and forwards one token. The prompt and requested
continuation must fit the configured context. `max_cache_bytes` limits
the logical key/value tensor payload. In the verified Transformers
4.57.6 runtime, legacy Falcon MQA stores one key/value head. Falcon's
new decoder stores the expanded attention-head count even when its fused
projection has fewer key/value groups. The CLI also accepts separate
`--max-template-bytes` and `--max-tensor-bytes` limits for the template
and checkpoint payload. Set `--max-shard-bytes` to cap each input shard.
The API supports optional EOS token IDs and
per-step logits. It expects a single unpadded prompt.

Stock Mistral uses its native sliding cache when `sliding_window` is set
to at least two. In Transformers 4.57.6 a window of size `W` keeps up to
`W - 1` prior token entries between calls. QUIK tracks the absolute
position across eviction and compacts the retained cache backing
tensors. `cached_tokens` reports the retained KV length, and `position`
reports the absolute output position. The cache limit covers the
retained tensors. Temporary prefill allocations still depend on the
prefill chunk size. Setting `sliding_window` to null uses the full
context cache.

## Calibrate a model in one pass

`calibrate_model` observes the inputs to selected CPU linear layers as a model
runs representative batches. Specify one dotted path per shared layer. Calls
through its other paths also enter the same bounded sample. The result contains
packed projections ready to save or bind and a calibration report for each layer.

```python
import torch
from quik import LayerCalibrationOptions, calibrate_model, evaluate_calibrated_model, save_bundle

model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
rng = torch.Generator().manual_seed(17)
calibration = [torch.randn(32, 8, generator=rng)]
held_out = [torch.randn(16, 8, generator=rng)]
options = LayerCalibrationOptions(bits=4, group_size=8)
result = calibrate_model(model, {"0": options, "2": options}, calibration, max_rows=32)
save_bundle("model.quik", result.projections)
report = evaluate_calibrated_model(model, result.projections, held_out, workload="held-out")
print(report["error"]["mean_squared_error"])
```

The held-out check compares the dense model with a packed copy on independent
copies of the same batches. The helpers restore training flags when they finish.
For models with multiple inputs, pass `forward(model, batch)`. Use `output(result)`
to select the output tensor from a structured model response.

### Calibrate layers in forward order

```python
from quik import calibrate_model_progressively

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

Provide named calibration options for each eligible `nn.Linear` layer. Use
separate fit, ranking, and held-out batches. The planner measures isolated
option errors, constructs the bounded exact additive frontier, then ranks up
to `max_trials` complete models on ranking inputs.

```python
from quik import LayerCalibrationOptions, plan_precision_budget

result = plan_precision_budget(
    model,
    {
        "encoder": {
            "w4": LayerCalibrationOptions(bits=4, group_size=32),
            "w8": LayerCalibrationOptions(bits=8, group_size=32),
            "dense": None,
        },
        "head": {
            "w4": LayerCalibrationOptions(bits=4, group_size=32),
            "w8": LayerCalibrationOptions(bits=8, group_size=32),
        },
    },
    fit_batches,
    ranking_batches,
    max_model_bytes=64000,
    workload="representative-segments",
    held_out_batches=held_out_batches,
)
```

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
    search="joint",
    ranking_metric="logit_kl",
    workload="causal-decode",
    output=lambda response: response.logits,
)
```

The checkpoint cap includes the manifest and checksum. For a successful
selection, `result.measured_checkpoint_bytes` is the size that
`save_model_checkpoint` writes. Each joint search considers up to
`max_trials` assignments, and `search_complete` reports whether it covered
every tensor-feasible allocation. `frontier_limit` bounds pending states.
If the cap prevents selection, `checkpoint_infeasible` means the complete
joint search found no packed checkpoint that fit. `search_exhausted` means
the examined candidates did not fit.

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
from quik import run_projections

outputs = run_projections({"query": query, "key": key, "value": value}, values)
```

`quik run-many` uses the joint CPU path for bounded output sizes and streams
one projection at a time for larger outputs or CUDA. It writes the same named
NumPy entries in either path.

`prepared.code_bytes` counts quantized codes, and `prepared.payload_bytes`
also includes activation metadata and retained residual inputs.

```sh
quik run-many attention.quik activations.npy outputs.npz --name query --name key --name value
```

The NumPy archive contains the array `names` and one array per projection named `output_0`, `output_1`, and so on in the selected order. Omit `--name` to use the bundle's projection order. A mismatched layout leaves any prior output file intact.

## Calibrate with channel smoothing

Fit positive channel factors that reparameterize a projection as `W * scale`
and `input / scale`. `calibrate_smoothed_projection` tries candidate `alpha`
values and an identity candidate on the same selection inputs. Use distinct
fit, selection, and held-out batches so each measurement has a defined role.

```python
from quik import (
    LayerCalibrationOptions,
    calibrate_smoothed_projection,
    evaluate_smoothed_projection,
    save_smoothed_projection,
)

result = calibrate_smoothed_projection(
    weight, fit_inputs, selection_inputs,
    options=LayerCalibrationOptions(bits=4, activation_bits=8),
)
save_smoothed_projection("smoothed.quik", result.projection)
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
quik evaluate layer.quik weights.npy heldout.npy --workload held-out \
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
`null` when the reference norm is zero.

Payload bytes count packed codes, scales, sparse masks, residual indices
and weights, and bias. The dense comparison uses float32 weights and bias.
Archive headers,
timings, and device memory usage are outside these measurements.
`--require-within-tolerance` returns exit status 1 when any element exceeds
tolerance while still printing the report.

The Python API returns the same measurements via
`quik.evaluate_projection(projection, weight, inputs, workload="held-out", atol=0.05, rtol=0.02)`.

### Evaluate next-token predictions

`evaluate_calibrated_causal_lm` compares a dense CPU model and a set of packed
linear projections on one stream of token documents. `evaluate_causal_lm`
evaluates a single CPU model with the same scoring rules.

```python
from quik import CausalDocument, evaluate_calibrated_causal_lm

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

## Packed runtime and bundle format

Every weight row has an independent scale for each input group. INT4 stores
two signed codes per byte, with the first code in the low nibble. INT8
stores one signed code per byte. Runtime activations are quantized
dynamically per input row and group. Symmetric and affine modes use INT4 or INT8
activation codes. Minimum-offset codes follow the weight width. Group dot
products use int32. The CPU and CUDA paths rescale and accumulate in
float64 before returning float32 output. Residual features and bias are
added in float64 after the integer groups are rescaled.

A bundle is a ZIP file with a JSON manifest and little-endian numeric
payloads. The reader validates dimensions, lengths, scales, reserved
codes, sparse masks, and padding. Saving replaces a bundle only after
writing the complete new archive.

Symmetric dense-only bundles are written as `quik-packed/2`. A symmetric
bundle with sparse layers uses `quik-packed/3`, with each projection
declaring either `"dense"` or `"2:4"` in its shape. Bundles containing any
affine layer use `quik-packed/4`, where each shape records an activation
mode. Bundles containing a minimum-offset layer use `quik-packed/5`, which
adds the explicit activation arithmetic dtype. Versions 2 and 3 load with
symmetric activations. Bundles containing a symmetric or affine A4 projection
use `quik-packed/6`, which records the activation width in every layer's shape.

A sparse projection has a
`projections/<index>/masks.bin` entry. Its four-bit masks contain two set
bits naming retained lanes in each block. The earlier block goes in the
low nibble. The codes entry holds two signed values per block in ascending
lane order. Unused mask nibbles and retained codes in padded input lanes
are zero.

Over complete groups that have an even number of blocks, codes and masks
use 3 bytes per 8 inputs for INT4 and 5 bytes per 8 inputs for INT8. Dense
codes use 4 and 8 bytes respectively. For a 64 × 128 layer using group size
128 and no bias or residuals, the measured tensor payload, including
scales, is 3,328 bytes for sparse INT4 or 5,376 bytes for sparse INT8. The
corresponding dense packed payloads are 4,352 and 8,448 bytes.

On a one-thread CPU fixture with 64 × 128 random weights and 32 activation
rows from PyTorch seed 68141, every sparse output matched an independently
pruned dense packed reference at the same bit width. Against the original
unpruned float64 reference on that fixture, MSE was 1.643 for dense INT4
and 17.297 for sparse INT4. For INT8 it was 0.011 and 16.603, respectively.
The amount of pruning error depends on the layer and inputs.

## Previous implementation

The pre-v2 Git archive preserves the CUDA kernels, Transformers scripts, and
Python entry points from the [original QUIK project](https://github.com/IST-DASLab/QUIK).
QUIK 2 uses a new API and bundle format. Use the original implementation to
load v1 checkpoints or reproduce results from the original CUDA kernels.

## Tests

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests
```

Run the CUDA tests on a configured NVIDIA machine with the matching extra
installed. This command treats an unavailable CUDA runtime as a test failure.

```sh
QUIK_REQUIRE_CUDA=1 python -m pytest -q -m cuda
```
