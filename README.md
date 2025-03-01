# QUIK 2

QUIK 2 packs linear projection weights into INT4 or INT8 groups and runs
mixed-precision matrix multiplication on a CPU. It accepts PyTorch tensors
and provides a command-line interface for NumPy arrays.

## Install

```sh
python -m pip install .
```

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

Targets must be plain, unhooked FP32 `torch.nn.Linear` layers in a CPU
model. Packed shapes and bias presence must match. Applying the plan sets
the registered children in place, leaving untouched children as they are.
Use the model for inference after applying the plan.

A shared module takes one bundle entry and gets one replacement at all of
its registered paths. The binder rejects a layer whose `Parameter` object
is also registered by a distinct module.
The plan copies the packed tensors and checks that the targets and aliases
still match before replacing anything. Configure the model before starting
concurrent inference.

## Evaluate on held-out inputs

Compare a saved projection with the original dense weights on a named input set.
Choose the tolerances for that workload. Use a separate input set for calibration.

```sh
quik evaluate layer.quik weights.npy heldout.npy --workload held-out \
  --atol 0.05 --rtol 0.02 --require-within-tolerance
```

The JSON report compares the packed CPU outputs with a dense float64 projection
of the same float32 inputs. It includes mean and maximum absolute error, mean
squared error, relative L2 error, and counts by multiple of the element's
tolerance. An element passes when its absolute error is at most
`atol + rtol * abs(reference)`. Both tolerances default to zero. The reference
uses the bias in the bundle unless you supply `--bias`. Relative L2 error is
`null` when the reference norm is zero.

Payload bytes count packed codes, scales, residual indices and weights, and
bias. The dense comparison uses float32 weights and bias. Archive headers,
timings, and device memory usage are outside these measurements.
`--require-within-tolerance` returns exit status 1 when any element exceeds
tolerance while still printing the report.

The Python API returns the same measurements via
`quik.evaluate_projection(projection, weight, inputs, workload="held-out", atol=0.05, rtol=0.02)`.

## Packed runtime and bundle format

Every weight row has an independent scale for each input group. INT4 stores
two signed codes per byte, with the first code in the low nibble. INT8
stores one signed code per byte. Runtime activations use dynamic INT8
scales per input row and group. Group dot products use int32, and the CPU
reference rescales and accumulates them before returning float32 output.

A bundle is a ZIP file with a JSON manifest and little-endian numeric
payloads. The reader validates dimensions, lengths, scales, reserved
codes, and padding. It does not deserialize Python objects. Saving
replaces a bundle only after writing the complete new archive.

## Previous implementation

The pre-v2 Git archive preserves the CUDA kernels, Transformers scripts, and
Python entry points from the [original QUIK project](https://github.com/IST-DASLab/QUIK).
QUIK 2 uses a new API and bundle format for CPU inference. CUDA execution and
v1 checkpoints require the original implementation.

## Tests

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests
```
