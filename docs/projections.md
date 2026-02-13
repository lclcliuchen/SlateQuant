# Pack a projection

[Project guide](../README.md) · [Local decoder workflow](stock-models.md) · [Shared QKV activations](cpu-qkv-experiment.md)

## Pack and run a projection

Save a floating-point NumPy weight matrix in `[outputs, inputs]` order. Input
arrays can have any number of leading dimensions, with the feature dimension
last.

```sh
slatequant pack weights.npy layer.sqpack --bits 4 --group-size 128
slatequant inspect layer.sqpack
slatequant run layer.sqpack activations.npy output.npy
```

Add `--bias bias.npy` when the projection has a bias. To keep selected
features in full precision, pass `--calibration calibration.npy --keep 8`.
SlateQuant ranks feature columns by the product of their largest observed
activation and largest weight magnitude. The kept columns bypass both
integer quantizers and contribute through a separate floating-point
projection.

## Affine activations

Pack a projection with `--activation-mode affine` to use a dynamic
integer zero point. The mode is stored in the bundle for later inference
and evaluation. Weight packing and the optional 2:4 layout are unchanged.

```sh
slatequant pack weights.npy affine.sqpack --bits 8 --activation-mode affine
slatequant run affine.sqpack activations.npy affine-output.npy
slatequant evaluate affine.sqpack weights.npy heldout.npy --workload affine-held-out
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

SlateQuant computes the zero point in float64 against the stored scale.
When testing values near a rounding boundary, use that same scale for
the reference calculation. Rounding the quotient to float32 before
choosing the zero point can shift the activation code by one.

### Choose the activation width

Symmetric and affine projections default to 8-bit activation codes with either
weight width. Set `--activation-bits 4` to evaluate an independent 4-bit
activation path on the same packed weights. Dense and 2:4 weights support both
widths. Use `activation_bits=4` with `PackedProjection.from_weight`,
`calibrate_projection`, or `LayerCalibrationOptions` in Python.

```sh
slatequant pack weights.npy w8a4.sqpack --bits 8 --activation-mode affine --activation-bits 4
slatequant inspect w8a4.sqpack
slatequant evaluate w8a4.sqpack weights.npy heldout.npy --workload affine-w8a4-held-out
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
slatequant pack weights.npy offset.sqpack --bits 8 --group-size 128 \
  --activation-mode min-offset --activation-dtype bfloat16
slatequant run offset.sqpack activations.npy output.npy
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

Use a single group spanning all input columns to share one minimum and
scale per row. The tests check integer codes, group metadata and final
values separately. SlateQuant accumulates products, offset corrections,
residual contributions and the bias in float64, then converts the result
to float32 once.

## Structured 2:4 projections

Set `--sparsity 2:4` to retain the two largest-magnitude weights in each
four-column block of the packed branch. Ties favor earlier input columns.
Residual columns still use their separate float32 projection. Choose a
group size that is a multiple of four so weight scales align with block
boundaries.

```sh
slatequant pack weights.npy sparse.sqpack --bits 4 --group-size 128 --sparsity 2:4
slatequant inspect sparse.sqpack
slatequant run sparse.sqpack activations.npy sparse-output.npy
slatequant evaluate sparse.sqpack weights.npy heldout.npy --workload sparse-held-out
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
slatequant pack weights.npy sparse.sqpack --sparsity 2:4 \
  --calibration calibration.npy --sparsity-selection activation
slatequant evaluate sparse.sqpack weights.npy heldout.npy --workload held-out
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
slatequant pack weights.npy layer.sqpack --bits 4 --group-size 128 \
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
python -m slatequant pack weight.npy mixed.sqpack --bits 4 --activation-bits 4 \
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
slatequant pack weights.npy layer.sqpack --bits 4 --group-size 128 \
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
slatequant pack weights.npy layer.sqpack --bits 4 --group-size 128 --sparsity 2:4 \
  --calibration calibration.npy --weight-method sparsegpt
```

SparseGPT selects two positions per quartet using activation Hessian sensitivity. It compensates later weights for both pruning and rounding within each block. The fitter preserves residual columns and the packed 2:4 layout. It tries SparseGPT after the clipping fit and uses the candidate only if measured calibration error improves. The Python APIs accept `weight_method="sparsegpt"` on a single layer or in `LayerCalibrationOptions`. Keep a separate evaluation set to measure changes in activation distribution.

## Compare two bundles

`compare-bundles` loads and validates both bundles without dense reference
weights. It compares projection names and order, shape settings, residual
columns, and stored tensors bitwise. The report lists added, removed and
changed projections with the changed field names and payload summaries, plus
the unchanged count and each bundle's packed payload total. Pass
`--require-identical` to exit with status 1 unless the bundles match.

```sh
slatequant compare-bundles reference.sqpack candidate.sqpack
```

The Python API is `slatequant.compare_bundles(reference, candidate)`. Its
`same_bundle` flag also requires the same projection order.

## Use from Python

```python
import torch
from slatequant import PackedProjection, load_bundle, save_bundle

linear = torch.nn.Linear(16, 8, device="cpu")
projection = PackedProjection.from_linear(linear, bits=4, group_size=8)
save_bundle("layer.sqpack", {"encoder": projection})
encoder = load_bundle("layer.sqpack")["encoder"]
output = encoder(torch.rand(4, 16))
assert output.shape == (4, 8)
```

Use `slatequant.calibrate_projection(weight, samples, bits=4, group_size=8)` to
access the fitted `projection`, its selected `weight_clip`, and the mean
squared errors with and without clipping. The fitted projection uses the
same bundle format and inference API.
