# CPU inference

[Project guide](../README.md) · [Packed projections](projections.md) · [Benchmarks](benchmarks.md)

[Compare projection performance](cpu-projection-experiment.md) · [Inspect dispatch boundaries](cpu-dispatch-experiment.md) · [Benchmark a full decoder](cpu-decoder-experiment.md)

Install from the repository root. Setuptools builds the optional native row
kernel when a compatible C++ compiler is available. The native wheel loads
its compiled extension during import. Its ARM dot-product instructions are
selected at compile time when the compiler target supports them. Other
targets use the scalar implementation. Inference needs no compiler.

```sh
python -m pip install .
```

To build a pure Python wheel from the same sources, set
`SLATEQUANT_PURE_PYTHON=1`. SlateQuant also uses its Torch implementation when the
extension or PyTorch's NumPy buffer adapter is unavailable.

```sh
SLATEQUANT_PURE_PYTHON=1 python -m pip wheel --no-deps --no-cache-dir --wheel-dir dist .
```

To build a macOS universal2 wheel, use the Xcode command-line tools and an
environment with the project's build requirements installed. `ARCHFLAGS`
selects the two compiled slices, and the setuptools platform option sets the
wheel tag. The wheel targets the Python ABI used to build it.

```sh
ARCHFLAGS="-arch x86_64 -arch arm64" MACOSX_DEPLOYMENT_TARGET=11.0 \
  uv build --wheel --no-build-isolation \
  --config-setting=--build-option=--plat-name=macosx_11_0_universal2
```

## Execute a packed projection

```python
import torch

from slatequant import PackedProjection

generator = torch.Generator().manual_seed(171)
weights = torch.randn(128, 512, generator=generator)
activations = torch.randn(1, 512, generator=generator)
layer = PackedProjection.from_weight(
    weights,
    bits=4,
    activation_bits=8,
    activation_mode="affine",
    group_size=128,
    residual_columns=(2, 17),
)
output = layer(activations)
snapshot = layer.prepare_activations(activations)
assert torch.equal(output, layer(snapshot))
```

The native CPU path accepts dense and 2:4 W4/W8 weights. After flattening
the leading input dimensions, builds with ARM dot-product support use
the kernel in row tiles of up to 128 rows; larger batches and raw batches
that exceed the activation work buffer take consecutive tiles. Scalar
builds use it for one row. Torch handles a raw batch whose single row does
not fit the activation work buffer and batches above 16 rows for an
all-dense bank with a single group shorter than 16 input features and more
than 32 output columns in total. The native kernel accepts A4 and A8
activations in symmetric and affine modes. Minimum-offset mode uses
matching activation and weight precisions. Residual features and bias use
the regular float64 epilogue and return float32.

For raw inputs to the native projection kernel, the padded groups in each
row tile must fit the activation work buffer. Raw batches are split into
consecutive tiles until the compiled row limit or the buffer budget is met.
Prepared snapshots already contain these groups, so their tiles only follow
the compiled row limit.
`run_projections` can use the kernel for a compatible bank on the same
input rows, including layers with mixed weight precisions or sparsity.
When a single raw row exceeds the activation work buffer, or the native row
kernels are unavailable, the native quantizer can still supply signed byte
codes for the Torch grouped products. It handles 32,768 to 262,144 padded
activation values at once. Larger affine and minimum-offset workloads
quantize consecutive group windows within the same budget when a whole
group fits. Torch handles individual groups when a window falls outside
native quantization support.

Symmetric and affine raw projections also have fused quantization and
projection kernels for dense and 2:4 weights. The 2:4 variants validate every
mask quartet and the padding before writing results, check that activations
are finite, and store four-bit codes as signed byte lanes for the sparse lane
gather. A compatible bank of dense, 2:4 or mixed projections quantizes its
input once and projects it through each weight. Mixed banks use signed byte
lanes for four-bit activations so dense and sparse kernels read the same
shared codes. Fused raw kernels reuse per-thread activation scratch buffers
without clearing bytes that quantization overwrites.

Minimum-offset raw projections also have fused row and bank kernels for dense,
mixed and 2:4 weights. They require the activation inclusion mask, support
float16 and bfloat16 narrowing, and return to the shared quantizers when
signed-zero ties require the Torch rounding path.

On ARM dot-product builds, `prepare_activations` can zero selected residual
features inside the quantizer for contiguous CPU inputs in symmetric and
affine modes. This path requires at least eight rows and 32,768 input
values, up to 32 residual columns, and a stored group width up to 512
features. It copies only groups containing residual columns into a
reusable buffer of at most 2 KiB. The snapshot still contains the original
residual values for the epilogue. Other inputs use the regular preparation
path.

Raw symmetric and affine projections can use the same residual zeroing
when the input has at least eight rows, its contiguous float32 tensor is
at least 512 KiB, and one row's padded groups fit the activation work
buffer. Larger batches quantize consecutive row tiles without copying the
whole input. Fused raw kernels apply this zeroing while quantizing for the
projection; the shared quantizer applies it before native row kernels when
fusion is unavailable. The projection still takes residual values from the
original input for the epilogue.

On ARM dot-product builds, dense and 2:4 kernels share a W4 or W8 weight
block across pairs of input rows. Dense pairing starts at a stored group
width of 16 features, and 2:4 pairing starts at 32 features. Dense kernels
share weight blocks across four rows with at least 64 outputs and a stored
group width of at least 256 features divisible by 32. The 2:4 kernel uses
four rows with a stored group width of at least 128 features. The kernels
handle remaining rows in pairs or individually. Each row uses its own
activation scales and offsets and accumulates groups in input order.

The dense kernel shares activation vectors across four output columns on
ARM dot-product builds. It uses this path for stored groups of at least
32 features and at least 32 output columns. W4/A4 accepts any stored group
width in that range. W8/A4 accepts widths divisible by 16. A8 with either
weight width accepts stored groups divisible by 32. The short-vector and
scalar dot products handle features after the last full 32-feature tile,
including an irregular last input group. Affine and minimum-offset
execution sum signed weight codes for their widened zero-point corrections.
The regular row kernel handles remaining output columns and other dense
layouts.

The kernel reads signed nibbles for W4 and signed bytes for W8. It forms
integer products and widened zero-point corrections, then accumulates scaled
groups in float64 in input order. Prepared snapshots preserve their
packed activation bytes. The 2:4 kernel checks the packed masks and
loads the activation lanes selected by each quartet. It consumes the
compressed weights directly. On ARM dot-product builds, the dense kernel
uses 32-feature tiles with a 16-feature vector tail. The 2:4 kernel uses
64-feature tiles with a 32-feature vector tail. Scalar handling covers any
remaining features. Native and Torch output tensors follow the same shape,
precision, and rounding contract.

On supported ARM builds, symmetric, affine and minimum-offset preparation
quantize and pack activations in one native call. The kernels write codes,
float32 scales, and the applicable zero points and minimums into their final
buffers. The native validator checks finiteness in blocks of 32 float32
values. Symmetric quantization writes eight signed codes per vector step,
using nibbles for packed A4 buffers.
Minimum-offset preparation excludes residual features and padding from the
range and applies the configured float16 or bfloat16 rounding at each stage.
It checks every group before writing the results and reuses the computed
minimums and scales for inputs with up to 1024 groups across all rows.
Torch handles groups with ambiguous signed zero extrema.
Prepared snapshots and direct inputs to dense weight banks store two A4
codes per byte. For a bank with 2:4 weights, direct inputs store one signed
byte per quantized activation so the kernel can gather its retained lanes
directly.

The Torch CPU path supports dense W4/W8 and 2:4 projections. Batched
execution chooses signed integer matrix products when the available
backend and shape permit them. It uses bounded product tiles for larger
dense groups and can join compatible dense projections over their output
columns. Sparse execution expands a bounded set of output weights for
integer matrix products or gathers by retained lane indices.

## Measure the decoding path

Use the single-projection command in the [benchmark guide](benchmarks.md#a-reproducible-projection-workload)
with one held-out row to measure token decoding. `direct` includes
activation quantization and the projection. `prepared` measures the
projection on an existing activation snapshot. The same report gives
the dense FP32 reference and its storage size. For a complete CPU decoder,
use [fixed-continuation scoring](benchmarks.md#a-fixed-continuation-for-two-models).
The `following_scores` interval measures cached continuation after the
first score.

On an Apple M5 Max with one PyTorch 2.13.0 math thread, a seeded single-row
W4/A4 projection with 4096 inputs and 1536 outputs took 2358 microseconds
through the Torch path and 193 through the native wheel, including
activation quantization. Its dense FP32 reference took 208 microseconds
on the same input. Batch size, group size, precision, CPU, and PyTorch
build affect these measurements. Retain the input and report JSON when
comparing runs.

On the same CPU and PyTorch build, an eight-row 2:4 W8/A8 minimum-offset
projection with 4097 inputs, 1536 outputs, and 128-feature groups took
1061 microseconds through the four-row kernel for direct execution and
955 microseconds from prepared activations. The earlier two-row kernel
took 1262 and 1133 microseconds respectively. A three-row W4/A4 control
with 2049 inputs and 512 outputs ran in 182 and 185 microseconds across
the two builds. Both wheels returned identical outputs in these runs.

For a 128-row W8/A4 affine projection with 512 inputs, 128 outputs and
64-feature groups, the four-column kernel reduced median direct latency
from 289 to 219 microseconds and prepared latency from 229 to 159
microseconds on the same CPU and PyTorch build. The 128-token mixed-width
Llama QKV run with that input width reduced grouped direct latency from
1112 to 989 microseconds. The one-token QKV case changed from 52.2 to
51.7 microseconds. All compared outputs matched bitwise. Use the
[Llama QKV experiment](cpu-qkv-experiment.md) to measure compatible and
split activation layouts.

At the same projection geometry, W8/A8 affine direct latency went from
284 to 204 microseconds and prepared latency from 225 to 144 microseconds.
In the 128-token mixed-width Llama QKV case with A8 activations, grouped
direct latency went from 1491 to 987 microseconds. The 48-feature W8/A8
group control used the regular row path and took about 35 microseconds
across the two builds.

For an eight-row dense W8/A8 affine projection with 4065 inputs, 257
outputs and 512-feature groups, four-row execution reduced direct latency
from 139 to 121 microseconds and prepared latency from 109 to 92
microseconds. The 128-token A8 Llama QKV case with 256-feature groups
measured 716 and 646 microseconds for grouped direct calls across the two
builds. Its 64-feature-group control used row pairs and measured 919 and
922 microseconds. The compared projection outputs matched bitwise on
PyTorch 2.13 and 2.8.

On PyTorch 2.13, preparing 256 rows with 8193 inputs, 256-feature groups
and four residual columns saved an 8 MiB input copy. Median affine A4
preparation went from 1429 to 1328 microseconds, and symmetric A4 went
from 974 to 830 microseconds. The 128-row, 257-input affine case near
the eligibility boundary measured 50.5 and 51.3 microseconds while saving
128.5 KiB. A one-row affine input used regular preparation and measured
17.6 and 17.7 microseconds.

For a 64-row affine A4 raw projection with 4096 inputs, 128 outputs and
128-feature groups, native residual zeroing removed a 1 MiB activation
copy. Median latency went from 824 to 775 microseconds on PyTorch 2.13
and from 709 to 695 microseconds on PyTorch 2.8. The 128-row, 1024-input
case removed a 512 KiB copy. A nearby 1023-input control kept the regular
route and measured 345 microseconds on both revisions with PyTorch 2.13.

For a 128-row affine A4 raw projection with 4096 inputs, 128 outputs and
128-feature groups, the padded batch exceeds the activation work buffer and
runs as two 64-row native tiles. Median raw latency on an Apple M5 Max with
one PyTorch 2.8.0 math thread fell from 8.58 to 1.26 milliseconds, and the
outputs remained bitwise identical. With four residual columns, tiled masked
quantization removed the full input copy and reduced median raw latency from
1.48 to 1.29 milliseconds; a 512-row batch went from 6.44 to 5.13
milliseconds on the same CPU and PyTorch build.

For 129 raw rows with 513 inputs, 64 outputs and 64-feature groups, an A4
minimum-offset projection runs in 128-row and one-row native tiles. Median
direct latency on an Apple M5 Max with one PyTorch 2.8.0 math thread fell
from 830 to 198 microseconds; the 128-row control measured 182
microseconds. The raw projection outputs were bitwise identical.

An A4 minimum-offset projection for 257 rows with 4097 inputs, 64 outputs
and 128-feature groups uses 62-row tiles to stay inside the activation
work buffer. Median raw latency on the same CPU and PyTorch build fell
from 9.45 to 1.93 milliseconds, and the outputs remained bitwise identical.

With the native wheel and pytest available, run the dense column checks to
compare the kernel against the independent integer and float64 reference.

```sh
python -m pytest -q tests/test_native_cpu.py -k native_dense_column_tiles
```
