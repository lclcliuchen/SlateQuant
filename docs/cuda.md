# CUDA inference

[Project guide](../README.md) · [Local decoder workflow](stock-models.md)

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

## Quantize and pack activations on CUDA

```sh
quik run attention.quik activations.npy query.npy --name query --device cuda --cuda-quantize --cuda-mma
```

`--cuda-quantize` fuses reduction, quantization, and packing for symmetric,
affine and minimum-offset A4/A8 activations. It writes packed codes and group metadata directly
on the active PyTorch CUDA stream. The following projection consumes those
buffers on the same stream, and `run-many` prepares them once for all selected
projections. Pass `cuda_quantize=True` to a projection, `prepare_activations`,
or `run_projections` in Python.

The prelaunch finite-input check applies to all modes. In minimum-offset
mode, each warp handles one row and group. The reduction excludes retained
floating features and padded positions. Each group stores its minimum, scale
and signed offset. The group scale has a lower bound of `1e-6` before the
conversion to FP16 or BF16. A scalar status read synchronizes with the
kernel so overflow in the narrower arithmetic raises an error before the
projection uses the codes.

Scale calculation follows [PyTorch CUDA scalar division](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu)
and multiplies the FP32 range by the rounded reciprocal of 15 or 255.
Direct division can produce a different scale at a low-precision rounding
boundary. Compare results with the same rounding convention and matching
activation dtype. The default PyTorch path remains available by omitting
`--cuda-quantize`.

Run the minimum-offset device checks on an NVIDIA host from the repository
root with the appropriate CUDA extra installed.

```sh
QUIK_REQUIRE_CUDA=1 python -m pytest -q -m cuda tests/test_cuda.py -k min_offset_native
```

## Tile CUDA batches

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

## Run packed projections with CUDA warp MMA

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

## Fused CUDA residual and bias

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
