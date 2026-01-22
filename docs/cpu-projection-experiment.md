# Reproduce a CPU projection comparison

[CPU inference](cpu.md) · [Benchmark report format](benchmarks.md) · [Projection experiment](../examples/cpu_projection.py)

Use a local checkout and a Python environment with PyTorch, NumPy and
setuptools installed. From the project root, install SlateQuant without contacting
a package index. A compatible compiler enables the optional native CPU
extension.

```sh
python -m pip install --no-build-isolation --no-deps --no-index .
```

Run one projection with 513 input features, a one-feature tail, bias and a
retained residual column. The script generates activations and weights from a fixed CPU seed.
It also fixes PyTorch to one math thread.

```sh
python examples/cpu_projection.py --rows 32 --inputs 513 --outputs 256 \
  --weight-bits 4 --activation-bits 4 --group-size 128 \
  --mode min-offset --activation-dtype bfloat16 --repeats 11 > projection.json
```

Given the script path and its helper in the same directory, the command
works from any working directory against that installed SlateQuant package.
For compressed 2:4 weights, add `--sparsity 2:4`. Use a group size
divisible by four. Minimum-offset activation precision must match the
weight precision. Symmetric and affine modes also accept mixed W4/A8
or W8/A4.

## Read the projection report

`default` uses the installed CPU dispatch. `torch` disables the optional
native bindings for the comparison. `dense` times the dense FP32 layer
with the same input, weight and bias. The prepared runs both use the same
activation snapshot after checking that both preparation backends produced
identical activation buffers.

Each measured round rotates the starting operation. The direct interval
includes activation preparation. The `prepare` interval measures that
work alone, and the `prepared` interval measures projection with a reused
snapshot. Warmup, backend switching, numerical checks and call tracing
occur outside the recorded samples. The report includes all measured
samples, their median and the nearest-rank 95th percentile.

`native_projection_calls` records the actual native projection invocations
during verification. An empty list on the default route means that workload
used the Torch projection on the installed runtime. The JSON also reports
bitwise matches across backends, packed weight and activation payload bytes,
and error against the dense float64 reference.

The input, parameter, prepared and output SHA-256 values identify the
workload and results. To compare separate PyTorch installations, run the
same command in each environment and first match the activation and dense
parameter fingerprints. Match the packed parameter, prepared and output
fingerprints to check bitwise equivalence before interpreting timing changes.
Record the reported PyTorch build, processor architecture and thread count
with the measurements.
