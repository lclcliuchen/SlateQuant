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
