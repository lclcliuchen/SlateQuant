# SlateQuant

Pack linear layers into grouped INT4 or INT8 codes, keep sensitive input
channels in floating point and measure the error against a dense reference.
Run the same bundle on a CPU or an NVIDIA GPU. For a full decoder,
SlateQuant calibrates local Safetensors, writes sharded checkpoints and
measures how much each compressed layer changes the next-token distribution.

For existing datasets, read the [version 3 storage and partition changes](docs/format.md#slatequant-3-data-compatibility) before rebuilding.

## Start here

| Goal | Guide |
| --- | --- |
| Fit one linear layer and select an activation format | [Projection packing](docs/projections.md) |
| Run an offline GPT-2, Llama, Mistral, OPT or Falcon workflow | [Stock decoder guide](docs/stock-models.md) |
| Find the largest changes in next-token probabilities | [Distribution comparison](docs/distribution-comparison.md) |
| Train two byte decoders and check a TorchArchive round trip under disk budgets | [Decoder exchange](docs/decoder-exchange.md) |
| Size a decoder before allocating weights and verify a saved model digest | [Stock model inspection](docs/stock-inspection.md) |
| Check a packed model and locate tensor bytes across shards | [Checkpoint inspection](docs/checkpoint-inspection.md) |
| Convert text and score just the answer | [Text preparation](docs/text-data.md) |
| Keep repeated token sequences in the same data partition | [Verified token splits](docs/token-splits.md) |
| Bind projections, restore a model or stream cached tokens | [Model integration](docs/models.md) |
| Choose precision under a storage limit or measure residual error | [Calibration and evaluation](docs/calibration.md) |
| Collect, merge and reuse per-column activation statistics | [Input profiles](docs/input-profiles.md) |
| Balance decoder channels and verify a dense export | [Stock model smoothing](docs/stock-smoothing.md) |
| Fit a decoder to a tensor and checkpoint budget | [Precision search](docs/precision-search.md) |
| Measure the effect of restoring individual layers and save the best fit | [Layer sensitivity](docs/precision-search.md#restore-selected-layers) |
| Measure projection latency and fixed-token decoding | [Benchmark protocol](docs/benchmarks.md) |
| Build native or portable wheels and decode single tokens | [CPU inference](docs/cpu.md) |
| Compare default, Torch and dense calls on the same CPU inputs | [Projection experiment](docs/cpu-projection-experiment.md) |
| Compare continuation scores and cache sizes across five model families | [CPU model matrix](docs/cpu-model-matrix.md) |
| Install GPU dependencies and select a CUDA execution path | [CUDA inference](docs/cuda.md) |
| Inspect the bytes used by dense and 2:4 projection bundles | [Storage format](docs/format.md) |

## Install

From the project root, use Python 3.10 or newer with PyTorch.

```sh
python -m pip install .
slatequant --help
```

For local tokenizer JSON files alone, install `python -m pip install '.[text]'`.
For local model import, token scoring and decoding, install
`python -m pip install '.[stock]'`. CUDA kernels use the matching CuPy extra
and an NVIDIA toolkit. The [CUDA guide](docs/cuda.md) lists the device
requirements for individual paths.

Use `import slatequant` in Python or `python -m slatequant` from a shell.
The examples use the optional `.sqpack` suffix for projection bundles.

## Measure a packed layer

This CPU example fits one 32 × 128 weight matrix. Each group of 32 inputs
uses a separate scale. Two input features retain their floating weights.
The evaluation rows are drawn after the calibration rows and never used in
the fit.

```python
import torch
from slatequant import calibrate_projection, evaluate_projection

rng = torch.Generator().manual_seed(1294)
weight = torch.randn(32, 128, generator=rng)
rows = torch.randn(80, 128, generator=rng)
fit = calibrate_projection(
    weight,
    rows[:64],
    bits=4,
    activation_bits=4,
    group_size=32,
    keep=2,
    weight_method="gptq",
)
packed = fit.projection
assert packed(rows[64:]).shape == (16, 32)
report = evaluate_projection(packed, weight, rows[64:], workload="held-out")
print(report["storage"]["packed_payload_bytes"])
print(report["error"]["relative_l2_error"])
```

The payload counts the packed codes, scales, floating features and their
indices. The comparison uses a dense CPU float64 calculation from the same
float32 inputs. Reducing the payload changes the error and can increase
latency on small inputs. Benchmark the target device and shape.

## Pack a local model

Use an existing local model directory, a separate calibration file and a
held-out file. Each nonempty JSON Lines record is one document of integer
token IDs. The commands below assume the model supports 128 tokens per
window. Choose a new output path.

```sh
slatequant pack-stock dense fit.jsonl packed \
  --all-blocks --int8-down --bits 4 --activation-bits 4 \
  --context-size 128 --max-rows 64 --weight-method gptq
slatequant score-stock packed dense/config.json heldout.jsonl \
  --reference dense --workload validation --context-size 128 --stride 64
```

The score report includes the number of evaluated targets, perplexity,
top-1 accuracy and agreement, and the change in mean negative log likelihood.
Add `--compare-distributions` to measure vocabulary-wide changes even when
both models predict the same token.
When working from one corpus, use [a verified split](docs/token-splits.md)
to give calibration and scoring separate inputs. Pin its manifest in both
commands to detect a changed dataset between runs.
To start with only this repository, follow the
[offline training example](docs/stock-models.md#run-the-whole-pipeline).
It builds the model and data files, verifies the score counts and demonstrates
streaming generation.

## Choose a representation

- Use a projection bundle when a caller owns the surrounding model and
  supplies its activations. `slatequant inspect` reports the stored projections.
- Use a full model checkpoint when the remaining dense tensors must travel
  with the packed layers. Restore it with an architecture-compatible template.
- Use a sharded model checkpoint for bounded file sizes. Keep its index and
  payloads together. Each payload is verified during loading.

See [LICENSE](LICENSE) for the terms distributed with this project.

## Verify the installation

Install the stock dependencies for the decoder tests. The CPU suite can run
offline after installation. The optional device tests require the appropriate
CUDA extra and a compatible GPU.

```sh
python -m pip install '.[stock]' pytest
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests
```

On an NVIDIA host, require the CUDA tests to run and fail if the device is
unavailable.

```sh
SLATEQUANT_REQUIRE_CUDA=1 python -m pytest -q -m cuda
```
