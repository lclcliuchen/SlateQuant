# Inspect CPU dispatch boundaries

[CPU inference](cpu.md) · [Projection comparison](cpu-projection-experiment.md) · [Dispatch experiment](../examples/cpu_dispatch.py)

Install SlateQuant in your Python environment and run the cases from a local
checkout. The experiment uses one CPU math thread and generates its own
inputs and weights.

```sh
python examples/cpu_dispatch.py --repeats 7 > dispatch.json
```

Each case compares direct and prepared outputs on the default and Torch
paths. The report gives the actual native projection calls for both
paths. Each launch records its input row count, weight precision and
sparsity. These observations happen outside the timed trials.

| Cases | Boundary under test |
| --- | --- |
| `single-row` | Scalar or ARM kernel availability |
| `narrow-at-16`, `narrow-at-17` | Two dense projections sharing one short group and 64 total outputs |
| `mixed-at-17` | Compatible dense W4 and 2:4 W8 projections sharing A4 activations |
| `at-arm-cap`, `above-arm-cap` | 128 and 129 rows |
| `at-raw-budget`, `above-raw-budget` | 2048 and 2049 input features at 128 rows |

With the ARM dot-product extension and the NumPy buffer adapter, the
17-row narrow dense case takes the Torch path. Its mixed counterpart
uses native kernels. The 129-row case runs as 128-row and one-row native
tiles, which appear as separate calls in the report. At 128 rows and
2049 input features, the padded activation groups exceed the raw work
buffer, so raw inputs run as 120-row and 8-row tiles while the prepared
snapshot uses one 128-row tile.
A pure Python wheel reports empty native call lists and exercises the
same bitwise checks.

Pass `--case` once per selected workload. Each case has a seed derived
from its position in the full matrix, so its fingerprints stay the same
when you run it on its own. Match those fingerprints when comparing the
reports from separate installations.

```sh
python examples/cpu_dispatch.py --case narrow-at-17 --case mixed-at-17
```
