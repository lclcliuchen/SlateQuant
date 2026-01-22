# Measure shared Llama QKV quantization on CPU

[CPU inference](cpu.md) · [Stock model matrix](cpu-model-matrix.md) · [QKV experiment](../examples/cpu_qkv.py)

With SlateQuant and the stock runtime dependencies installed, run the standalone
experiment on one CPU math thread. It builds a seeded Llama model with eight
query heads and two key/value heads and captures the shared input to the second
decoder block's attention projections during a normal dense forward pass.
It times those projection calls after capture and packing. No model download is
needed.

```sh
python examples/cpu_qkv.py --rows 32 --hidden-width 256 --repeats 15 > qkv.json
```

The default uses affine A4 activations with W4 query and W8 key/value weights.
All three projections retain input columns 2 and 17 at floating point and
share one quantization layout. To measure two layouts on the same input, give
the value projection a different residual column set.

```sh
python examples/cpu_qkv.py --rows 32 --hidden-width 256 \
  --value-residual-columns 5 23 --repeats 15 > qkv-split.json
```

The value projection then has its own snapshot. For minimum-offset activation
quantization, use matching activation and weight bit widths on every projection.

```sh
python examples/cpu_qkv.py --rows 1 --hidden-width 256 --mode min-offset \
  --weight-bits 4 4 4 --activation-bits 4 > qkv-token.json
```

`separate` passes the raw input to each packed projection. `grouped` runs the
compatible projections together on that input with `run_projections`.
`prepare` builds one snapshot per compatible set. `grouped_prepared` reuses
those snapshots, so add the preparation cost when estimating a single use.
The experiment checks the output elements and the snapshot buffers for bitwise
equality across the installed and Torch-only paths. The dense reference runs
the three stock projections separately.

`observed_routes` counts quantized row/group pairs and native projection calls
outside the timing loop. A shared A4 snapshot can avoid repeating quantization
while still issuing separate native projection calls. Compare the recorded
timing samples for your geometry. `shared_activation_groups` reports the packed
activation code bytes and the payload including scales, zero points or
minimums, and residual inputs. The dense error measurements describe these
captured activations and seeded weights. The timings cover the projections
only. For whole decoder latency and cache measurements, use the
[stock model matrix](cpu-model-matrix.md).
