# Compare CPU calibration methods on held-out activations

[Calibration and evaluation](calibration.md) · [Projection experiment](cpu-projection-experiment.md) · [Calibration experiment](../examples/cpu_calibration.py)

An installed SlateQuant package can run the experiment from a local checkout.
It generates a projection and correlated activations from a fixed seed,
uses one CPU math thread and requires no downloads.

```sh
python examples/cpu_calibration.py --sparsity dense > dense-fit.json
python examples/cpu_calibration.py --sparsity 2:4 --sparsity-selection activation \
  > sparse-fit.json
```

Each run compares an unclipped pack, a clipping search, and a fitted
projection that requests GPTQ for dense weights or SparseGPT for 2:4
weights. All three use the same weight precision, activation precision,
group size and residual columns. In the activation-based 2:4 run, the
unclipped pack selects its mask using the fit activations. This keeps the
initial mask selection comparable to the clipping search.

## Fit and evaluate separate inputs

The activation generator shares a latent input among adjacent groups of
four features and adds independent noise. The experiment generates
separate fit and held-out rows. It also evaluates the held-out rows after
flipping and rescaling alternating features to change their correlations.
The clipping search and feedback solver receive only the fit rows.

The solver reports which method it selected. Feedback can leave the
clipped projection in use when it fails to improve fit error. Compare
the dense float64 output errors on the held-out and shifted rows to see
how the fitted projection transfers. Their errors do not enter method
selection.

`fit_timings` measures each pack or calibration call, excluding held-out
scoring. The report also gives tensor payload sizes and fingerprints for
the weights, activations and selected packed parameters. Match the
input fingerprints when comparing different PyTorch builds.
