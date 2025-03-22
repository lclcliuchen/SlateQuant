# Storage format

[Project guide](../README.md) · [Local decoder workflow](stock-models.md)

## Packed runtime and bundle format

Every weight row has an independent scale for each input group. INT4 stores
two signed codes per byte, with the first code in the low nibble. INT8
stores one signed code per byte. Runtime activations are quantized
dynamically per input row and group. Symmetric and affine modes use INT4 or INT8
activation codes. Minimum-offset codes follow the weight width. Group dot
products use int32. The CPU and CUDA paths rescale and accumulate in
float64 before returning float32 output. Residual features and bias are
added in float64 after the integer groups are rescaled.

A bundle is a ZIP file with a JSON manifest and little-endian numeric
payloads. The reader validates dimensions, lengths, scales, reserved
codes, sparse masks, and padding. Saving replaces a bundle only after
writing the complete new archive.

Symmetric dense-only bundles are written as `quik-packed/2`. A symmetric
bundle with sparse layers uses `quik-packed/3`, with each projection
declaring either `"dense"` or `"2:4"` in its shape. Bundles containing any
affine layer use `quik-packed/4`, where each shape records an activation
mode. Bundles containing a minimum-offset layer use `quik-packed/5`, which
adds the explicit activation arithmetic dtype. Versions 2 and 3 load with
symmetric activations. Bundles containing a symmetric or affine A4 projection
use `quik-packed/6`, which records the activation width in every layer's shape.

A sparse projection has a
`projections/<index>/masks.bin` entry. Its four-bit masks contain two set
bits naming retained lanes in each block. The earlier block goes in the
low nibble. The codes entry holds two signed values per block in ascending
lane order. Unused mask nibbles and retained codes in padded input lanes
are zero.

Over complete groups that have an even number of blocks, codes and masks
use 3 bytes per 8 inputs for INT4 and 5 bytes per 8 inputs for INT8. Dense
codes use 4 and 8 bytes respectively. For a 64 × 128 layer using group size
128 and no bias or residuals, the measured tensor payload, including
scales, is 3,328 bytes for sparse INT4 or 5,376 bytes for sparse INT8. The
corresponding dense packed payloads are 4,352 and 8,448 bytes.

On a one-thread CPU fixture with 64 × 128 random weights and 32 activation
rows from PyTorch seed 68141, every sparse output matched an independently
pruned dense packed reference at the same bit width. Against the original
unpruned float64 reference on that fixture, MSE was 1.643 for dense INT4
and 17.297 for sparse INT4. For INT8 it was 0.011 and 16.603, respectively.
The amount of pruning error depends on the layer and inputs.
