# Storage format

[Project guide](../README.md) · [Local decoder workflow](stock-models.md)

## SlateQuant 3 data compatibility

Use a new output directory when switching from 2.x. Version 3 changes the
archive identifiers, profile and checkpoint headers, packed state metadata
and the hash domains used for partitioning and precision selection. The
numeric suffix in a bundle schema describes the feature set within the
format, independently of the package version.

Keep a copy of your 2.x artifacts and the environment that produced them.
Start from the dense weights and the source corpus. Regenerate the split,
profiles, packed weights and reports together. Pin the new manifest digest
before fitting. The same split seed can now select different documents.
Compare models on identical held-out records and verify that those records
were excluded from both calibration runs.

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

Read the version at the end of the manifest's `schema` field. The writer
chooses a version according to the features present in the bundle.

| Version | Features recorded |
| --- | --- |
| 2 | Dense projections with symmetric activation codes |
| 3 | Per-projection dense or 2:4 layout with symmetric activations |
| 4 | Explicit activation modes, including affine quantization |
| 5 | Minimum-offset mode with an explicit arithmetic dtype |
| 6 | Independent activation widths, including symmetric or affine INT4 |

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
