"""Canonical FP32 parameter bytes shared by dense and streamed profiles."""


def _digest_tile(digest, tile):
    """Append finite values in logical row order, widening FP16 and BF16 first."""
    values = tile.detach().float().contiguous().numpy().astype("<f4", copy=False)
    digest.update(memoryview(values).cast("B"))
