"""Validate profile fingerprints while pricing models without dense storage."""

from hashlib import sha256
from io import BytesIO

import pytest
import torch

from quik.stock_import import _stream_tensor, _Tensor


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("buffer_values", [1, 4, 11])
def test_layer_hash_tracks_widened_values_independently_of_wire_bytes(
    dtype, buffer_values
):
    digest = sha256()
    reference = sha256()
    for name, values in (
        ("weight", torch.tensor([0.0, -0.0, 1 / 3, -2, 6.125, 0.5])),
        ("bias", torch.tensor([1.625, -0.875])),
    ):
        stored = values.to(dtype)
        width = stored.element_size()
        raw = stored.view(torch.uint8).numpy().tobytes()
        tensor = _Tensor(name, dtype, width, tuple(stored.shape), 0, len(raw))
        scratch = memoryview(bytearray(buffer_values * width))
        result = _stream_tensor(
            BytesIO(raw), tensor, None, scratch, True, layer_digest=digest
        )
        assert result == sha256(raw).digest()
        reference.update(stored.float().numpy().astype("<f4").tobytes())
    assert digest.hexdigest() == reference.hexdigest()
