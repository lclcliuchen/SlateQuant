"""Reject a shared model before replacing any caller's registered children."""

import pytest
import torch
from torch import nn

from slatequant import (
    PackedProjection,
    evaluate_calibrated_causal_lm,
    evaluate_calibrated_model,
)


class UnsafeDecoder(nn.Sequential):
    def __deepcopy__(self, memo):
        return self


@pytest.mark.parametrize("causal", [True, False])
def test_evaluation_keeps_the_original_decoder_intact_when_copy_is_shared(causal):
    decoder = UnsafeDecoder(nn.Embedding(16, 8), nn.Linear(8, 16, bias=False))
    decoder[1].eval()
    original = decoder[1]
    params = {
        name: param.detach().clone() for name, param in decoder.named_parameters()
    }
    projections = {"1": PackedProjection.from_weight(original.weight, group_size=4)}
    rows = [[1, 2, 3, 4]]
    with pytest.raises(ValueError, match="isolate registered tensors"):
        if causal:
            evaluate_calibrated_causal_lm(
                decoder, projections, rows, context_size=4, workload="tokens"
            )
        else:
            evaluate_calibrated_model(
                decoder, projections, [torch.tensor(rows)], workload="scores"
            )
    assert decoder[1] is original
    assert decoder.training and decoder[0].training and not decoder[1].training
    for name, parameter in decoder.named_parameters():
        assert torch.equal(parameter, params[name])
