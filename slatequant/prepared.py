"""Reusable activation snapshots for compatible packed projections."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class _ActivationLayout:
    device: torch.device
    inputs: int
    group_size: int
    activation_bits: int
    mode: str
    precision: str | None
    residual_columns: tuple[int, ...]


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class PreparedActivations:
    """A snapshot created by :meth:`PackedProjection.prepare_activations`."""

    _layout: _ActivationLayout
    _shape: torch.Size
    _groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    _native_groups: tuple | None
    _residual: torch.Tensor | None
    _producer: torch.cuda.Stream | None
    _ready: torch.cuda.Event | None

    def __init__(self):
        raise TypeError("Use PackedProjection.prepare_activations to prepare inputs")

    @classmethod
    def _create(cls, layout, shape, groups, residual, native_groups=None):
        producer, ready = None, None
        if layout.device.type == "cuda":
            producer = torch.cuda.current_stream(layout.device)
            ready = torch.cuda.Event()
            ready.record(producer)
        prepared = object.__new__(cls)
        object.__setattr__(prepared, "_layout", layout)
        object.__setattr__(prepared, "_shape", shape)
        object.__setattr__(prepared, "_groups", groups)
        object.__setattr__(prepared, "_native_groups", native_groups)
        object.__setattr__(prepared, "_residual", residual)
        object.__setattr__(prepared, "_producer", producer)
        object.__setattr__(prepared, "_ready", ready)
        return prepared

    @property
    def shape(self):
        """Return the captured input tensor shape."""
        return self._shape

    @property
    def device(self):
        """Return the device of the captured activation buffers."""
        return self._layout.device

    @property
    def code_bytes(self):
        """Return the stored bytes of the quantized activation codes."""
        codes = self._groups[0]
        return codes.numel() * codes.element_size()

    @property
    def payload_bytes(self):
        """Return the tensor bytes for codes, metadata, and residuals."""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self._groups, self._residual)
            if tensor is not None
        )

    def _wait_for_producer(self):
        if self._ready is not None:
            consumer = torch.cuda.current_stream(self.device)
            if consumer != self._producer:
                consumer.wait_event(self._ready)
                if self._residual is not None:
                    self._residual.record_stream(consumer)
