"""Resident Metal FBT/PISA model execution and asynchronous invocations."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._tensor import Buffer

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ..baux_rust import NativeBuffer, NativePending


@dataclass(frozen=True)
class ModelOutput[T]:
    """Resident per-token losses and per-sequence negative log likelihoods."""

    token_losses: T
    sequence_nlls: T


class ModelInvocation:
    """One queued FBT/PISA model forward pass."""

    def __init__(self, model: ResidentModel, pending: NativePending) -> None:
        self._model = model
        self._pending = pending

    def ready(self) -> bool:
        """Whether native model outputs are ready without reading them."""
        return self._pending.ready()

    def wait(self) -> ModelOutput[Buffer]:
        """Consume the completion and return resident model outputs."""
        return self._model._output(self._pending.wait())

    def __await__(self) -> Generator[object, None, ModelOutput[Buffer]]:
        import asyncio

        return asyncio.to_thread(self.wait).__await__()


class ResidentModel:
    """Initialized fixed-shape FBT/PISA model with resident Metal parameters.

    Inputs are copied into owned native allocations at submission. Results stay
    resident until :meth:`get`; dropping an invocation does not cancel work.
    ``backend="tvm"`` invokes the production Metal kernels through native Relax
    with retained device buffers. ``backend="native"`` invokes them directly.
    """

    def __init__(
        self,
        *,
        model: str = "mhc4",
        initialization: str = "mhc4",
        seed: int | None = None,
        backend: Literal["native", "tvm"] = "native",
    ) -> None:
        from .. import baux_rust

        self._native = baux_rust.ResidentModel(
            model=model, initialization=initialization, seed=seed, backend=backend
        )

    @property
    def backend(self) -> str:
        """Execution runtime; both options retain the production Metal kernels."""
        return self._native.backend

    @property
    def parameters(self) -> int:
        """Number of resident FP16 model parameters."""
        return self._native.parameters

    @property
    def rows(self) -> int:
        """Required number of token, label, and mask elements per call."""
        return self._native.rows

    def _inputs(
        self, tokens: ArrayLike, labels: ArrayLike, mask: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = (
            np.asarray(tokens, dtype=np.uint32, order="C"),
            np.asarray(labels, dtype=np.uint32, order="C"),
            np.asarray(mask, dtype=np.uint8, order="C"),
        )
        names = ("tokens", "labels", "mask")
        for name, value in zip(names, values, strict=True):
            if value.ndim != 1 or value.size != self.rows:
                raise ValueError(f"{name} must have shape ({self.rows},)")
        return values

    def _output(self, values: Sequence[NativeBuffer]) -> ModelOutput[Buffer]:
        if len(values) != 2:
            raise RuntimeError("resident model returned an invalid output count")
        return ModelOutput(
            Buffer(self, values[0]),
            Buffer(self, values[1]),
        )

    def submit(
        self, tokens: ArrayLike, labels: ArrayLike, mask: ArrayLike
    ) -> ModelInvocation:
        """Queue a forward pass and return without reading its outputs."""
        inputs = self._inputs(tokens, labels, mask)
        return ModelInvocation(self, self._native.submit(*inputs))

    def weights(self) -> np.ndarray:
        """Copy a consistent parameter snapshot from Metal to the host.

        Returns
        -------
        numpy.ndarray
            Independent, writable FP16 array of shape ``(parameters,)`` in
            canonical packed order. Mutating it does not update the model.

        Notes
        -----
        Blocks until readback completes and holds an immutable optimizer lease
        during the read. This explicit export is outside the resident hot path.
        """
        return np.frombuffer(self._native.weights(), dtype=np.float16).copy()

    def __call__(
        self, tokens: ArrayLike, labels: ArrayLike, mask: ArrayLike
    ) -> ModelOutput[Buffer]:
        """Run one model forward pass and retain its outputs on device."""
        return self.submit(tokens, labels, mask).wait()

    def get(self, output: ModelOutput[Buffer]) -> ModelOutput[np.ndarray]:
        """Copy a model output to host NumPy arrays."""
        if not isinstance(output, ModelOutput):
            raise TypeError("get expects a ModelOutput")
        for value in (output.token_losses, output.sequence_nlls):
            if value._owner is not self:
                raise ValueError("model outputs must belong to this model")

        def read(value: Buffer) -> np.ndarray:
            return (
                np.frombuffer(value._value.read(), dtype=value.dtype)
                .reshape(value.shape)
                .copy()
            )

        return ModelOutput(read(output.token_losses), read(output.sequence_nlls))
