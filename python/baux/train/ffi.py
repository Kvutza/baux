"""Low-level `baux_rust.fbt` FFI accessors and array normalization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from ..baux_rust import _Arena, _FbtModule


class StepGuardProto(Protocol):
    """Immutable Rust-backed step-size reliability guard."""

    @property
    def ema_loss(self) -> float:
        """Current exponential moving average loss."""
        ...

    @property
    def scale(self) -> float:
        """Current step-size trust-region multiplier."""
        ...

    @property
    def backoffs(self) -> int:
        """Total divergence or non-finite backoffs observed."""
        ...

    def observe(self, loss: float) -> tuple[StepGuardProto, float]:
        """Pure transition returning `(next_guard, step_scale)`."""
        ...


def _ext() -> _FbtModule:
    from .. import baux_rust

    mod = getattr(baux_rust, "fbt", None)
    if mod is None:
        raise RuntimeError("baux_rust.fbt submodule is unavailable")
    return cast("_FbtModule", mod)


def _arenacls() -> type[_Arena]:
    cls = getattr(_ext(), "Arena", None)
    if cls is None:
        raise RuntimeError("baux_rust.fbt.Arena is unavailable")
    return cast("type[_Arena]", cls)


def _u32vec(value: ArrayLike, name: str) -> NDArray[np.uint32]:
    raw = np.asarray(value)
    if raw.ndim == 0 or raw.ndim > 2:
        raise ValueError(
            f"{name} must be a 1D or 2D integer array, got shape {raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}")
    if raw.size > 0 and (int(np.min(raw)) < 0 or int(np.max(raw)) > 0xFFFF_FFFF):
        raise ValueError(f"{name} values must lie in [0, 2^32 - 1]")
    return np.ascontiguousarray(raw, dtype=np.uint32).reshape(-1)
