"""Batch proposals, evaluation identities, and telemetry for baux optimizers."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from .config.encode import enn_k, is_lhd
from .config.optimizer import OptimizerConfig
from .surrogate import (
    ENNSurrogate,
    ExternalSurrogate,
    GaussianProcess,
    NoSurrogate,
)

if TYPE_CHECKING:
    from .pytree import PyTreeSpec


@dataclass(frozen=True, slots=True)
class Telemetry:
    """Timing and candidate-count telemetry from an optimizer proposal step."""

    dt_fit: float
    dt_sel: float
    dt_gen: float = 0.0
    dt_tell: float = 0.0
    num_candidates: int = 0


@dataclass(frozen=True, slots=True)
class _Plan:
    kind: str
    k: int = 10
    gp: object | None = None
    fit_steps: int = 50


@dataclass(frozen=True, order=True)
class AskId:
    """Opaque, process-wide identity for one regional evaluation.

    The optimizer checks this token against the proposal's stored generation
    provenance when completing or cancelling it. Pass it back unchanged.
    """

    value: int

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise TypeError("AskId.value must be an integer")
        if self.value < 0 or self.value >= 2**64:
            raise ValueError("AskId.value must fit in an unsigned 64-bit integer")


@dataclass(frozen=True)
class AskBatch:
    """Coordinates, evaluation identities, and structured PyTree views from one ask."""

    ids: tuple[AskId, ...]
    points: np.ndarray
    spec: PyTreeSpec | None = None
    weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.points.ndim != 2 or self.points.shape[0] != len(self.ids):
            raise ValueError("AskBatch points must have one row per evaluation ID")

    @property
    def params(self) -> tuple[object, ...]:
        """Return per-arm parameter PyTrees when initialized with a PyTreeSpec."""
        if self.spec is not None:
            return self.spec.unflatten_batch(self.points, weights=self.weights)
        return tuple(self.points[i] for i in range(self.points.shape[0]))

    @property
    def stacked(self) -> object:
        """Return a PyTree with leaves stacked along `(num_arms, *shape)`."""
        if self.spec is not None:
            return self.spec.unflatten_stacked(self.points, weights=self.weights)
        return self.points

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def __array__(
        self, dtype: DTypeLike | None = None, copy: bool | None = None
    ) -> np.ndarray:
        if copy:
            return np.array(self.points, dtype=dtype, copy=True)
        return np.asarray(self.points, dtype=dtype)


def _obs(
    x: ArrayLike, y: ArrayLike, yvar: ArrayLike | None, d: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or x_arr.shape[1] != d:
        raise ValueError(f"x must have shape (n, {d}), got {x_arr.shape}")
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if y_arr.ndim != 2 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError(f"y must have shape ({x_arr.shape[0]}, m), got {y_arr.shape}")
    yvar_arr: np.ndarray | None = None
    if yvar is not None:
        yvar_arr = np.asarray(yvar, dtype=float)
        if yvar_arr.ndim == 1:
            yvar_arr = yvar_arr.reshape(-1, 1)
        if yvar_arr.shape != y_arr.shape:
            raise ValueError(
                f"y_var must have shape {y_arr.shape}, got {yvar_arr.shape}"
            )
    return x_arr, y_arr, yvar_arr


def _plan(cfg: OptimizerConfig) -> _Plan:
    if is_lhd(cfg):
        return _Plan("lhd")
    sur = cfg.surrogate
    match sur:
        case ENNSurrogate():
            return _Plan("enn", enn_k(cfg))
        case NoSurrogate():
            return _Plan("zero")
        case GaussianProcess():
            if sys.platform == "emscripten":
                raise RuntimeError(
                    "GaussianProcess / baux.gp() requires PyTorch + GPyTorch and is "
                    "disabled in browser WASM; use baux.enn() or baux.zero(), "
                    "or switch Runtime to Local Native."
                )
            from ._gp import Surrogate as _GpSurrogate

            return _Plan("gp", gp=_GpSurrogate())
        case ExternalSurrogate():
            return _Plan("gp", gp=sur.factory(), fit_steps=sur.fit_steps)
        case _:
            assert_never(sur)


__all__ = [
    "AskBatch",
    "AskId",
    "Telemetry",
    "_obs",
    "_plan",
]
