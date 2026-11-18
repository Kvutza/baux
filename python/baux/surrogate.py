"""Surrogate model configurations, neighbor indices, and metric learning policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .enn.posterior_flags import DiagonalMetric, MetricLearning
from .enn.surrogate_config import ENNSurrogate, SurrogateFit
from .index import (
    INDEX_NAMES,
    DistanceMetric,
    NeighborIndex,
    NoSurrogate,
    Storage,
)


class SurrogateProvider(Protocol):
    """Protocol implemented by custom `ExternalSurrogate` providers."""

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        y_var: np.ndarray | None = None,
        /,
    ) -> object:
        """Fit the surrogate on observed inputs, targets, and optional variances."""
        ...

    def predict(self, x: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive mean and standard error arrays for query points `x`."""
        ...

    def draw(self, x: np.ndarray, num_draws: int, seed: int, /) -> np.ndarray:
        """Draw correlated posterior samples at `x` with integer RNG `seed`."""
        ...


@dataclass(frozen=True)
class GaussianProcess:
    """Configuration for a Gaussian process surrogate."""


@dataclass(frozen=True)
class ExternalSurrogate:
    """Create independent providers implementing ``fit``, ``predict``, and ``draw``."""

    factory: Callable[[], object]
    fit_steps: int = 50

    def __post_init__(self) -> None:
        if not callable(self.factory):
            raise TypeError("surrogate factory must be callable")
        if self.fit_steps <= 0:
            raise ValueError("fit_steps must be positive")


Surrogate = NoSurrogate | GaussianProcess | ENNSurrogate | ExternalSurrogate

__all__ = [
    "INDEX_NAMES",
    "DiagonalMetric",
    "DistanceMetric",
    "ENNSurrogate",
    "ExternalSurrogate",
    "GaussianProcess",
    "MetricLearning",
    "NeighborIndex",
    "NoSurrogate",
    "Storage",
    "Surrogate",
    "SurrogateFit",
    "SurrogateProvider",
]
