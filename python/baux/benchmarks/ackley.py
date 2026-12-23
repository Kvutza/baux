"""Single- and bi-objective Ackley benchmark functions."""

from __future__ import annotations

import numpy as np
from numpy.random import Generator


def ackley_core(
    x: np.ndarray, a: float = 20.0, b: float = 0.2, c: float = 2 * np.pi
) -> np.ndarray:
    """Compute the standard Ackley function centered at `x = 1`."""
    if x.ndim == 1:
        x = x[None, :]
    x = x - 1
    term1 = -a * np.exp(-b * np.sqrt((x**2).mean(axis=1)))
    term2 = -np.exp(np.cos(c * x).mean(axis=1))
    return term1 + term2 + a + np.e


class Ackley:
    """Noisy maximization wrapper around the Ackley benchmark function."""

    def __init__(self, noise: float, rng: Generator):
        self.noise = noise
        self.rng = rng
        self.bounds = [-32.768, 32.768]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate negated Ackley objective values at `x` with additive noise."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        y = -ackley_core(x) + self.noise * self.rng.normal(size=(x.shape[0],))
        return np.asarray(y, dtype=float)


class DoubleAckley:
    """Two-objective Ackley benchmark function over even-dimensional inputs."""

    def __init__(self, noise: float, rng: Generator):
        self.noise = noise
        self.rng = rng
        self.bounds = [-32.768, 32.768]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the two-output negated Ackley objective at `x`."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        n, d = x.shape
        if d % 2 != 0:
            raise ValueError("num_dim must be even for DoubleAckley")
        mid = d // 2
        x1 = x[:, :mid]
        x2 = x[:, mid:]
        y1 = -ackley_core(x1) + self.noise * self.rng.normal(size=n)
        y2 = -ackley_core(x2) + self.noise * self.rng.normal(size=n)
        return np.stack([y1, y2], axis=1)


__all__ = ["Ackley", "DoubleAckley", "ackley_core"]
