"""Normal posterior predictive distribution for ENN models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import Generator


def _warpcol(
    mu: np.ndarray,
    se: np.ndarray,
    eps_j: np.ndarray,
    lower: float,
    upper: float,
) -> np.ndarray | None:
    import numpy as np

    pos = (se > 0.0)[..., None]
    if np.isfinite(lower) and np.isfinite(upper):
        span = upper - lower
        u = np.clip((mu - lower) / span, 1e-12, 1.0 - 1e-12)
        z = np.log(u / (1.0 - u))
        jac = np.maximum(span * u * (1.0 - u), 1e-12)
        step = np.where(se > 0.0, se / jac, 0.0)
        z_draws = np.clip(z[..., None] + step[..., None] * eps_j, -60.0, 60.0)
        return np.where(pos, lower + span / (1.0 + np.exp(-z_draws)), mu[..., None])
    if np.isfinite(lower):
        gap = np.maximum(mu - lower, 1e-12)
        step = np.where(se > 0.0, se / gap, 0.0)
        z_draws = np.clip(np.log(gap)[..., None] + step[..., None] * eps_j, -60.0, 60.0)
        return np.where(pos, lower + np.exp(z_draws), mu[..., None])
    if np.isfinite(upper):
        gap = np.maximum(upper - mu, 1e-12)
        step = np.where(se > 0.0, se / gap, 0.0)
        z_draws = np.clip(
            -np.log(gap)[..., None] + step[..., None] * eps_j, -60.0, 60.0
        )
        return np.where(pos, upper - np.exp(-z_draws), mu[..., None])
    return None


@dataclass
class ENNNormal:
    """Posterior predictive normal distribution with epistemic and aleatoric SE."""

    mu: np.ndarray
    se: np.ndarray
    se_epi: np.ndarray
    se_ale: np.ndarray
    idx: np.ndarray | None = None
    y_bounds: np.ndarray | None = None

    def sample(
        self,
        num_samples: int,
        rng: Generator,
        clip: float | None = None,
    ) -> np.ndarray:
        """Draw samples from the predictive distribution respecting output bounds."""
        import numpy as np

        eps = rng.normal(size=(*self.se.shape, num_samples))
        if clip is not None:
            eps = np.clip(eps, a_min=-clip, a_max=clip)
        draws = np.expand_dims(self.mu, -1) + np.expand_dims(self.se, -1) * eps
        if self.y_bounds is None:
            return draws
        bounds = np.asarray(self.y_bounds, dtype=float)
        if np.all(np.isneginf(bounds[:, 0]) & np.isposinf(bounds[:, 1])):
            return draws
        for j, (lower, upper) in enumerate(bounds):
            warped = _warpcol(
                np.asarray(self.mu[..., j], dtype=float),
                np.asarray(self.se[..., j], dtype=float),
                eps[..., j, :],
                float(lower),
                float(upper),
            )
            if warped is not None:
                draws[..., j, :] = warped
        return draws
