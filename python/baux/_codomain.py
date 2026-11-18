"""Output codomain maps: `Stiefel` James-Stein frames and `Affine` calibration.

References:
- Stein (1956), Proc. Third Berkeley Symp. 1:197-206; James & Stein (1961), Proc.
  Fourth Berkeley Symp. 1:361-379; Efron & Morris (1973), JASA 68(341):117-130;
  Higham (1986), SIAM J. Sci. Stat. Comput. 7(4):1160-1174 (`Stiefel`).
- Aitken (1935), Proc. R. Soc. Edinburgh 55:42-48; Vovk et al. (2005), Algorithmic
  Learning in a Random World; Lei et al. (2018), JASA 113(523):1094-1111,
  arXiv:1604.04173 (`Affine`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._seed import _readonly


def _as2d(arr: ArrayLike) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def _fitcal(
    mu: ArrayLike, y: ArrayLike, se: ArrayLike | None, *, weighted: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m2, y2 = _as2d(mu), _as2d(y)
    if m2.ndim != 2 or m2.shape != y2.shape or m2.shape[0] == 0:
        raise ValueError(f"mu {m2.shape} and y {y2.shape} must match (N, M)")
    s2 = None if se is None else np.maximum(_as2d(se), 1e-12)
    if s2 is not None and s2.shape != m2.shape:
        raise ValueError(f"se {s2.shape} must match mu {m2.shape}")
    w = np.ones_like(m2) if (not weighted or s2 is None) else 1.0 / (s2 * s2)
    sw, smu, sy = np.sum(w, axis=0), np.sum(w * m2, axis=0), np.sum(w * y2, axis=0)
    smumu, smuy = np.sum(w * m2 * m2, axis=0), np.sum(w * m2 * y2, axis=0)
    det = sw * smumu - smu * smu
    ok = (m2.shape[0] >= 2) & (
        np.abs(det) >= 1e-18 * np.maximum(np.abs(sw * smumu), 1.0)
    )
    sdet = np.where(ok, det, 1.0)
    a = np.where(ok, (smumu * sy - smu * smuy) / sdet, 0.0)
    b = np.where(ok, (sw * smuy - smu * sy) / sdet, 1.0)
    if s2 is None:
        return a, b, np.ones(m2.shape[1], dtype=float)
    z = (y2 - (a[None, :] + b[None, :] * m2)) / s2
    c = np.sqrt(np.mean(z * z, axis=0))
    return a, b, np.where(np.isfinite(c) & (c > 1e-6), c, 1.0)


@dataclass(frozen=True, init=False)
class Stiefel:
    """Orthonormal subspace frame `(M, F)` on `V_F(R^M)` for James-Stein contraction.

    References: Stein (1956); James & Stein (1961); Efron & Morris (1973);
    Higham (1986).
    """

    loadings: np.ndarray

    def __init__(self, loadings: ArrayLike) -> None:
        arr = _readonly(loadings)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Stiefel.loadings must be non-empty 2D, got {arr.shape}")
        object.__setattr__(self, "loadings", arr)

    @classmethod
    def from_factors(cls, factors: np.ndarray) -> Stiefel:
        """Project a full-column-rank factor matrix onto `V_F(R^M)` (Higham, 1986)."""
        arr = np.asarray(factors, dtype=float)
        if (
            arr.ndim != 2
            or arr.shape[0] < arr.shape[1]
            or arr.shape[1] == 0
            or not np.all(np.isfinite(arr))
        ):
            raise ValueError("factors must be finite (M, F) with M >= F >= 1")
        u, s, vh = np.linalg.svd(arr, full_matrices=False)
        if np.any(s <= 1e-12):
            raise ValueError("factors must have full column rank")
        return cls(u @ vh)

    @classmethod
    def from_cov(cls, y: np.ndarray, rank: int = 1) -> Stiefel:
        """Extract the top `rank` principal directions of `(N, M)` data on `V_rank`."""
        arr = np.asarray(y, dtype=float)
        r = int(rank)
        if (
            arr.ndim != 2
            or r < 1
            or r > arr.shape[1]
            or arr.shape[0] < r
            or not np.all(np.isfinite(arr))
        ):
            raise ValueError("y must be finite (N, M) with min(N, M) >= rank >= 1")
        yc = arr - np.mean(arr, axis=0, keepdims=True)
        _, s, vh = np.linalg.svd(yc, full_matrices=False)
        if np.any(s[:r] <= 1e-12):
            raise ValueError("y covariance has rank < requested rank")
        return cls(vh[:r].T)

    def transform_stein(
        self, mu: np.ndarray, se: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Adaptive Empirical-Bayes James-Stein orthogonal contraction per row."""
        mu_in, se_in = np.asarray(mu, dtype=float), np.asarray(se, dtype=float)
        mu_2d = mu_in.reshape(1, -1) if mu_in.ndim == 1 else mu_in
        se_2d = se_in.reshape(1, -1) if se_in.ndim == 1 else se_in
        if mu_2d.shape != se_2d.shape or mu_2d.shape[1] != self.loadings.shape[0]:
            raise ValueError(f"mu {mu_2d.shape} and se {se_2d.shape} shape mismatch")
        proj = self.loadings @ self.loadings.T
        p_diag = np.clip(np.diag(proj), 0.0, 1.0)
        d_perp = np.maximum(0.0, 1.0 - p_diag)
        mu_par = mu_2d @ proj.T
        r_perp = mu_2d - mu_par
        r_norm2 = np.sum(r_perp * r_perp, axis=1, keepdims=True)
        denom = r_norm2 + np.sum(
            (se_2d * se_2d) * d_perp[None, :], axis=1, keepdims=True
        )
        alpha = np.where(denom > 1e-30, r_norm2 / np.maximum(denom, 1e-30), 0.0)
        mu_out = mu_par + alpha * r_perp
        se_out = se_2d * np.sqrt(p_diag[None, :] + (alpha * alpha) * d_perp[None, :])
        if mu_in.ndim == 1:
            return _readonly(mu_out.reshape(-1)), _readonly(se_out.reshape(-1))
        return _readonly(mu_out), _readonly(se_out)

    stein = transform_stein


@dataclass(frozen=True, init=False)
class Affine:
    """Affine location-scale posterior map `(a + b*mu, c*se) in Aff(1)^M`.

    References: Aitken (1935); Vovk et al. (2005); Lei et al. (2018).
    """

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray

    def __init__(self, a: ArrayLike, b: ArrayLike, c: ArrayLike) -> None:
        a_arr, b_arr, c_arr = (
            _readonly(a).reshape(-1),
            _readonly(b).reshape(-1),
            _readonly(c).reshape(-1),
        )
        if not (a_arr.shape == b_arr.shape == c_arr.shape):
            raise ValueError("Affine a, b, c must have matching lengths")
        object.__setattr__(self, "a", a_arr)
        object.__setattr__(self, "b", b_arr)
        object.__setattr__(self, "c", c_arr)

    @classmethod
    def fit(cls, mu: np.ndarray, y: np.ndarray, se: np.ndarray | None = None) -> Affine:
        """Fit unweighted OLS `(a, b)` and residual uncertainty dispersion `c`."""
        return cls(*_fitcal(mu, y, se, weighted=False))

    @classmethod
    def fit_wls(cls, mu: np.ndarray, y: np.ndarray, se: np.ndarray) -> Affine:
        """Fit inverse-variance WLS (`w_i = se_i^-2`) `(a, b)` and dispersion `c`."""
        return cls(*_fitcal(mu, y, se, weighted=True))

    def conformal_scale(
        self, mu: np.ndarray, y: np.ndarray, se: np.ndarray, alpha: float = 0.1
    ) -> np.ndarray:
        """Compute finite-sample conformal quantile `q_{1-alpha}` on residuals.

        Uses nonconformity scores `|y - (a + b*mu)| / se`.
        """
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        m2, y2, s2 = _as2d(mu), _as2d(y), np.maximum(_as2d(se), 1e-12)
        if not (m2.shape == y2.shape == s2.shape and m2.shape[1] == self.a.shape[0]):
            raise ValueError("mu, y, se shapes must match (N, M)")
        n = m2.shape[0]
        if n == 0:
            raise ValueError("conformal_scale requires at least 1 calibration residual")
        z = np.sort(np.abs(y2 - (self.a[None, :] + self.b[None, :] * m2)) / s2, axis=0)
        idx = min(max(int(np.ceil((n + 1) * (1.0 - float(alpha)))) - 1, 0), n - 1)
        return _readonly(z[idx])


type StiefelInput = Stiefel | ArrayLike
type AffineTuple = tuple[ArrayLike, ArrayLike, ArrayLike]
type AffineInput = Affine | AffineTuple | Sequence[ArrayLike]
