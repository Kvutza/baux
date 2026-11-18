"""Prequential scoring, slab adoption, and Hedge updates for portfolio tell."""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from .config.optimizer import OptimizerConfig
from .enn.surrogate_config import ENNSurrogate
from .region import MorboTrustRegion
from .state import OptimizerState, _readonly, _snapshot


class ImportFn(Protocol):
    """Callback matching `baux.import_observations` / `baux.tell`."""

    def __call__(
        self,
        state: OptimizerState,
        x: object,
        y: ArrayLike,
        *,
        y_var: ArrayLike | None = None,
        return_mu: bool = True,
    ) -> tuple[OptimizerState, np.ndarray]: ...


def same_surrogate(a: OptimizerConfig, b: OptimizerConfig) -> bool:
    """Return whether two optimizer configs share an identical ENN geometry."""
    sa, sb = a.surrogate, b.surrogate
    if not (isinstance(sa, ENNSurrogate) and isinstance(sb, ENNSurrogate)):
        return False
    if sa.work_dir is not None or sb.work_dir is not None:
        return False
    if (sa.y_bounds is None) != (sb.y_bounds is None):
        return False
    if (
        sa.y_bounds is not None
        and sb.y_bounds is not None
        and not np.array_equal(sa.y_bounds, sb.y_bounds)
    ):
        return False
    return (
        sa.k == sb.k
        and sa.scale_x == sb.scale_x
        and sa.index_driver == sb.index_driver
        and sa.enn_storage == sb.enn_storage
        and sa.metric_learning == sb.metric_learning
        and sa.geometry == sb.geometry
        and sa.local_k == sb.local_k
        and sa.tied_dims == sb.tied_dims
        and sa.unscaled_dims == sb.unscaled_dims
        and sa.fit == sb.fit
        and sa.stiefel is None
        and sb.stiefel is None
        and sa.affine is None
        and sb.affine is None
        and sa.stiefel_rank == sb.stiefel_rank
        and sa.calibrate_alpha == sb.calibrate_alpha
    )


def score_prequential(
    arms: list[OptimizerState],
    mse_list: list[float],
    obs_x: np.ndarray,
    y_true: np.ndarray,
) -> None:
    """Accumulate prequential MSE across distinct surrogate geometries."""
    y2 = np.asarray(y_true, dtype=float)
    if y2.ndim == 1:
        y2 = y2.reshape(-1, 1)
    rep_mse: dict[int, float] = {}
    for j, arm in enumerate(arms):
        if arm.num_observations == 0 or not arm._opt.has_surrogate():
            continue
        rep = next(
            (r for r in rep_mse if same_surrogate(arms[r].config, arm.config)),
            None,
        )
        if rep is not None:
            mse_list[j] += rep_mse[rep]
            continue
        pred = np.asarray(arm._opt.posterior_mu(obs_x), dtype=float)
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        if pred.shape == y2.shape and np.all(np.isfinite(pred)):
            err = float(np.mean((pred - y2) ** 2))
            rep_mse[j] = err
            mse_list[j] += err


def share_peers(
    arms: list[OptimizerState],
    chosen: int,
    obs: tuple[np.ndarray, np.ndarray, np.ndarray | None],
    import_fn: ImportFn,
) -> None:
    """Propagate observations to peer arms via O(1) slab adoption or import."""
    obs_x, obs_y, obs_yvar = obs
    donor = arms[chosen]
    for j, peer in enumerate(arms):
        if j == chosen:
            continue
        can_adopt = (
            obs_yvar is None
            and peer.device == "cpu"
            and donor.device == "cpu"
            and not peer.identified
            and not donor.identified
            and not isinstance(peer.config.trust_region, MorboTrustRegion)
            and not isinstance(donor.config.trust_region, MorboTrustRegion)
            and same_surrogate(donor.config, peer.config)
        )
        if can_adopt:
            arms[j] = _snapshot(peer, peer._opt.adopt_posterior(donor._opt))
        else:
            arms[j], _ = import_fn(peer, obs_x, obs_y, y_var=obs_yvar, return_mu=False)


def update_hedge(
    arms: list[OptimizerState],
    nominations: tuple[np.ndarray, ...],
    mse_list: list[float],
    gains_list: list[float],
) -> None:
    """Score nominated batches under the best-calibrated surrogate (`[HBd11]`)."""
    judges = [
        i
        for i, a in enumerate(arms)
        if a.num_observations > 0 and a._opt.has_surrogate()
    ]
    if not judges:
        return
    judge = arms[min(judges, key=lambda i: (mse_list[i], i))]
    stacked = _readonly(np.vstack(nominations))
    mu_all = np.asarray(judge._opt.posterior_mu(stacked), dtype=float)
    if mu_all.ndim == 1:
        mu_all = mu_all.reshape(-1, 1)
    raw: list[float] = []
    cursor = 0
    for nom in nominations:
        m = nom.shape[0]
        seg = mu_all[cursor : cursor + m]
        cursor += m
        if seg.size > 0:
            scores = seg[:, 0] if seg.shape[1] == 1 else np.mean(seg, axis=1)
            raw.append(float(np.max(scores)))
        else:
            raw.append(0.0)
    if not all(math.isfinite(v) for v in raw):
        return
    r_min = min(raw)
    r_span = max(raw) - r_min
    if math.isfinite(r_span) and r_span > 1e-12:
        for j, rv in enumerate(raw):
            gains_list[j] += (rv - r_min) / r_span
