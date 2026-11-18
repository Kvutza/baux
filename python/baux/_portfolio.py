"""Functional shared-history Hedge portfolio (`portfolio`, `PortfolioState`; Hoffman et al., UAI 2011)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .bo import AskBatch, _obs
from .state import OptimizerState, _foldseed, _readonly, _resolveseed, _snapshot
from .transforms import Transform
from .turbo.config.optimizer import OptimizerConfig
from .turbo.config.surrogate import ENNSurrogate


@dataclass(frozen=True)
class PortfolioSpec:
    """Immutable specification of heterogeneous optimizer policies racing over shared observations."""

    configs: tuple[OptimizerConfig, ...]
    exploration: float = 1.0
    share_data: bool = True

    def __post_init__(self) -> None:
        if len(self.configs) < 1:
            raise ValueError("portfolio requires at least one policy configuration")
        if self.exploration < 0.0 or not math.isfinite(self.exploration):
            raise ValueError(
                f"exploration must be finite and >= 0, got {self.exploration}"
            )


def portfolio(
    *pipes: Transform | OptimizerConfig,
    exploration: float = 1.0,
    share_data: bool = True,
) -> PortfolioSpec:
    """Combine multiple pipeline policies into a shared-history Hedge portfolio (`[HBd11]`)."""
    if not pipes:
        raise ValueError("portfolio requires at least one Transform or OptimizerConfig")
    resolved = tuple(p() if isinstance(p, Transform) else p for p in pipes)
    return PortfolioSpec(
        configs=resolved,
        exploration=float(exploration),
        share_data=bool(share_data),
    )


def _samesurr(a: OptimizerConfig, b: OptimizerConfig) -> bool:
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
        and sa.stiefel is None
        and sb.stiefel is None
        and sa.affine is None
        and sb.affine is None
    )


@dataclass(frozen=True)
class PortfolioState:
    """Immutable, forkable value token coordinating multiple `OptimizerState` policy arms via Hedge."""

    dim: int
    bounds: np.ndarray
    arms: tuple[OptimizerState, ...]
    counts: tuple[int, ...]
    gains: tuple[float, ...]
    mse_totals: tuple[float, ...]
    nominations: tuple[np.ndarray, ...]
    chosen_arm: int
    exploration: float
    share_data: bool
    seed: int
    epoch: int
    spec: Any
    device: str = "cpu"

    @property
    def num_observations(self) -> int:
        """Maximum observation count across policy arms."""
        return max((a.num_observations for a in self.arms), default=0)

    @property
    def best_y(self) -> float | None:
        """Best scalar objective value observed across all policy arms."""
        vals = [a.best_y for a in self.arms if a.best_y is not None]
        return max(vals) if vals else None

    @property
    def best_x(self) -> np.ndarray | None:
        """Best observed input vector across all policy arms."""
        best_val: float | None = None
        best_pt: np.ndarray | None = None
        for arm in self.arms:
            y = arm.best_y
            if y is not None and (best_val is None or y > best_val):
                best_val = y
                best_pt = arm.best_x
        return best_pt

    @property
    def incumbent_x(self) -> np.ndarray | None:
        """Alias for `best_x`."""
        return self.best_x

    def digest(self) -> str:
        """Return a deterministic 64-character hexadecimal digest across all policy arms."""
        h = hashlib.blake2b(digest_size=32)
        h.update(
            f"{self.seed}:{self.epoch}:{self.counts}:{self.gains}:{self.mse_totals}:{self.chosen_arm}:".encode()
        )
        for arm in self.arms:
            h.update(bytes.fromhex(arm.digest()))
        return h.hexdigest()

    @property
    def key(self) -> Any:
        """Derive a deterministic PRNG key from this portfolio digest."""
        from . import _rust

        return _rust.Key.from_bytes(bytes.fromhex(self.digest()))

    def fork(self, key: Any = None, *, seed: Any = None) -> PortfolioState:
        """Return an independent structural fork sharing sealed `ImLog` slabs across all arms."""
        src = key if key is not None else seed
        new_seed = self.seed if src is None else _resolveseed(src)
        forked_arms = tuple(
            arm.fork(seed=_foldseed(new_seed, idx + 1))
            for idx, arm in enumerate(self.arms)
        )
        return replace(self, seed=new_seed, arms=forked_arms)

    def shares_slabs(
        self, other: PortfolioState | OptimizerState | None = None
    ) -> bool:
        """Return whether policy arms share sealed `ImLog` observation slabs."""
        if other is None:
            if len(self.arms) < 2:
                return True
            return all(self.arms[0].shares_slabs(a) for a in self.arms[1:])
        if isinstance(other, OptimizerState):
            return any(a.shares_slabs(other) for a in self.arms)
        return all(
            a.shares_slabs(b) for a, b in zip(self.arms, other.arms, strict=False)
        )


def _hedgewts(state: PortfolioState) -> np.ndarray:
    """Compute anytime Hedge / EXP3 selection probabilities (`[HBd11]`, Hoffman et al., UAI 2011)."""
    k = len(state.arms)
    if k == 1:
        return np.ones(1, dtype=float)
    t = max(sum(state.counts), 1)
    if state.exploration <= 0.0:
        best = int(np.argmax(state.gains))
        out = np.zeros(k, dtype=float)
        out[best] = 1.0
        return out
    # Minimax anytime Hedge learning rate for [0, 1]-normalized counterfactual gains:
    # eta_t = (1 / exploration) * sqrt(8 ln(K) / t), mixed with vanishing exploration floor gamma_t.
    eta = (1.0 / max(state.exploration, 0.1)) * math.sqrt(
        8.0 * math.log(float(k)) / float(t)
    )
    g = np.asarray(state.gains, dtype=float)
    logits = eta * (g - float(np.max(g)))
    weights = np.exp(np.clip(logits, -60.0, 0.0))
    probs = weights / float(np.sum(weights))
    gamma = min(0.25, 0.35 * state.exploration / math.sqrt(float(t + k)))
    return (1.0 - gamma) * probs + (gamma / float(k))


def _pickarm(state: PortfolioState) -> int:
    probs = _hedgewts(state)
    if len(probs) == 1:
        return 0
    step_seed = _foldseed(state.seed, state.epoch + 1)
    u = float((step_seed >> 11) & ((1 << 53) - 1)) / float(1 << 53)
    cdf = 0.0
    for idx, p in enumerate(probs):
        cdf += float(p)
        if u <= cdf:
            return idx
    return len(probs) - 1


def _leadarm(state: PortfolioState) -> OptimizerState:
    """Return the surrogate arm with the lowest cumulative prequential MSE (or highest Hedge weight)."""
    fitted = [
        i
        for i, a in enumerate(state.arms)
        if a.num_observations > 0 and a._opt.has_surrogate()
    ]
    if not fitted:
        return state.arms[0]
    if any(state.mse_totals[i] > 0.0 for i in fitted):
        best_i = min(fitted, key=lambda i: (state.mse_totals[i], -state.gains[i], i))
        return state.arms[best_i]
    best_i = max(fitted, key=lambda i: (state.gains[i], -i))
    return state.arms[best_i]


def portfolio_init(
    init_fn: Any,
    domain: Any,
    pspec: PortfolioSpec,
    *,
    key: Any = None,
    seed: Any = None,
    low: Any = -1.0,
    high: Any = 1.0,
    device: str = "cpu",
) -> PortfolioState:
    """Initialize a `PortfolioState` from `domain` and `pspec`."""
    default_bytes = repr(pspec).encode("utf-8")
    base_seed = _resolveseed(seed, key, default_bytes)
    arms = tuple(
        init_fn(
            domain,
            cfg,
            seed=_foldseed(base_seed, idx + 1),
            low=low,
            high=high,
            device=device,
        )
        for idx, cfg in enumerate(pspec.configs)
    )
    first = arms[0]
    n_arms = len(arms)
    return PortfolioState(
        dim=first.dim,
        bounds=first.bounds,
        arms=arms,
        counts=(0,) * n_arms,
        gains=(0.0,) * n_arms,
        mse_totals=(0.0,) * n_arms,
        nominations=(),
        chosen_arm=0,
        exploration=pspec.exploration,
        share_data=pspec.share_data,
        seed=base_seed,
        epoch=0,
        spec=first.spec,
        device=first.device,
    )


def portfolio_ask(
    ask_fn: Any,
    state: PortfolioState,
    num_arms: int = 1,
) -> tuple[PortfolioState, AskBatch]:
    """Nominate batches from every policy arm and sample the active proposal via Hedge (`[HBd11]`)."""
    q = int(num_arms)
    if q <= 0:
        raise ValueError(f"num_arms must be > 0, got {q}")
    chosen = _pickarm(state)
    arms_list = list(state.arms)

    # Every arm nominates its preferred batch `X_t^j` so `tell` can compute full-information
    # counterfactual posterior-mean rewards `mu_t(X_t^j)` (`[HBd11]`, Algorithm 1); only the
    # chosen arm commits its pending proposal transition.
    noms: list[np.ndarray] = []
    chosen_batch: AskBatch | None = None
    for j, arm in enumerate(arms_list):
        next_arm, batch = ask_fn(arm, q)
        noms.append(_readonly(batch.points))
        if j == chosen:
            arms_list[j] = next_arm
            chosen_batch = batch

    assert chosen_batch is not None
    next_state = replace(
        state,
        arms=tuple(arms_list),
        nominations=tuple(noms),
        chosen_arm=chosen,
        epoch=state.epoch + 1,
    )
    return next_state, chosen_batch


def portfolio_tell(
    tell_fn: Any,
    import_fn: Any,
    coerced_fn: Any,
    state: PortfolioState,
    x: Any,
    y: Any,
    *,
    y_var: Any = None,
    return_mu: bool = True,
) -> tuple[PortfolioState, np.ndarray]:
    """Ingest `(x, y)`, share slabs in `O(1)`, and update full-information Hedge gains (`[HBd11]`)."""
    first = state.arms[0]
    x_arr = coerced_fn(first, x)
    y_in = np.asarray(y, dtype=float)
    yvar_in = None if y_var is None else _readonly(y_var)
    obs = _obs(x_arr, _readonly(y_in), yvar_in, state.dim)
    if obs.y.shape[0] == 0:
        return state, _readonly(y_in)

    arms_list = list(state.arms)
    counts_list = list(state.counts)
    gains_list = list(state.gains)
    mse_list = list(state.mse_totals)
    chosen = state.chosen_arm if state.nominations else 0

    # 1. Prequential validation BEFORE ingesting `(obs.x, obs.y)`: track out-of-sample predictive
    # error across distinct surrogate geometries so counterfactual Hedge uses the best-calibrated model.
    obs_x_ro = _readonly(obs.x)
    y_true = obs.y[:, 0]
    if state.nominations:
        rep_mse: dict[int, float] = {}
        for j, arm in enumerate(arms_list):
            if arm.num_observations == 0 or not arm._opt.has_surrogate():
                continue
            rep = next(
                (r for r in rep_mse if _samesurr(arms_list[r].config, arm.config)),
                None,
            )
            if rep is not None:
                mse_list[j] += rep_mse[rep]
                continue
            pred_before = np.asarray(
                arm._opt.posterior_mu(obs_x_ro), dtype=float
            ).reshape(-1)
            if pred_before.shape[0] == y_true.shape[0] and np.all(
                np.isfinite(pred_before)
            ):
                err = float(np.mean((pred_before - y_true) ** 2))
                rep_mse[j] = err
                mse_list[j] += err

    # 2. Update the chosen arm (`tell`) and share observations zero-copy (`adopt_posterior`) across
    # compatible ENN peers (or via `import_observations` for heterogeneous-geometry peers).
    updated_chosen, _ = tell_fn(
        arms_list[chosen], obs.x, obs.y, y_var=obs.yvar, return_mu=False
    )
    arms_list[chosen] = updated_chosen
    if state.nominations:
        counts_list[chosen] += 1

    donor = arms_list[chosen]
    if state.share_data:
        for j, peer in enumerate(arms_list):
            if j == chosen:
                continue
            if (
                obs.yvar is None
                and not peer.identified
                and not donor.identified
                and hasattr(peer._opt, "adopt_posterior")
                and _samesurr(donor.config, peer.config)
            ):
                adopted = peer._opt.adopt_posterior(donor._opt)
                arms_list[j] = _snapshot(peer, adopted)
            else:
                arms_list[j], _ = import_fn(
                    peer, obs.x, obs.y, y_var=obs.yvar, return_mu=False
                )

    # 3. Full-information counterfactual Hedge update (`[HBd11]`, Eq. 4): score EVERY arm's
    # nominated batch `X_t^j` under the updated posterior mean `mu_t` of the best-calibrated
    # surrogate, range-normalized to `[0, 1]` for scale-free exponential weights.
    if state.nominations and len(state.nominations) == len(arms_list):
        judge_candidates = [
            i
            for i, a in enumerate(arms_list)
            if a.num_observations > 0 and a._opt.has_surrogate()
        ]
        if judge_candidates:
            judge_idx = min(judge_candidates, key=lambda i: (mse_list[i], i))
            judge = arms_list[judge_idx]
            stacked = _readonly(np.vstack(state.nominations))
            mu_all = np.asarray(judge._opt.posterior_mu(stacked), dtype=float).reshape(
                -1
            )
            raw_rewards: list[float] = []
            cursor = 0
            for nom in state.nominations:
                m = nom.shape[0]
                seg_mu = mu_all[cursor : cursor + m]
                cursor += m
                raw_rewards.append(float(np.max(seg_mu)) if seg_mu.size > 0 else 0.0)
            r_min = min(raw_rewards)
            r_span = max(raw_rewards) - r_min
            if math.isfinite(r_span) and r_span > 1e-12:
                for j, rv in enumerate(raw_rewards):
                    gains_list[j] += (rv - r_min) / r_span

    next_state = replace(
        state,
        arms=tuple(arms_list),
        counts=tuple(counts_list),
        gains=tuple(gains_list),
        mse_totals=tuple(mse_list),
        nominations=(),
        epoch=state.epoch + 1,
    )
    if not return_mu:
        return next_state, _readonly(y_in)
    lead = _leadarm(next_state)
    if not lead._opt.has_surrogate():
        return next_state, _readonly(y_in)
    mu = np.asarray(lead._opt.posterior_mu(obs_x_ro), dtype=float)
    if y_in.ndim == 1 and mu.ndim == 2 and mu.shape[1] == 1:
        mu = mu.reshape(-1)
    return next_state, _readonly(mu)


def portfolio_mu(coerced_fn: Any, state: PortfolioState, x: Any) -> np.ndarray:
    """Query posterior means from the best-calibrated fitted arm in `state`."""
    lead = _leadarm(state)
    x_arr = coerced_fn(lead, x)
    return _readonly(lead._opt.posterior_mu(x_arr))


__all__ = [
    "PortfolioSpec",
    "PortfolioState",
    "portfolio",
    "portfolio_ask",
    "portfolio_init",
    "portfolio_mu",
    "portfolio_tell",
]
