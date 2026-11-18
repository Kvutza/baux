"""Shared-history Hedge portfolio (`portfolio`, `PortfolioState`; `[HBd11]`)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike

from ._porttell import ImportFn, score_prequential, share_peers, update_hedge
from ._seed import DeviceLike, SeedLike
from .bo import AskBatch, _obs
from .config.optimizer import OptimizerConfig
from .pytree import PyTreeSpec
from .state import OptimizerState, _foldseed, _readonly, _resolveseed
from .transforms import Transform

if TYPE_CHECKING:
    from .baux_rust import Key as RustKey


class _InitArmFn(Protocol):
    def __call__(
        self,
        domain: object,
        config: OptimizerConfig,
        *,
        seed: int,
        low: object,
        high: object,
        device: DeviceLike,
    ) -> OptimizerState: ...


type AskArmFn = Callable[[OptimizerState, int], tuple[OptimizerState, AskBatch]]
type CoerceFn = Callable[[OptimizerState, object], np.ndarray]


@dataclass(frozen=True)
class PortfolioSpec:
    """Immutable spec for heterogeneous optimizer policies sharing observations."""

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
    """Combine pipeline policies into a shared-history Hedge portfolio (`[HBd11]`)."""
    if not pipes:
        raise ValueError("portfolio requires at least one Transform or OptimizerConfig")
    resolved = tuple(p() if isinstance(p, Transform) else p for p in pipes)
    return PortfolioSpec(
        configs=resolved,
        exploration=float(exploration),
        share_data=bool(share_data),
    )


@dataclass(frozen=True)
class PortfolioState:
    """Immutable, forkable value token coordinating `OptimizerState` arms via Hedge."""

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
    spec: PyTreeSpec | None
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
        """Return a deterministic 64-character hex digest across all policy arms."""
        h = hashlib.blake2b(digest_size=32)
        h.update(
            f"{self.seed}:{self.epoch}:{self.counts}:{self.gains}:{self.mse_totals}:{self.chosen_arm}:".encode()
        )
        for arm in self.arms:
            h.update(bytes.fromhex(arm.digest()))
        return h.hexdigest()

    @property
    def key(self) -> RustKey:
        """Derive a deterministic PRNG key from this portfolio digest."""
        from . import _rust

        return _rust.Key.from_bytes(bytes.fromhex(self.digest()))

    def fork(
        self, key: SeedLike | None = None, *, seed: SeedLike | None = None
    ) -> PortfolioState:
        """Return an independent fork sharing sealed `ImLog` slabs across all arms."""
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
    """Compute anytime Hedge / EXP3 weights (`[HBd11]`, Hoffman et al., UAI 2011)."""
    k = len(state.arms)
    if k == 1:
        return np.ones(1, dtype=float)
    t = max(sum(state.counts), 1)
    if state.exploration <= 0.0:
        best = int(np.argmax(state.gains))
        out = np.zeros(k, dtype=float)
        out[best] = 1.0
        return out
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
    """Return the surrogate arm with lowest prequential MSE (or top Hedge weight)."""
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
    init_fn: _InitArmFn,
    domain: object,
    pspec: PortfolioSpec,
    *,
    key: SeedLike | None = None,
    seed: SeedLike | None = None,
    low: object = -1.0,
    high: object = 1.0,
    device: DeviceLike = "cpu",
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
    ask_fn: AskArmFn,
    state: PortfolioState,
    num_arms: int = 1,
) -> tuple[PortfolioState, AskBatch]:
    """Nominate batches from every arm and pick the active proposal via Hedge.

    Follows `[HBd11]` Algorithm 1.
    """
    q = int(num_arms)
    if q <= 0:
        raise ValueError(f"num_arms must be > 0, got {q}")
    chosen = _pickarm(state)
    arms_list = list(state.arms)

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
    tell_fn: ImportFn,
    import_fn: ImportFn,
    coerced_fn: CoerceFn,
    state: PortfolioState,
    x: object,
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
    return_mu: bool = True,
) -> tuple[PortfolioState, np.ndarray]:
    """Ingest `(x, y)`, share slabs in `O(1)`, and update Hedge gains (`[HBd11]`)."""
    y_in = np.asarray(y, dtype=float)
    yvar_in = None if y_var is None else _readonly(y_var)
    obs_x, obs_y, obs_yvar = _obs(
        coerced_fn(state.arms[0], x), _readonly(y_in), yvar_in, state.dim
    )
    if obs_y.shape[0] == 0:
        return state, _readonly(y_in)

    arms_list = list(state.arms)
    counts_list = list(state.counts)
    gains_list = list(state.gains)
    mse_list = list(state.mse_totals)
    chosen = state.chosen_arm if state.nominations else 0
    obs_x_ro = _readonly(obs_x)
    if state.nominations:
        score_prequential(arms_list, mse_list, obs_x_ro, obs_y)
        counts_list[chosen] += 1
    arms_list[chosen], _ = tell_fn(
        arms_list[chosen], obs_x, obs_y, y_var=obs_yvar, return_mu=False
    )
    if state.share_data:
        share_peers(arms_list, chosen, (obs_x, obs_y, obs_yvar), import_fn)
    if state.nominations and len(state.nominations) == len(arms_list):
        update_hedge(arms_list, state.nominations, mse_list, gains_list)

    next_state = replace(
        state,
        arms=tuple(arms_list),
        counts=tuple(counts_list),
        gains=tuple(gains_list),
        mse_totals=tuple(mse_list),
        nominations=(),
        epoch=state.epoch + 1,
    )
    return next_state, _tellmu(next_state, obs_x_ro, y_in, return_mu)


def _tellmu(
    state: PortfolioState,
    obs_x: np.ndarray,
    y_in: np.ndarray,
    return_mu: bool,
) -> np.ndarray:
    lead = _leadarm(state)
    if not return_mu or not lead._opt.has_surrogate():
        return _readonly(y_in)
    mu = np.asarray(lead._opt.posterior_mu(obs_x), dtype=float)
    if y_in.ndim == 1 and mu.ndim == 2 and mu.shape[1] == 1:
        mu = mu.reshape(-1)
    return _readonly(mu)


def portfolio_mu(coerced_fn: CoerceFn, state: PortfolioState, x: object) -> np.ndarray:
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
