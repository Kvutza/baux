"""Functional shared-history multi-policy portfolio combinator (`portfolio`, `PortfolioState`)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .bo import AskBatch, AskId, _obs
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
    """Combine multiple pipeline policies into a shared-history UCB1 functional portfolio."""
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
    """Immutable, forkable value token coordinating multiple `OptimizerState` policy arms."""

    dim: int
    bounds: np.ndarray
    arms: tuple[OptimizerState, ...]
    counts: tuple[int, ...]
    gains: tuple[float, ...]
    arm_slices: tuple[tuple[int, int, int], ...]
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
        h.update(f"{self.seed}:{self.epoch}:{self.counts}:{self.gains}:".encode())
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


def _ucborder(state: PortfolioState) -> list[int]:
    n_arms = len(state.arms)
    unvisited = [i for i in range(n_arms) if state.counts[i] == 0]
    if unvisited:
        visited = [i for i in range(n_arms) if state.counts[i] > 0]
        return unvisited + visited
    total = sum(state.counts)
    log_t = math.log(max(total, 1) + 1.0)
    scored = []
    for i in range(n_arms):
        c = state.counts[i]
        mean_gain = state.gains[i] / c
        bonus = state.exploration * math.sqrt(2.0 * log_t / c)
        scored.append((mean_gain + bonus, -i, i))
    scored.sort(reverse=True)
    return [item[2] for item in scored]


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
        arm_slices=(),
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
    """Propose `num_arms` points using UCB1 meta-allocation across portfolio arms."""
    q = int(num_arms)
    if q <= 0:
        raise ValueError(f"num_arms must be > 0, got {q}")
    order = _ucborder(state)
    arms_list = list(state.arms)

    if q < 8 or len(order) == 1 or any(c == 0 for c in state.counts):
        chosen = order[0]
        next_arm, batch = ask_fn(arms_list[chosen], q)
        arms_list[chosen] = next_arm
        slices = ((chosen, 0, len(batch.points)),)
        next_state = replace(
            state,
            arms=tuple(arms_list),
            arm_slices=slices,
            epoch=state.epoch + 1,
        )
        return next_state, batch

    # Split multi-arm batch across top-2 UCB1 policy arms for simultaneous hedging.
    top_a, top_b = order[0], order[1]
    q_a = (q + 1) // 2
    q_b = q - q_a
    arm_a, batch_a = ask_fn(arms_list[top_a], q_a)
    arm_b, batch_b = ask_fn(arms_list[top_b], q_b)
    arms_list[top_a] = arm_a
    arms_list[top_b] = arm_b
    pts = _readonly(np.vstack([batch_a.points, batch_b.points]))
    base_id = (state.epoch + 1) << 32
    ids = tuple(AskId(base_id + i) for i in range(pts.shape[0]))
    slices = ((top_a, 0, q_a), (top_b, q_a, q))
    merged = AskBatch(
        ids=ids,
        points=pts,
        spec=state.spec,
        weights=batch_a.weights,
    )
    next_state = replace(
        state,
        arms=tuple(arms_list),
        arm_slices=slices,
        epoch=state.epoch + 1,
    )
    return next_state, merged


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
    """Ingest `(x, y)` into the proposing arm(s) and share observations zero-copy across peers."""
    first = state.arms[0]
    x_arr = coerced_fn(first, x)
    y_in = np.asarray(y, dtype=float)
    yvar_in = None if y_var is None else _readonly(y_var)
    obs = _obs(x_arr, _readonly(y_in), yvar_in, state.dim)
    if obs.y.shape[0] == 0:
        return state, _readonly(y_in)

    slices = state.arm_slices
    if not slices or slices[-1][2] != obs.x.shape[0]:
        slices = ((0, 0, obs.x.shape[0]),)

    prev_best = state.best_y
    y_col = obs.y[:, 0]
    y_spread = float(np.std(y_col)) if y_col.size > 1 else 1.0
    if not math.isfinite(y_spread) or y_spread < 1e-6:
        y_spread = 1.0

    arms_list = list(state.arms)
    counts_list = list(state.counts)
    gains_list = list(state.gains)
    active_indices = {idx for idx, _, _ in slices}

    # 1. Update each proposing arm on its own slice (preserving local TR controller credit),
    # and import any sibling slice from the same round if split across 2 arms.
    donor_idx = slices[0][0]
    for idx, lo, hi in slices:
        sub_x = obs.x[lo:hi]
        sub_y = obs.y[lo:hi]
        sub_yv = None if obs.yvar is None else obs.yvar[lo:hi]
        updated, _ = tell_fn(
            arms_list[idx], sub_x, sub_y, y_var=sub_yv, return_mu=False
        )
        if state.share_data and (lo > 0 or hi < obs.x.shape[0]):
            other_x = np.vstack([obs.x[:lo], obs.x[hi:]])
            other_y = np.vstack([obs.y[:lo], obs.y[hi:]])
            other_yv = (
                None if obs.yvar is None else np.vstack([obs.yvar[:lo], obs.yvar[hi:]])
            )
            updated, _ = import_fn(
                updated, other_x, other_y, y_var=other_yv, return_mu=False
            )
        arms_list[idx] = updated
        counts_list[idx] += 1
        slice_max = float(np.max(sub_y[:, 0]))
        gain = (
            0.5 if prev_best is None else max(0.0, (slice_max - prev_best) / y_spread)
        )
        gains_list[idx] += min(gain, 5.0)

    # 2. Share full history zero-copy (`adopt_posterior`) with compatible ENN peers,
    # or via `import_observations` for heterogeneous-geometry peers!
    donor = arms_list[donor_idx]
    if state.share_data:
        for j, peer in enumerate(arms_list):
            if j in active_indices:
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

    next_state = replace(
        state,
        arms=tuple(arms_list),
        counts=tuple(counts_list),
        gains=tuple(gains_list),
        arm_slices=(),
        epoch=state.epoch + 1,
    )
    if not return_mu or not donor._opt.has_surrogate():
        return next_state, _readonly(y_in)
    mu = np.asarray(donor._opt.posterior_mu(_readonly(obs.x)), dtype=float)
    if y_in.ndim == 1 and mu.ndim == 2 and mu.shape[1] == 1:
        mu = mu.reshape(-1)
    return next_state, _readonly(mu)


def portfolio_mu(coerced_fn: Any, state: PortfolioState, x: Any) -> np.ndarray:
    """Query posterior means from the leading fitted arm in `state`."""
    lead = state.arms[_ucborder(state)[0]]
    if not lead._opt.has_surrogate():
        for arm in state.arms:
            if arm._opt.has_surrogate():
                lead = arm
                break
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
