"""Immutable, forkable `OptimizerState` backed by a persistent Rust optimizer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ._seed import DeviceLike, SeedLike, _foldseed, _normdev, _readonly, _resolveseed
from .bo import Telemetry, _plan
from .config.encode import encode
from .config.optimizer import OptimizerConfig
from .pytree import PyTreeSpec, pytree_bounds
from .region import RegionalSearchPolicy
from .surrogate import ENNSurrogate, ExternalSurrogate, GaussianProcess

if TYPE_CHECKING:
    from .bx import BayesOptimizer as RustOptimizer
    from .bx import Key as RustKey

    class FbtState(Protocol):
        def digest(self) -> str: ...


def _callprovider(provider: Callable[[], object], slot: int, gen: int) -> object:
    del slot, gen
    return provider()


def _makeinner(
    bounds: np.ndarray,
    config: OptimizerConfig,
    seed: int,
    device: DeviceLike = "cpu",
) -> RustOptimizer:
    from . import _rust

    dev = _normdev(device)
    if dev != "cpu" and isinstance(
        config.surrogate, (GaussianProcess, ExternalSurrogate)
    ):
        resolved = _rust.Device("auto").kind if dev == "auto" and _rust.Device else dev
        if resolved != "cpu":
            raise ValueError(
                "Python GP / custom surrogate callbacks require device='cpu', "
                f"got {resolved!r}"
            )
    plan = _plan(config)
    n = 10 if config.init.num_init is None else int(config.init.num_init)
    regions = (
        config.trust_region.count
        if isinstance(config.trust_region, RegionalSearchPolicy)
        else 1
    )
    provider: Callable[[], object] | None = None
    if isinstance(config.trust_region, RegionalSearchPolicy):
        if isinstance(config.surrogate, ExternalSurrogate):
            provider = config.surrogate.factory
        elif isinstance(config.surrogate, GaussianProcess):
            from ._gp import Surrogate as _GpSurrogate

            provider = _GpSurrogate
    gp_factory = partial(_callprovider, provider) if provider is not None else None
    return _rust.create_optimizer(
        bounds,
        plan.kind,
        plan.k,
        n,
        regions,
        seed,
        cfg=encode(config),
        gp=plan.gp,
        gp_factory=gp_factory,
        fit_steps=plan.fit_steps,
        device=dev,
    )


@dataclass(frozen=True)
class OptimizerState:
    """Immutable, forkable value token holding the full state of a baux optimizer."""

    dim: int
    bounds: np.ndarray
    config: OptimizerConfig
    seed: int
    epoch: int
    spec: PyTreeSpec | None
    identified: bool
    num_observations: int
    num_regions: int
    tr_length: float
    init_progress: tuple[int, int] | None
    pending_ids: tuple[int, ...] | None
    ingestion_failure: str | None
    telemetry: Telemetry
    _opt: RustOptimizer
    device: str = "cpu"

    @property
    def x_obs(self) -> np.ndarray:
        """Read-only `(n, dim)` matrix of observed parameter vectors."""
        x = self._opt.x_obs()
        return _readonly(np.empty((0, self.dim)) if x is None else x)

    @property
    def y_obs(self) -> np.ndarray:
        """Read-only `(n, m)` matrix of observed objective values."""
        y = self._opt.y_obs()
        return _readonly(np.empty((0, 1)) if y is None else y)

    @property
    def lengthscales(self) -> np.ndarray | None:
        """Read-only per-dimension surrogate lengthscales, if supported."""
        ls = self._opt.lengthscales()
        return None if ls is None else _readonly(ls).reshape(-1)

    @property
    def metric_weights(self) -> np.ndarray | None:
        """Read-only inverse lengthscale weights used for metric-aware decoding."""
        ls = self.lengthscales
        return None if ls is None else _readonly(1.0 / np.maximum(ls, 1e-12))

    @property
    def best_x(self) -> np.ndarray | None:
        """Read-only best observed parameter vector, or `None` when empty."""
        inc = self._opt.incumbent_x()
        return None if inc is None else _readonly(inc)

    @property
    def best_params(self) -> object:
        """Best observed parameters decoded through `spec`, or `best_x` if unspec'd."""
        inc = self.best_x
        if inc is None or self.spec is None:
            return inc
        return self.spec.unflatten(inc.reshape(-1), weights=self.metric_weights)

    @property
    def best_y(self) -> float | None:
        """Best observed primary objective value, or `None` if empty."""
        y = self.y_obs
        if y.size > 0:
            return float(np.max(y[:, 0]))
        val = self._opt.best_y()
        return None if val is None else float(val)

    def digest(self) -> str:
        """Return the 64-character hexadecimal BLAKE3 state digest."""
        return str(
            self._opt.digest_host(
                int(self.seed), int(self.epoch), bool(self.identified)
            )
        )

    @property
    def key(self) -> RustKey:
        """Deterministic PRNG `Key` derived from this state's BLAKE3 digest."""
        from . import _rust

        return _rust.Key.from_bytes(bytes.fromhex(self.digest()))

    def fork(
        self, key: SeedLike | None = None, *, seed: SeedLike | None = None
    ) -> OptimizerState:
        """Return an independent state copy with an optional new `key` or `seed`."""
        src = key if key is not None else seed
        new_seed = self.seed if src is None else _resolveseed(src)
        return replace(self, seed=new_seed, _opt=self._opt.fork())

    def shares_slabs(self, other: OptimizerState) -> bool:
        """Return whether `self` and `other` share all sealed `ImLog` slabs."""
        return bool(self._opt.shares_slabs(other._opt))

    def freeze(self) -> bytes:
        """Serialize this state into a portable binary checkpoint."""
        return freeze(self)

    def thaw(self, data: bytes) -> OptimizerState:
        """Restore an `OptimizerState` from bytes using this state as a template."""
        return thaw(self, data)


def _snapshot(prev: OptimizerState, inner: RustOptimizer) -> OptimizerState:
    t = inner.telemetry()
    telem = Telemetry(
        dt_fit=t.dt_fit,
        dt_gen=t.dt_gen,
        dt_sel=t.dt_sel,
        dt_tell=t.dt_tell,
        num_candidates=int(t.num_candidates),
    )
    raw_pending = inner.pending_ids()
    pending = None if not raw_pending else tuple(int(i) for i in raw_pending)
    return OptimizerState(
        dim=prev.dim,
        bounds=prev.bounds,
        config=prev.config,
        seed=prev.seed,
        epoch=prev.epoch + 1,
        spec=prev.spec,
        identified=prev.identified,
        num_observations=int(inner.num_observations()),
        num_regions=int(inner.num_regions()),
        tr_length=float(inner.tr_length()),
        init_progress=inner.init_progress(),
        pending_ids=pending,
        ingestion_failure=inner.ingestion_failure,
        telemetry=telem,
        _opt=inner,
        device=prev.device,
    )


def digest(state: OptimizerState | FbtState) -> str:
    """Return the 64-character lowercase hexadecimal BLAKE3 digest of `state`."""
    return state.digest()


def freeze(state: OptimizerState) -> bytes:
    """Serialize `state` into a portable binary checkpoint."""
    if not isinstance(state, OptimizerState):
        raise TypeError(f"freeze expects OptimizerState, got {type(state).__name__}")
    return bytes(
        state._opt.freeze_host(
            int(state.seed), int(state.epoch), bool(state.identified), []
        )
    )


def thaw(state: OptimizerState, data: bytes) -> OptimizerState:
    """Restore an `OptimizerState` from a binary checkpoint without mutating `state`."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("checkpoint data must be a bytes-like object")
    raw = bytes(data)
    if len(raw) == 0:
        raise ValueError("checkpoint data is empty")
    next_opt, (seed, epoch, identified, _) = state._opt.thaw_host(
        raw,
        default_seed=int(state.seed),
        default_epoch=int(state.epoch),
        default_identified=bool(state.identified),
    )
    if bool(identified) != bool(state.identified):
        raise ValueError("frozen state regional mode does not match template state")
    return _thawstate(state, next_opt, int(seed), int(epoch), bool(identified))


def _thawstate(
    state: OptimizerState,
    next_opt: RustOptimizer,
    seed: int,
    epoch: int,
    identified: bool,
) -> OptimizerState:
    t = next_opt.telemetry()
    telem = Telemetry(
        dt_fit=t.dt_fit,
        dt_gen=t.dt_gen,
        dt_sel=t.dt_sel,
        dt_tell=t.dt_tell,
        num_candidates=int(t.num_candidates),
    )
    raw_pending = next_opt.pending_ids()
    pending = None if not raw_pending else tuple(int(i) for i in raw_pending)
    return OptimizerState(
        dim=state.dim,
        bounds=state.bounds,
        config=state.config,
        seed=seed,
        epoch=epoch,
        spec=state.spec,
        identified=identified,
        num_observations=int(next_opt.num_observations()),
        num_regions=int(next_opt.num_regions()),
        tr_length=float(next_opt.tr_length()),
        init_progress=next_opt.init_progress(),
        pending_ids=pending,
        ingestion_failure=next_opt.ingestion_failure,
        telemetry=telem,
        _opt=next_opt,
        device=state.device,
    )


def _checkbounds(bounds: np.ndarray) -> np.ndarray:
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError(f"bounds must have shape (d, 2), got {bounds.shape}")
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("bounds must be finite and strictly increasing")
    return bounds


def _parsedomain(
    domain: object, low: object, high: object
) -> tuple[PyTreeSpec | None, np.ndarray]:
    if isinstance(domain, PyTreeSpec):
        return domain, _checkbounds(domain.bounds)
    if isinstance(domain, np.ndarray) or (
        isinstance(domain, (list, tuple))
        and len(domain) > 0
        and isinstance(domain[0], (list, tuple, np.ndarray))
        and len(domain[0]) == 2
        and not isinstance(domain[0], dict)
    ):
        return None, _checkbounds(_readonly(domain))
    spec = pytree_bounds(domain, low=low, high=high)
    return spec, _checkbounds(spec.bounds)


def _applytied(cfg: OptimizerConfig, spec: PyTreeSpec | None) -> OptimizerConfig:
    if spec is None or not spec.tied_dims:
        return cfg
    if cfg.candidates.tied_dims is None:
        cfg = replace(cfg, candidates=replace(cfg.candidates, tied_dims=spec.tied_dims))
    if isinstance(cfg.surrogate, ENNSurrogate) and cfg.surrogate.tied_dims is None:
        cfg = replace(cfg, surrogate=replace(cfg.surrogate, tied_dims=spec.tied_dims))
    return cfg


def _seedbytes(
    spec: PyTreeSpec | None, bounds: np.ndarray, cfg: OptimizerConfig
) -> bytes:
    prefix = (
        spec.key.seed().to_bytes(8, "little")
        if spec is not None
        else np.ascontiguousarray(bounds, dtype=float).tobytes()
    )
    return prefix + repr(cfg).encode("utf-8")


def _buildstate(
    bounds: np.ndarray,
    cfg: OptimizerConfig,
    base_seed: int,
    dev: str,
    spec: PyTreeSpec | None,
) -> OptimizerState:
    inner = _makeinner(bounds, cfg, base_seed, device=dev)
    t = inner.telemetry()
    raw_pending = inner.pending_ids()
    return OptimizerState(
        dim=int(bounds.shape[0]),
        bounds=bounds,
        config=cfg,
        seed=base_seed,
        epoch=0,
        spec=spec,
        identified=isinstance(cfg.trust_region, RegionalSearchPolicy),
        num_observations=int(inner.num_observations()),
        num_regions=int(inner.num_regions()),
        tr_length=float(inner.tr_length()),
        init_progress=inner.init_progress(),
        pending_ids=None if not raw_pending else tuple(int(i) for i in raw_pending),
        ingestion_failure=inner.ingestion_failure,
        telemetry=Telemetry(
            t.dt_fit, t.dt_sel, t.dt_gen, t.dt_tell, int(t.num_candidates)
        ),
        _opt=inner,
        device=str(inner.device()),
    )


__all__ = [
    "OptimizerState",
    "_buildstate",
    "_foldseed",
    "_makeinner",
    "_normdev",
    "_readonly",
    "_resolveseed",
    "_snapshot",
    "digest",
    "freeze",
    "thaw",
]
