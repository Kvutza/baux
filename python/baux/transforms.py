"""Optax-style composable functional pipeline combinators for `OptimizerConfig`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial, reduce
from typing import Literal, Unpack

import baux.config.acquisition as _acq

from .config.candidates import CandidateSampler, RAASPDriver
from .config.initialization import HybridInit, InitConfig, LHDOnlyInit
from .config.optimizer import ENN_OPT_KEYS, EnnOpts, OptimizerConfig
from .experimental.region_types import SharingPolicy
from .region import (
    AllocationPolicy,
    MorboTrustRegion,
    NoTrustRegion,
    RegionalSearchPolicy,
    SharingName,
    TrustRegionBounds,
    TurboTrustRegion,
)
from .surrogate import (
    ENNSurrogate,
    GaussianProcess,
    NeighborIndex,
    NoSurrogate,
    Surrogate,
    SurrogateFit,
)

type ConfigFn = Callable[[OptimizerConfig], OptimizerConfig]

_SHARING_NAMES: dict[str, SharingName] = {
    "box_contain": "box_contain",
    "ellipsoid_ball": "ellipsoid_ball",
    "nearest_center": "nearest_center",
    "origin_only": "origin_only",
}

_ALLOC_NAMES: dict[str, AllocationPolicy] = {
    "incumbent_ucb1": "incumbent_ucb1",
    "least_trials": "least_trials",
    "joint_acquisition": "joint_acquisition",
}

_DRIVER_MAP: dict[str, NeighborIndex] = {
    "exact": NeighborIndex.FLAT,
    "flat": NeighborIndex.FLAT,
    "hnsw": NeighborIndex.USEARCH,
    "usearch": NeighborIndex.USEARCH,
    "tree": NeighborIndex.BPANN_DISK,
    "bpann": NeighborIndex.BPANN_DISK,
    "bpann_disk": NeighborIndex.BPANN_DISK,
    "metal": NeighborIndex.METAL,
    "cuda": NeighborIndex.CUDA,
    "opencl": NeighborIndex.OPENCL,
    "webgpu": NeighborIndex.WEBGPU,
    "auto": NeighborIndex.AUTO,
}


def _compose(
    first: ConfigFn, second: ConfigFn, cfg: OptimizerConfig
) -> OptimizerConfig:
    return second(first(cfg))


def _applystep(
    cfg: OptimizerConfig, step: Transform | ConfigFn | OptimizerConfig
) -> OptimizerConfig:
    return step if isinstance(step, OptimizerConfig) else step(cfg)


@dataclass(frozen=True)
class Transform:
    """Composable pure transformation `OptimizerConfig -> OptimizerConfig`."""

    name: str
    fn: ConfigFn

    def __call__(self, config: OptimizerConfig | None = None) -> OptimizerConfig:
        """Apply this transformation to `config` (or a default `OptimizerConfig`)."""
        base = OptimizerConfig() if config is None else config
        return self.fn(base)

    def __or__(self, other: Transform | ConfigFn) -> Transform:
        """Compose left-to-right or defer to `other.__ror__` when non-callable."""
        if not callable(other):
            return NotImplemented
        step = getattr(other, "name", getattr(other, "__name__", "step"))
        return Transform(f"{self.name} | {step}", fn=partial(_compose, self.fn, other))


def chain(*steps: Transform | ConfigFn | OptimizerConfig) -> OptimizerConfig:
    """Compose left-to-right pipeline transforms into a validated `OptimizerConfig`."""
    return reduce(_applystep, steps, OptimizerConfig())


def _applylhd(cfg: OptimizerConfig, *, num_init: int, only: bool) -> OptimizerConfig:
    if only:
        return replace(
            cfg,
            trust_region=NoTrustRegion(),
            init=InitConfig(init_strategy=LHDOnlyInit(), num_init=num_init),
            surrogate=NoSurrogate(),
            acquisition=_acq.RandomAcquisitionConfig(),
            acq_optimizer=_acq.RAASPOptimizerConfig(),
        )
    return replace(cfg, init=InitConfig(init_strategy=HybridInit(), num_init=num_init))


def lhd(num_init: int = 10, *, only: bool = False) -> Transform:
    """Configure LHD warm-up (or pure LHD exploration when `only=True`)."""
    n = int(num_init)
    return Transform(
        f"lhd({n}, only={only})", partial(_applylhd, num_init=n, only=only)
    )


def _applycand(
    cfg: OptimizerConfig,
    *,
    sampler: CandidateSampler,
    num_candidates: int | None,
    per_arm: int | None,
    num_pert: int | None,
    force_pert: bool,
    driver: RAASPDriver | None,
) -> OptimizerConfig:
    cand = replace(
        cfg.candidates,
        sampler=sampler,
        num_candidates=(
            num_candidates
            if num_candidates is not None
            else cfg.candidates.num_candidates
        ),
        num_candidates_per_arm=(
            per_arm if per_arm is not None else cfg.candidates.num_candidates_per_arm
        ),
        num_pert=(
            num_pert
            if (force_pert or num_pert is not None)
            else cfg.candidates.num_pert
        ),
        raasp_driver=driver if driver is not None else cfg.candidates.raasp_driver,
    )
    return replace(cfg, candidates=cand)


def raasp(
    num_pert: int | None = 20,
    *,
    num_candidates: int | None = None,
    per_arm: int | None = None,
    driver: RAASPDriver = RAASPDriver.ORIG,
) -> Transform:
    """Configure RAASP sparse coordinate perturbation candidate sampling."""
    fn = partial(
        _applycand,
        sampler=CandidateSampler.RAASP,
        num_candidates=num_candidates,
        per_arm=per_arm,
        num_pert=num_pert,
        force_pert=True,
        driver=driver,
    )
    return Transform(f"raasp({num_pert})", fn)


def sobol(
    num_candidates: int | None = None,
    *,
    per_arm: int | None = None,
    num_pert: int | None = None,
) -> Transform:
    """Configure scrambled Sobol quasi-Monte Carlo candidate sampling."""
    fn = partial(
        _applycand,
        sampler=CandidateSampler.SOBOL,
        num_candidates=num_candidates,
        per_arm=per_arm,
        num_pert=num_pert,
        force_pert=False,
        driver=None,
    )
    return Transform(f"sobol({num_candidates})", fn)


def uniform_pert(
    num_candidates: int | None = None,
    *,
    per_arm: int | None = None,
    num_pert: int | None = None,
) -> Transform:
    """Configure uniform random trust-region perturbation candidate sampling."""
    fn = partial(
        _applycand,
        sampler=CandidateSampler.UNIFORM,
        num_candidates=num_candidates,
        per_arm=per_arm,
        num_pert=num_pert,
        force_pert=False,
        driver=None,
    )
    return Transform(f"uniform_pert({num_candidates})", fn)


def _driver(index: NeighborIndex | str) -> NeighborIndex:
    if isinstance(index, NeighborIndex):
        return index
    val = str(getattr(index, "value", index)).lower()
    if val not in _DRIVER_MAP:
        raise ValueError(f"Unsupported index driver: {index!r}")
    return _DRIVER_MAP[val]


def _applyenn(
    cfg: OptimizerConfig, *, surrogate: ENNSurrogate, num_samples: int | None
) -> OptimizerConfig:
    acq = cfg.acquisition
    acq_opt = cfg.acq_optimizer
    if isinstance(acq, _acq.RandomAcquisitionConfig):
        if num_samples is None:
            acq = _acq.ParetoAcquisitionConfig()
            acq_opt = _acq.NDSOptimizerConfig()
        else:
            acq = _acq.UCBAcquisitionConfig()
            acq_opt = _acq.RAASPOptimizerConfig()
    return replace(cfg, surrogate=surrogate, acquisition=acq, acq_optimizer=acq_opt)


def enn(
    *,
    k: int | None = 10,
    num_samples: int | None = 100,
    scale_x: bool = False,
    index: NeighborIndex | str = NeighborIndex.FLAT,
    geometry: str = "euclidean",
    local_k: int = 4,
    **opts: Unpack[EnnOpts],
) -> Transform:
    """Configure the Epistemic Nearest Neighbors (ENN) surrogate model."""
    extra = set(opts) - ENN_OPT_KEYS
    if extra:
        raise TypeError(
            f"enn() got an unexpected keyword argument {sorted(extra)[0]!r}"
        )
    ml_raw = opts.get("metric_learning", "none")
    ml_str = str(getattr(ml_raw, "value", ml_raw)).lower()
    if ml_str not in ("none", "auto"):
        raise ValueError(f"Unknown metric_learning: {ml_raw!r}")
    ml: Literal["none", "auto"] = "auto" if ml_str == "auto" else "none"
    surrogate = ENNSurrogate(
        k=k,
        fit=SurrogateFit(num_samples=num_samples),
        scale_x=scale_x,
        index_driver=_driver(index),
        enn_storage=opts.get("storage"),
        work_dir=opts.get("work_dir"),
        metric_learning=ml,
        geometry=geometry,
        local_k=local_k,
        stiefel=opts.get("stiefel"),
        affine=opts.get("affine"),
        tied_dims=opts.get("tied_dims"),
    )
    return Transform(
        f"enn(k={k})",
        partial(_applyenn, surrogate=surrogate, num_samples=num_samples),
    )


def _applygp(cfg: OptimizerConfig) -> OptimizerConfig:
    acq = cfg.acquisition
    acq_opt = cfg.acq_optimizer
    if isinstance(acq, _acq.RandomAcquisitionConfig):
        acq = _acq.DrawAcquisitionConfig()
        acq_opt = _acq.RAASPOptimizerConfig()
    return replace(
        cfg, surrogate=GaussianProcess(), acquisition=acq, acq_optimizer=acq_opt
    )


def gp() -> Transform:
    """Configure the Gaussian Process (TuRBO-1) surrogate model."""
    return Transform("gp()", _applygp)


def _applyzero(cfg: OptimizerConfig) -> OptimizerConfig:
    tr = (
        TurboTrustRegion()
        if isinstance(cfg.trust_region, NoTrustRegion)
        else cfg.trust_region
    )
    return replace(
        cfg,
        trust_region=tr,
        surrogate=NoSurrogate(),
        acquisition=_acq.RandomAcquisitionConfig(),
        acq_optimizer=_acq.RAASPOptimizerConfig(),
    )


def zero() -> Transform:
    """Configure surrogate-free TuRBO-zero optimization."""
    return Transform("zero()", _applyzero)


def _ensurefit(surrogate: Surrogate) -> Surrogate:
    if isinstance(surrogate, NoSurrogate):
        return ENNSurrogate(k=10, fit=SurrogateFit(num_samples=100))
    if isinstance(surrogate, ENNSurrogate) and surrogate.fit.num_samples is None:
        return replace(surrogate, fit=replace(surrogate.fit, num_samples=100))
    return surrogate


def _applyacq(cfg: OptimizerConfig, *, acq: _acq.AcquisitionConfig) -> OptimizerConfig:
    return replace(
        cfg,
        surrogate=_ensurefit(cfg.surrogate),
        acquisition=acq,
        acq_optimizer=_acq.RAASPOptimizerConfig(),
    )


def ucb(beta: float = 1.0) -> Transform:
    """Configure Upper Confidence Bound (UCB) acquisition."""
    return Transform(
        f"ucb(beta={beta})",
        partial(_applyacq, acq=_acq.UCBAcquisitionConfig(beta=beta)),
    )


def lookahead(
    beta: float = 1.0,
    *,
    num_fantasies: int = 4,
    num_batches: int = 8,
) -> Transform:
    """Configure two-step Bellman Expected-Improvement fantasy lookahead acquisition."""
    spec = _acq.LookaheadConfig(
        beta=float(beta),
        num_fantasies=int(num_fantasies),
        num_batches=int(num_batches),
    )
    return Transform(
        f"lookahead(beta={beta}, fantasies={num_fantasies}, batches={num_batches})",
        partial(_applyacq, acq=spec),
    )


def thompson() -> Transform:
    """Configure Thompson Sampling posterior draw acquisition."""
    return Transform("thompson()", partial(_applyacq, acq=_acq.DrawAcquisitionConfig()))


def _applypareto(cfg: OptimizerConfig) -> OptimizerConfig:
    surrogate = (
        ENNSurrogate(k=10) if isinstance(cfg.surrogate, NoSurrogate) else cfg.surrogate
    )
    return replace(
        cfg,
        surrogate=surrogate,
        acquisition=_acq.ParetoAcquisitionConfig(),
        acq_optimizer=_acq.NDSOptimizerConfig(),
    )


def pareto() -> Transform:
    """Configure Pareto non-dominated sorting (mu, sigma) acquisition."""
    return Transform("pareto()", _applypareto)


def _applyrandom(cfg: OptimizerConfig) -> OptimizerConfig:
    return replace(
        cfg,
        acquisition=_acq.RandomAcquisitionConfig(),
        acq_optimizer=_acq.RAASPOptimizerConfig(),
    )


def random_acq() -> Transform:
    """Configure uniform random candidate selection within the trust region."""
    return Transform("random_acq()", _applyrandom)


def _applybounds(cfg: OptimizerConfig, *, bounds: TrustRegionBounds) -> OptimizerConfig:
    tr = cfg.trust_region
    if isinstance(tr, (RegionalSearchPolicy, MorboTrustRegion, TurboTrustRegion)):
        return replace(cfg, trust_region=replace(tr, length=bounds))
    return replace(cfg, trust_region=TurboTrustRegion(length=bounds))


def tr_bounds(
    *,
    length_init: float = 0.8,
    length_min: float = 0.5**7,
    length_max: float = 1.6,
) -> Transform:
    """Configure trust-region bounds `(length_init, length_min, length_max)`."""
    bounds = TrustRegionBounds(
        length_init=length_init,
        length_min=length_min,
        length_max=length_max,
    )
    return Transform(
        f"tr_bounds(init={length_init}, min={length_min}, max={length_max})",
        partial(_applybounds, bounds=bounds),
    )


def _applyregions(
    cfg: OptimizerConfig,
    *,
    count: int,
    sharing: SharingName,
    allocation: AllocationPolicy,
    success_tolerance: int,
    failure_tolerance: int,
    length: TrustRegionBounds | None,
) -> OptimizerConfig:
    tr = cfg.trust_region
    bounds = (
        length
        if length is not None
        else (
            tr.length
            if isinstance(
                tr, (TurboTrustRegion, RegionalSearchPolicy, MorboTrustRegion)
            )
            else TrustRegionBounds()
        )
    )
    policy = RegionalSearchPolicy(
        count=count,
        length=bounds,
        success_tolerance=success_tolerance,
        failure_tolerance=failure_tolerance,
        sharing=sharing,
        allocation=allocation,
    )
    return replace(cfg, trust_region=policy)


def regions(
    count: int = 4,
    *,
    sharing: SharingPolicy | SharingName | str = "box_contain",
    allocation: AllocationPolicy | str = "incumbent_ucb1",
    success_tolerance: int = 3,
    failure_tolerance: int = 5,
    length: TrustRegionBounds | None = None,
) -> Transform:
    """Configure multi-region search (`RegionalSearchPolicy`) sharing/allocation."""
    share_key = str(getattr(sharing, "value", sharing))
    alloc_key = str(getattr(allocation, "value", allocation))
    if share_key not in _SHARING_NAMES:
        raise ValueError(f"unsupported region sharing policy: {sharing!r}")
    if alloc_key not in _ALLOC_NAMES:
        raise ValueError(f"unsupported region allocation policy: {allocation!r}")
    fn = partial(
        _applyregions,
        count=count,
        sharing=_SHARING_NAMES[share_key],
        allocation=_ALLOC_NAMES[alloc_key],
        success_tolerance=success_tolerance,
        failure_tolerance=failure_tolerance,
        length=length,
    )
    return Transform(f"regions({count}, sharing={share_key!r})", fn)


__all__ = [
    "Transform",
    "chain",
    "enn",
    "gp",
    "lhd",
    "lookahead",
    "pareto",
    "raasp",
    "random_acq",
    "regions",
    "sobol",
    "thompson",
    "tr_bounds",
    "ucb",
    "uniform_pert",
    "zero",
]
