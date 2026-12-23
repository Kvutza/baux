"""Top-level optimizer configuration and validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TypedDict

from .._codomain import AffineInput, StiefelInput
from ..enn.posterior_flags import MetricLearning
from ..region import MorboTrustRegion, TrustRegionConfig, TurboTrustRegion
from ..surrogate import (
    DistanceMetric,
    ENNSurrogate,
    ExternalSurrogate,
    GaussianProcess,
    NoSurrogate,
    Surrogate,
)
from .acquisition import (
    AcqOptimizerConfig,
    AcquisitionConfig,
    DrawAcquisitionConfig,
    LookaheadConfig,
    NDSOptimizerConfig,
    ParetoAcquisitionConfig,
    RAASPOptimizerConfig,
    RandomAcquisitionConfig,
    UCBAcquisitionConfig,
)
from .candidates import CandidateConfig, RAASPDriver
from .initialization import InitConfig, LHDOnlyInit


@dataclass(frozen=True)
class ObservationHistoryConfig:
    """Configuration for observation history retention."""


def _randomacquisition() -> RandomAcquisitionConfig:
    return RandomAcquisitionConfig()


def _raaspoptimizer() -> RAASPOptimizerConfig:
    return RAASPOptimizerConfig()


@dataclass(frozen=True)
class OptimizerConfig:
    """Composite configuration for a Bayesian trust-region optimizer."""

    trust_region: TrustRegionConfig = field(default_factory=TurboTrustRegion)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    init: InitConfig = field(default_factory=InitConfig)
    surrogate: Surrogate = field(default_factory=NoSurrogate)
    acquisition: AcquisitionConfig = field(default_factory=_randomacquisition)
    acq_optimizer: AcqOptimizerConfig = field(default_factory=_raaspoptimizer)
    observation_history: ObservationHistoryConfig = ObservationHistoryConfig()

    def __post_init__(self) -> None:
        _validate(self)

    @property
    def num_metrics(self) -> int | None:
        """Return the number of metrics for multi-objective trust regions, if set."""
        if isinstance(self.trust_region, MorboTrustRegion):
            return self.trust_region.num_metrics
        return None

    @property
    def num_candidates(self) -> int | None:
        """Return the configured candidate count override, if any."""
        return self.candidates.num_candidates

    @property
    def raasp_driver(self) -> RAASPDriver:
        """Return the configured RAASP driver."""
        return self.candidates.raasp_driver


def _validate(config: OptimizerConfig) -> None:
    if isinstance(config.surrogate, ENNSurrogate) and (
        config.surrogate.distance_metric is not DistanceMetric.SQUARED_L2
    ):
        raise ValueError("the native optimizer supports only squared L2 ENN distance")
    if isinstance(config.init.init_strategy, LHDOnlyInit) and not isinstance(
        config.surrogate, NoSurrogate
    ):
        raise ValueError("init_strategy='lhd_only' requires NoSurrogate")
    if isinstance(config.surrogate, NoSurrogate) and isinstance(
        config.acquisition,
        (
            DrawAcquisitionConfig,
            UCBAcquisitionConfig,
            LookaheadConfig,
            ParetoAcquisitionConfig,
        ),
    ):
        name = type(config.acquisition).__name__
        raise ValueError(f"NoSurrogate is not compatible with {name}")
    if isinstance(config.acquisition, ParetoAcquisitionConfig) and not isinstance(
        config.acq_optimizer, NDSOptimizerConfig
    ):
        raise ValueError("ParetoAcquisitionConfig requires NDSOptimizerConfig")
    if not isinstance(
        config.surrogate,
        (NoSurrogate, GaussianProcess, ENNSurrogate, ExternalSurrogate),
    ):
        raise TypeError(f"unsupported surrogate: {type(config.surrogate)!r}")


class EnnOpts(TypedDict, total=False):
    """Optional storage, metric, and codomain keyword arguments for `baux.enn`."""

    storage: str | None
    work_dir: str | os.PathLike[str] | None
    metric_learning: MetricLearning | str
    stiefel: StiefelInput | None
    affine: AffineInput | None
    tied_dims: tuple[tuple[int, ...], ...] | None


ENN_OPT_KEYS: frozenset[str] = frozenset(EnnOpts.__annotations__)
