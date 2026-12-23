"""Trust-region controllers, multi-region search policies, and portfolio primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from ._rust import Portfolio, Region, RegionTrial, Trial
from ._trust import NoTrustRegion, Rescalarize, TrustRegionBounds, TurboTrustRegion
from .experimental.region_types import SharingPolicy

AllocationPolicy = Literal["incumbent_ucb1", "least_trials", "joint_acquisition"]
SharingName = Literal["box_contain", "ellipsoid_ball", "nearest_center", "origin_only"]
RestartMemoryPolicy = Literal["fresh", "retain_relevant"]
RegionController = Literal["turbo", "fixed_radius"]

from .config.acquisition import (
    AcquisitionConfig,
    DrawAcquisitionConfig,
    ParetoAcquisitionConfig,
    RandomAcquisitionConfig,
    UCBAcquisitionConfig,
)
from .config.candidates import RestartCenterPolicy, RestartCenterSelection


@dataclass(frozen=True)
class MultiObjectiveConfig:
    """Multi-objective settings for MORBO trust regions."""

    num_metrics: int
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.num_metrics < 2:
            raise ValueError(
                f"num_metrics must be >= 2 for MORBO, got {self.num_metrics}"
            )
        if not isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError(f"alpha must be finite and > 0, got {self.alpha}")


@dataclass(frozen=True)
class RescalePolicy:
    """Policy controlling when MORBO rescalarizes objective weights."""

    rescalarize: Rescalarize = Rescalarize.ON_PROPOSE


def validate_acquisitions(
    count: int, acquisitions: tuple[AcquisitionConfig | None, ...]
) -> None:
    """Validate that per-region acquisition configurations match the region count."""
    if not isinstance(acquisitions, tuple):
        raise TypeError("acquisitions must be a tuple")
    if acquisitions and len(acquisitions) != count:
        raise ValueError("acquisitions must be empty or match region count")
    for acquisition in acquisitions:
        if acquisition is None:
            continue
        if not isinstance(
            acquisition,
            (
                UCBAcquisitionConfig,
                DrawAcquisitionConfig,
                RandomAcquisitionConfig,
                ParetoAcquisitionConfig,
            ),
        ):
            raise TypeError(
                "each regional acquisition must be an AcquisitionConfig or None"
            )
        if isinstance(acquisition, UCBAcquisitionConfig) and (
            not isfinite(acquisition.beta) or acquisition.beta <= 0
        ):
            raise ValueError("regional UCB beta must be finite and > 0")


@dataclass(frozen=True)
class MorboTrustRegion:
    """Multi-objective MORBO trust-region configuration."""

    multi_objective: MultiObjectiveConfig
    length: TrustRegionBounds = field(default_factory=TrustRegionBounds)
    rescale_policy: RescalePolicy = field(default_factory=RescalePolicy)
    noise_aware: bool = False

    @property
    def rescalarize(self) -> Rescalarize:
        """Return the MORBO weight rescalarization policy."""
        return self.rescale_policy.rescalarize

    @property
    def num_metrics(self) -> int:
        """Return the number of objective metrics."""
        return self.multi_objective.num_metrics

    @property
    def alpha(self) -> float:
        """Return the Chebyshev scalarization weight parameter alpha."""
        return self.multi_objective.alpha

    @property
    def length_init(self) -> float:
        """Return initial trust-region side length."""
        return self.length.length_init

    @property
    def length_min(self) -> float:
        """Return minimum trust-region side length."""
        return self.length.length_min

    @property
    def length_max(self) -> float:
        """Return maximum trust-region side length."""
        return self.length.length_max


@dataclass(frozen=True)
class RegionalSearchPolicy:
    """Multi-region search policy with region sharing and allocation rules."""

    count: int = 4
    length: TrustRegionBounds = field(default_factory=TrustRegionBounds)
    success_tolerance: int = 3
    failure_tolerance: int = 5
    sharing: SharingName = "box_contain"
    allocation: AllocationPolicy = "incumbent_ucb1"
    restart_memory: RestartMemoryPolicy = "fresh"
    restart_center: RestartCenterPolicy = field(default_factory=RestartCenterPolicy)
    controller: RegionController = "turbo"
    acquisitions: tuple[AcquisitionConfig | None, ...] = ()

    def __post_init__(self) -> None:
        if self.count <= 0:
            raise ValueError("regional search count must be positive")
        if self.success_tolerance <= 0 or self.failure_tolerance <= 0:
            raise ValueError("regional search tolerances must be positive")
        if self.sharing not in (
            "box_contain",
            "ellipsoid_ball",
            "nearest_center",
            "origin_only",
        ):
            raise ValueError(f"unknown regional sharing policy {self.sharing!r}")
        if self.allocation not in (
            "incumbent_ucb1",
            "least_trials",
            "joint_acquisition",
        ):
            raise ValueError("unknown regional allocation policy")
        if self.restart_memory not in ("fresh", "retain_relevant"):
            raise ValueError("unknown regional restart memory policy")
        if not isinstance(self.restart_center, RestartCenterPolicy):
            raise TypeError("restart_center must be a RestartCenterPolicy")
        if self.controller not in ("turbo", "fixed_radius"):
            raise ValueError("unknown regional controller")
        validate_acquisitions(self.count, self.acquisitions)

    @property
    def length_init(self) -> float:
        """Return initial trust-region side length."""
        return self.length.length_init

    @property
    def length_min(self) -> float:
        """Return minimum trust-region side length."""
        return self.length.length_min

    @property
    def length_max(self) -> float:
        """Return maximum trust-region side length."""
        return self.length.length_max


TrustRegionConfig = (
    NoTrustRegion | TurboTrustRegion | MorboTrustRegion | RegionalSearchPolicy
)

__all__ = [
    "AllocationPolicy",
    "MorboTrustRegion",
    "MultiObjectiveConfig",
    "NoTrustRegion",
    "Portfolio",
    "Region",
    "RegionController",
    "RegionTrial",
    "RegionalSearchPolicy",
    "Rescalarize",
    "RescalePolicy",
    "RestartCenterPolicy",
    "RestartCenterSelection",
    "RestartMemoryPolicy",
    "SharingPolicy",
    "Trial",
    "TrustRegionBounds",
    "TrustRegionConfig",
    "TurboTrustRegion",
]
