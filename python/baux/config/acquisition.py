"""Acquisition function configuration types."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .acq_optimizer import (
    AcqOptimizerConfig,
    AcquisitionKind,
    LookaheadConfig,
    NDSOptimizerConfig,
    RAASPOptimizerConfig,
)


@dataclass(frozen=True)
class DrawAcquisitionConfig:
    """Configuration for posterior draw (Thompson sampling) acquisition."""


@dataclass(frozen=True)
class ParetoAcquisitionConfig:
    """Configuration for Pareto front acquisition."""


@dataclass(frozen=True)
class RandomAcquisitionConfig:
    """Configuration for uniform random candidate acquisition."""


@dataclass(frozen=True)
class UCBAcquisitionConfig:
    """Configuration for Upper Confidence Bound acquisition."""

    beta: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError(f"beta must be finite and > 0, got {self.beta}")


AcquisitionConfig = (
    UCBAcquisitionConfig
    | LookaheadConfig
    | DrawAcquisitionConfig
    | ParetoAcquisitionConfig
    | RandomAcquisitionConfig
)

__all__ = [
    "AcqOptimizerConfig",
    "AcquisitionConfig",
    "AcquisitionKind",
    "DrawAcquisitionConfig",
    "LookaheadConfig",
    "NDSOptimizerConfig",
    "ParetoAcquisitionConfig",
    "RAASPOptimizerConfig",
    "RandomAcquisitionConfig",
    "UCBAcquisitionConfig",
]
