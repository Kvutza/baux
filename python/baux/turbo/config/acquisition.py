"""Acquisition function configuration types."""

from __future__ import annotations

from dataclasses import dataclass

from .acq_optimizer import (
    AcqOptimizerConfig,
    AcquisitionKind,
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
        if self.beta <= 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")


@dataclass(frozen=True)
class LookaheadConfig:
    """Configuration for two-step Bellman fantasy lookahead acquisition."""

    beta: float = 1.0
    num_fantasies: int = 4
    num_batches: int = 8

    def __post_init__(self) -> None:
        if self.beta <= 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.num_fantasies < 1:
            raise ValueError(f"num_fantasies must be >= 1, got {self.num_fantasies}")
        if self.num_batches < 2:
            raise ValueError(f"num_batches must be >= 2, got {self.num_batches}")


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
