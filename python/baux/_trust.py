"""Base trust-region bounds, scalarization schedule, and single-region configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite


class Rescalarize(Enum):
    """Schedule for updating MORBO scalarization weights."""

    ON_RESTART = "on_restart"
    ON_PROPOSE = "on_propose"


@dataclass(frozen=True)
class TrustRegionBounds:
    """Bounds on trust-region side length."""

    length_init: float = 0.8
    length_min: float = 0.5**7
    length_max: float = 1.6

    def __post_init__(self) -> None:
        if not isfinite(self.length_init) or self.length_init <= 0:
            raise ValueError(
                f"length_init must be finite and > 0, got {self.length_init}"
            )
        if not isfinite(self.length_min) or self.length_min <= 0:
            raise ValueError(
                f"length_min must be finite and > 0, got {self.length_min}"
            )
        if not isfinite(self.length_max) or self.length_max <= 0:
            raise ValueError(
                f"length_max must be finite and > 0, got {self.length_max}"
            )
        if self.length_min >= self.length_max:
            raise ValueError(
                "length_min must be < length_max, "
                f"got {self.length_min} >= {self.length_max}"
            )
        if self.length_init > self.length_max:
            raise ValueError(
                "length_init must be <= length_max, "
                f"got {self.length_init} > {self.length_max}"
            )
        if self.length_min > self.length_init:
            raise ValueError(
                "length_min must be <= length_init, "
                f"got {self.length_min} > {self.length_init}"
            )


@dataclass(frozen=True)
class NoTrustRegion:
    """Configuration disabling trust-region search in favor of global bounds."""

    noise_aware: bool = False


@dataclass(frozen=True)
class TurboTrustRegion:
    """Single-objective TuRBO trust-region configuration."""

    length: TrustRegionBounds = field(default_factory=TrustRegionBounds)
    noise_aware: bool = False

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


__all__ = [
    "NoTrustRegion",
    "Rescalarize",
    "TrustRegionBounds",
    "TurboTrustRegion",
]
