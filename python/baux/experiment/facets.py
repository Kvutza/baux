"""Validated native protocol facet records and naming normalizers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MANIFEST_SCHEMA = "baux.manifest.v1"

_SHARING_MAP = {
    "origin": "origin-only",
    "origin-only": "origin-only",
    "origin_only": "origin-only",
    "box": "box-contain",
    "box-contain": "box-contain",
    "box_contain": "box-contain",
    "ellipsoid": "ellipsoid-ball",
    "ellipsoid-ball": "ellipsoid-ball",
    "ellipsoid_ball": "ellipsoid-ball",
    "nearest": "nearest-center",
    "nearest-center": "nearest-center",
    "nearest_center": "nearest-center",
}

_ALLOC_MAP = {
    "ucb1": "incumbent-ucb1",
    "incumbent-ucb1": "incumbent-ucb1",
    "incumbent_ucb1": "incumbent-ucb1",
    "least": "least-trials",
    "least-trials": "least-trials",
    "least_trials": "least-trials",
    "joint": "joint-acquisition",
    "joint-acquisition": "joint-acquisition",
    "joint_acquisition": "joint-acquisition",
}

_RESCAL_SET = ("on-restart", "every-step", "never")
_NRULE_SET = ("fixed", "sqrt-history", "log-history")


def norm_sharing(value: str) -> str:
    """Normalize a regional sharing policy name to canonical kebab-case."""
    key = value.strip().lower()
    if key not in _SHARING_MAP:
        raise ValueError(f"unknown sharing policy: {value!r}")
    return _SHARING_MAP[key]


def norm_alloc(value: str) -> str:
    """Normalize a regional allocation policy name to canonical kebab-case."""
    key = value.strip().lower()
    if key not in _ALLOC_MAP:
        raise ValueError(f"unknown allocation policy: {value!r}")
    return _ALLOC_MAP[key]


@dataclass(frozen=True)
class SurrogateOpts:
    """Validated native ENN surrogate scale and LOO fitting options."""

    fit_candidates: int | None = None
    epistemic_scale: float | None = None
    aleatoric_scale: float | None = None
    y_scale: float | None = None
    neighbor_rule: str | None = None

    def __post_init__(self) -> None:
        if self.fit_candidates is not None and self.fit_candidates <= 0:
            raise ValueError("fit_candidates must be positive")
        for label, val in (
            ("epistemic_scale", self.epistemic_scale),
            ("aleatoric_scale", self.aleatoric_scale),
            ("y_scale", self.y_scale),
        ):
            if val is not None and (not np.isfinite(val) or val <= 0.0):
                raise ValueError(f"{label} must be finite and positive, got {val}")
        if self.neighbor_rule is not None and self.neighbor_rule not in _NRULE_SET:
            raise ValueError(
                f"neighbor_rule must be one of {_NRULE_SET}, got {self.neighbor_rule!r}"
            )

    def merge(self, other: SurrogateOpts) -> SurrogateOpts:
        """Merge two `SurrogateOpts` records right-biased on non-None fields."""
        return SurrogateOpts(
            fit_candidates=(
                other.fit_candidates
                if other.fit_candidates is not None
                else self.fit_candidates
            ),
            epistemic_scale=(
                other.epistemic_scale
                if other.epistemic_scale is not None
                else self.epistemic_scale
            ),
            aleatoric_scale=(
                other.aleatoric_scale
                if other.aleatoric_scale is not None
                else self.aleatoric_scale
            ),
            y_scale=other.y_scale if other.y_scale is not None else self.y_scale,
            neighbor_rule=(
                other.neighbor_rule
                if other.neighbor_rule is not None
                else self.neighbor_rule
            ),
        )


@dataclass(frozen=True)
class RestartOpts:
    """Validated regional restart-center selection options."""

    center: str = "maximin"
    candidates: int = 8

    def __post_init__(self) -> None:
        if self.center not in ("uniform", "maximin"):
            raise ValueError(f"unknown restart center: {self.center!r}")
        if self.candidates <= 0:
            raise ValueError("restart candidates must be positive")


@dataclass(frozen=True)
class MorboOpts:
    """Validated multi-objective MORBO trust-region options."""

    regions: int = 4
    alpha: float = 0.05
    preferences: tuple[float, ...] = ()
    scales: tuple[float, ...] = ()
    rescalarize: str = "on-restart"

    def __post_init__(self) -> None:
        if self.regions <= 0:
            raise ValueError("morbo regions must be positive")
        if not np.isfinite(self.alpha) or not (0.0 < self.alpha < 1.0):
            raise ValueError("morbo alpha must lie in (0, 1)")
        if self.rescalarize not in _RESCAL_SET:
            raise ValueError(f"unknown rescalarize mode: {self.rescalarize!r}")


@dataclass(frozen=True)
class ManifoldOpts:
    """Validated Stiefel/conformal manifold surrogate options."""

    scale_x: bool = False
    metric_learning: bool = False
    stiefel_rank: int | None = None
    calibrate_alpha: float | None = None
    noise_aware: bool = False

    def __post_init__(self) -> None:
        if self.stiefel_rank is not None and self.stiefel_rank <= 0:
            raise ValueError("stiefel_rank must be positive")
        if self.calibrate_alpha is not None and not (0.0 < self.calibrate_alpha < 1.0):
            raise ValueError("calibrate_alpha must lie in (0, 1)")
