"""Configuration dataclasses for Epistemic Nearest Neighbors (ENN) surrogates."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .._codomain import AffineInput, StiefelInput
from ..index import DistanceMetric, NeighborIndex
from .posterior_flags import MetricLearning


@dataclass(frozen=True)
class SurrogateFit:
    """Hyperparameter search budget for fitting ENN variance scales.

    ``num_samples=None`` leaves the native engine's default budget unchanged
    (10 samples). The pure-Python ``mk_enn`` proposal helper instead skips
    fitting when ``num_samples`` is None; pass an explicit value to make the
    two paths agree.
    """

    num_samples: int | None = None
    num_candidates: int | None = None
    infer_aleatoric_variance_scale: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("num_samples", self.num_samples),
            ("num_candidates", self.num_candidates),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")


@dataclass(frozen=True)
class ENNSurrogate:
    """Configuration for an Epistemic Nearest Neighbors (ENN) surrogate."""

    k: int | None = None
    fit: SurrogateFit = field(default_factory=SurrogateFit)
    scale_x: bool = False
    index_driver: NeighborIndex = NeighborIndex.FLAT
    distance_metric: DistanceMetric = DistanceMetric.SQUARED_L2
    enn_storage: str | None = None
    work_dir: str | os.PathLike[str] | None = None
    y_bounds: np.ndarray | None = None
    metric_learning: Literal["none", "auto"] | MetricLearning = "none"
    tied_dims: tuple[tuple[int, ...], ...] | None = None
    unscaled_dims: tuple[int, ...] | None = None
    geometry: str = "euclidean"
    local_k: int = 4
    stiefel: StiefelInput | None = None
    affine: AffineInput | None = None
    stiefel_rank: int | None = None
    calibrate_alpha: float | None = None

    def __post_init__(self) -> None:
        ml = str(getattr(self.metric_learning, "value", self.metric_learning)).lower()
        if ml not in ("none", "auto"):
            raise ValueError(f"Unknown metric_learning: {self.metric_learning!r}")
        if ml == "auto" and self.scale_x:
            raise ValueError("metric_learning='auto' requires scale_x=False")
        geom = str(self.geometry).strip().lower()
        if geom not in ("euclidean", "conformal", "hyperbolic", "wasserstein"):
            raise ValueError(f"Unknown geometry: {self.geometry!r}")
        if int(self.local_k) < 1:
            raise ValueError(f"local_k must be >= 1, got {self.local_k}")
        object.__setattr__(self, "geometry", geom)
        object.__setattr__(self, "local_k", int(self.local_k))
        if self.y_bounds is not None:
            bounds = np.array(self.y_bounds, dtype=float, copy=True)
            if bounds.ndim != 2 or bounds.shape[1] != 2:
                raise ValueError(
                    f"y_bounds must have shape (metrics, 2), got {bounds.shape}"
                )
            bounds.flags.writeable = False
            object.__setattr__(self, "y_bounds", bounds)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ENNSurrogate):
            return NotImplemented
        scalar_fields = (
            "k",
            "fit",
            "scale_x",
            "index_driver",
            "distance_metric",
            "enn_storage",
            "work_dir",
            "metric_learning",
            "tied_dims",
            "unscaled_dims",
            "geometry",
            "local_k",
            "stiefel_rank",
            "calibrate_alpha",
            "affine",
        )
        same_scalars = all(
            getattr(self, name) == getattr(other, name) for name in scalar_fields
        )
        same_bounds = (self.y_bounds is None and other.y_bounds is None) or (
            self.y_bounds is not None
            and other.y_bounds is not None
            and bool(np.array_equal(self.y_bounds, other.y_bounds))
        )
        if isinstance(self.stiefel, np.ndarray) or isinstance(
            other.stiefel, np.ndarray
        ):
            same_stiefel = (
                isinstance(self.stiefel, np.ndarray)
                and isinstance(other.stiefel, np.ndarray)
                and bool(np.array_equal(self.stiefel, other.stiefel))
            )
        else:
            same_stiefel = bool(self.stiefel == other.stiefel)
        return same_scalars and same_bounds and same_stiefel

    @property
    def num_samples(self) -> int | None:
        """Return the number of fitting samples configured on `fit`."""
        return self.fit.num_samples

    @property
    def num_candidates(self) -> int | None:
        """Return the number of fitting candidates configured on `fit`."""
        return self.fit.num_candidates


__all__ = [
    "ENNSurrogate",
    "SurrogateFit",
]
