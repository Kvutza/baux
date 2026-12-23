"""Metric learning diagnostics and posterior evaluation flags for ENN."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, TypedDict

from ..index import NeighborIndex, Storage

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .._seed import DeviceLike


class MetricLearning(Enum):
    """Mode for automatic diagonal metric learning in ENN."""

    NONE = "none"
    AUTO = "auto"


def _intfield(raw: Mapping[str, object], key: str, default: int = 0) -> int:
    val = raw.get(key, default)
    if isinstance(val, (int, float)):
        return int(val)
    raise TypeError(f"expected int for {key!r}, got {type(val)!r}")


def _floatseq(raw: Mapping[str, object], key: str) -> tuple[float, ...]:
    vals = raw.get(key, ())
    if not isinstance(vals, Iterable):
        raise TypeError(f"expected iterable of floats for {key!r}")
    out: list[float] = []
    for item in vals:
        if not isinstance(item, (int, float)):
            raise TypeError(f"expected float in {key!r}, got {type(item)!r}")
        out.append(float(item))
    return tuple(out)


@dataclass(frozen=True)
class DiagonalMetric:
    """Learned diagonal input metric weights and rebuild diagnostics."""

    num_seen: int
    heldout_gain: float | None
    uses_learned_metric: bool
    weights: tuple[float, ...]
    built: tuple[float, ...]
    num_refits: int = 0
    num_rescales: int = 0
    num_rebuilds: int = 0

    @property
    def scale(self) -> tuple[float, ...]:
        """Return per-dimension linear coordinate scales (square root of weights)."""
        return tuple(float(w) ** 0.5 for w in self.weights)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object] | None) -> DiagonalMetric | None:
        """Construct a DiagonalMetric instance from a Rust dictionary payload."""
        if raw is None:
            return None
        gain = raw.get("heldout_gain")
        gain_f = float(gain) if isinstance(gain, (int, float)) else None
        return cls(
            num_seen=_intfield(raw, "num_seen"),
            heldout_gain=gain_f,
            uses_learned_metric=bool(raw["uses_learned_metric"]),
            weights=_floatseq(raw, "weights"),
            built=_floatseq(raw, "built"),
            num_refits=_intfield(raw, "num_refits"),
            num_rescales=_intfield(raw, "num_rescales"),
            num_rebuilds=_intfield(raw, "num_rebuilds"),
        )


def metric_options(options: Mapping[str, object]) -> dict[str, object] | None:
    """Normalize metric-learning keyword options for the Rust ENN backend."""
    ml = options.get("metric_learning")
    tied = options.get("tied_dims")
    unscaled = options.get("unscaled_dims")
    seed = options.get("metric_seed")
    if ml is None and tied is None and unscaled is None and seed is None:
        return None
    out: dict[str, object] = {}
    if ml is not None:
        out["metric_learning"] = str(getattr(ml, "value", ml)).lower()
    if isinstance(tied, Iterable):
        out["tied_dims"] = [
            [int(col) for col in group] for group in tied if isinstance(group, Iterable)
        ]
    if isinstance(unscaled, Iterable):
        out["unscaled_dims"] = [int(col) for col in unscaled]
    if isinstance(seed, int):
        out["metric_seed"] = int(seed)
    return out


@dataclass(frozen=True)
class ENNParams:
    """Hyperparameters governing ENN neighbor count and variance scales."""

    k_neighbors: int
    epistemic_scale: float
    aleatoric_scale: float

    def __post_init__(self) -> None:
        import numpy as np

        k = int(self.k_neighbors)
        if k <= 0:
            raise ValueError(f"k_neighbors must be > 0, got {k}")
        epi_var_scale = float(self.epistemic_scale)
        if not np.isfinite(epi_var_scale) or epi_var_scale < 0.0:
            raise ValueError(f"epistemic_scale must be >= 0, got {epi_var_scale}")
        ale_scale = float(self.aleatoric_scale)
        if not np.isfinite(ale_scale) or ale_scale < 0.0:
            raise ValueError(f"aleatoric_scale must be >= 0, got {ale_scale}")


@dataclass(frozen=True)
class PosteriorFlags:
    """Flags controlling neighbor exclusion, observation noise, and tie handling."""

    exclude_nearest: bool = False
    observation_noise: bool = False
    tie_neighbors: bool = True


class EnnInitKw(TypedDict, total=False):
    """Keyword options forwarded to `enn_init`."""

    index: NeighborIndex | str | None
    storage: Storage | str | None
    device: DeviceLike | None
    metric_learning: MetricLearning | str | None
    tied_dims: tuple[tuple[int, ...], ...] | None
    unscaled_dims: tuple[int, ...] | None
    metric_seed: int | None
    config_path: str | os.PathLike[str] | None
    index_driver: NeighborIndex | str
    work_dir: str | os.PathLike[str] | None
    enn_storage: str | None
    y_bounds: ArrayLike | None
    geometry: str
    local_k: int


_INDEX_KINDS = {
    NeighborIndex.USEARCH: "hnsw",
    NeighborIndex.BPANN_DISK: "tree",
    NeighborIndex.AUTO: "auto",
}
_VALID_OPTS = frozenset(EnnInitKw.__annotations__)
