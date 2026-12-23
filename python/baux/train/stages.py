"""Orthogonal 4-family matrix optimizer stage primitives (Stages 1-3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

MomKind = Literal["momentum", "secant", "mona"]
MetricKind = Literal[
    "identity", "rms_equil", "nystrom_left", "nystrom_both", "diag_equil"
]
SpectralKind = Literal[
    "col_scale",
    "spec_norm",
    "polar",
    "spiked_polar",
    "hadamard_polar",
    "block_polar",
]
BulkKind = Literal["floor", "cut"]


def _beta(val: float, name: str) -> float:
    f = float(val)
    if not np.isfinite(f) or not (0.0 <= f < 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1), got {val}")
    return f


def _pos(val: float, name: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val}")
    return f


def _nonneg(val: float, name: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val}")
    return f


def _intrange(val: object, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{name} must be an int in {lo}..={hi}, got {val!r}")
    return val


@dataclass(frozen=True)
class MomTx:
    """Stage 1: gradient momentum / smoothing (`momentum`, `secant`, `mona`)."""

    kind: MomKind = "momentum"
    beta: float = 0.9
    alpha: float = 0.0
    smooth: float = 0.0
    metric_gs: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("momentum", "secant", "mona"):
            raise ValueError(f"unsupported momentum kind {self.kind!r}")
        _beta(self.beta, f"{self.kind} beta")
        if self.kind == "secant":
            _nonneg(self.alpha, "secant alpha")
        elif self.kind == "mona":
            _beta(self.smooth, "mona smooth")


@dataclass(frozen=True)
class MetricTx:
    """Stage 2 metric preconditioning (`rms_equil`, `nystrom_*`, `diag_equil`)."""

    kind: MetricKind = "identity"
    rank: int = 8
    beta: float = 0.9
    ridge: float = 0.05

    def __post_init__(self) -> None:
        if self.kind not in (
            "identity",
            "rms_equil",
            "nystrom_left",
            "nystrom_both",
            "diag_equil",
        ):
            raise ValueError(f"unsupported metric kind {self.kind!r}")
        if self.kind in ("rms_equil", "nystrom_left", "nystrom_both"):
            _beta(self.beta, f"{self.kind} beta")
        if self.kind == "nystrom_left":
            _intrange(self.rank, "nystrom_left rank", 0, 32)
            _pos(self.ridge, "nystrom_left ridge")
        elif self.kind == "nystrom_both":
            _intrange(self.rank, "nystrom_both rank", 1, 32)
            _pos(self.ridge, "nystrom_both ridge")

    @property
    def supports_batched(self) -> bool:
        """Return whether this metric supports batched MoE expert stacks."""
        return self.kind not in ("nystrom_left", "nystrom_both")


@dataclass(frozen=True)
class SpectralTx:
    """Stage 3: one of the 4 distinct spectral matrix families."""

    kind: SpectralKind
    steps: int = 5
    rank: int = 8
    width: int = 16
    bulk: BulkKind = "floor"
    ridge: float = 0.05
    beta: float = 0.9

    def __post_init__(self) -> None:
        if self.kind == "col_scale":
            _pos(self.ridge, "col_scale ridge")
            _beta(self.beta, "col_scale beta")
        elif self.kind == "polar":
            _intrange(self.steps, "polar steps", 1, 5)
        elif self.kind == "spiked_polar":
            _intrange(self.rank, "spiked_polar rank", 0, 32)
            if self.bulk not in ("floor", "cut"):
                raise ValueError(
                    f"spiked_polar bulk must be 'floor' or 'cut', got {self.bulk!r}"
                )
        elif self.kind == "hadamard_polar":
            _intrange(self.width, "hadamard_polar width", 4, 32)
        elif self.kind == "block_polar":
            _intrange(self.rank, "block_polar rank", 0, 32)
            if self.width != 0:
                _intrange(self.width, "block_polar width", 4, 32)
        elif self.kind != "spec_norm":
            raise ValueError(f"unsupported spectral kind {self.kind!r}")


def momentum(beta: float = 0.9, *, metric_gs: bool = False) -> MomTx:
    """Stage 1: gated EMA momentum (`gated_mom`)."""
    return MomTx("momentum", beta=float(beta), metric_gs=bool(metric_gs))


def secant(beta: float = 0.9, alpha: float = 0.25) -> MomTx:
    """Stage 1: secant-extrapolated momentum (`rel_mom`)."""
    return MomTx("secant", beta=float(beta), alpha=float(alpha))


def mona(beta: float = 0.9, smooth: float = 0.5) -> MomTx:
    """Stage 1: MONA Nesterov gradient smoothing (`mona_ssa` + `gated_mom`)."""
    return MomTx("mona", beta=float(beta), smooth=float(smooth))


def rms_equil(beta: float = 0.9) -> MetricTx:
    """Stage 2: factored row+column RMS equilibration (`[PGO26]`, `[SWL26]`)."""
    return MetricTx("rms_equil", beta=float(beta))


def nystrom_left(rank: int = 8, *, beta: float = 0.9, ridge: float = 0.05) -> MetricTx:
    """Stage 2: left-side Randomized Nystrom whitening (`[FTU23]`, `[DS26]`)."""
    return MetricTx(
        "nystrom_left", rank=int(rank), beta=float(beta), ridge=float(ridge)
    )


def nystrom_both(rank: int = 8, *, beta: float = 0.9, ridge: float = 0.05) -> MetricTx:
    """Stage 2: two-sided Randomized Nystrom `(x, dy)` whitening (`[FTU23]`)."""
    return MetricTx(
        "nystrom_both", rank=int(rank), beta=float(beta), ridge=float(ridge)
    )


def diag_equil() -> MetricTx:
    """Stage 2: stateless 1-step damped inverse-RMS bilateral diagonal equilibration."""
    return MetricTx("diag_equil")


def col_scale(ridge: float = 0.05, *, beta: float = 0.9) -> SpectralTx:
    """Family 1: `O(mn)` deterministic diagonal column-precision scaling."""
    return SpectralTx("col_scale", ridge=float(ridge), beta=float(beta))


def spec_norm() -> SpectralTx:
    """Family 1: `O(mn)` 3-step matrix-free spectral normalization (`emit_snorm`)."""
    return SpectralTx("spec_norm")


def polar(steps: int = 5) -> SpectralTx:
    """Family 2: `O(m^2 n)` dense cubic Polar Express (`msign(M)`, `[APM+25]`)."""
    return SpectralTx("polar", steps=int(steps))


def spiked_polar(rank: int = 8, *, bulk: BulkKind = "floor") -> SpectralTx:
    """[BAUX-experimental] Family 3: `O(kmn)` rank-`k` spike basis + scalar bulk."""
    return SpectralTx("spiked_polar", rank=int(rank), bulk=bulk)


def hadamard_polar(width: int = 16) -> SpectralTx:
    """[BAUX-experimental] Family 4: stateless Walsh--Hadamard strip polar."""
    return SpectralTx("hadamard_polar", width=int(width))


def block_polar(rank: int = 0, width: int = 0) -> SpectralTx:
    """[BAUX-experimental] Family 4: rank-`k` subspace + block-diagonal damped polar."""
    return SpectralTx("block_polar", rank=int(rank), width=int(width))


__all__ = [
    "BulkKind",
    "MetricKind",
    "MetricTx",
    "MomKind",
    "MomTx",
    "SpectralKind",
    "SpectralTx",
    "block_polar",
    "col_scale",
    "diag_equil",
    "hadamard_polar",
    "momentum",
    "mona",
    "nystrom_both",
    "nystrom_left",
    "polar",
    "rms_equil",
    "secant",
    "spec_norm",
    "spiked_polar",
]
