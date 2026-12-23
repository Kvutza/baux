"""Stage-composed 4-family matrix update transforms (`MatrixTx`) and compat aliases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .optim import OptModeName
from .stages import (
    MetricTx,
    MomTx,
    SpectralTx,
    block_polar,
    col_scale,
    diag_equil,
    hadamard_polar,
    nystrom_both,
    nystrom_left,
    polar,
    rms_equil,
    secant,
    spec_norm,
    spiked_polar,
)

_DEF_MOM = MomTx("momentum", beta=0.9)
_DEF_MET = MetricTx("identity")


def _modefor(metric: MetricTx, spectral: SpectralTx) -> OptModeName:
    sk, mk = spectral.kind, metric.kind
    if sk == "col_scale":
        return "col_scale"
    if sk == "spec_norm":
        return "nystrom_diag" if mk == "nystrom_both" else "equil_diag"
    if sk == "polar":
        tbl: dict[str, OptModeName] = {
            "rms_equil": "equil_polar",
            "nystrom_left": "nystrom_left",
            "nystrom_both": "nystrom_polar",
        }
        return tbl.get(mk, "polar")
    if sk == "spiked_polar":
        return "secant_spiked" if spectral.bulk == "cut" else "spiked_polar"
    if sk == "hadamard_polar":
        return "hadamard_polar"
    return "block_polar"


def _checkcompat(
    mom: MomTx, metric: MetricTx, spectral: SpectralTx, ada: float | None, tan: bool
) -> None:
    if spectral.kind == "col_scale":
        if metric.kind != "identity":
            raise ValueError(
                f"fused col_scale cannot stack metric {metric.kind!r}; "
                "omit metric or choose another spectral family"
            )
        if mom.kind == "secant":
            raise ValueError("fused col_scale does not support secant momentum")
        if ada is not None or tan:
            raise ValueError(
                "fused col_scale does not support ada_scale or tangent_proj"
            )
    if ada is not None and (
        spectral.kind in ("spec_norm", "block_polar")
        or (spectral.kind == "spiked_polar" and spectral.bulk == "floor")
    ):
        raise ValueError(f"ada_scale is unsupported with spectral {spectral.kind!r}")


@dataclass(frozen=True)
class MatrixTx:
    """Validated 4-stage composable matrix transform `(Mom, Metric, Spectral, Post)`."""

    spectral: SpectralTx
    mom: MomTx = _DEF_MOM
    metric: MetricTx = _DEF_MET
    ada_beta: float | None = None
    tangent_proj: bool = False
    decay: float | None = None
    lr: float | None = None
    mom_set: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.spectral, SpectralTx):
            raise TypeError(f"spectral must be SpectralTx, got {type(self.spectral)!r}")
        if not isinstance(self.mom, MomTx):
            raise TypeError(f"mom must be MomTx, got {type(self.mom)!r}")
        if not isinstance(self.metric, MetricTx):
            raise TypeError(f"metric must be MetricTx, got {type(self.metric)!r}")
        if self.ada_beta is not None:
            b = float(self.ada_beta)
            if not np.isfinite(b) or not (0.0 <= b < 1.0):
                raise ValueError(f"ada_beta must be in [0, 1), got {self.ada_beta}")
        if self.decay is not None and (not np.isfinite(self.decay) or self.decay < 0.0):
            raise ValueError(f"decay must be finite and >= 0, got {self.decay}")
        if self.lr is not None and (not np.isfinite(self.lr) or self.lr < 0.0):
            raise ValueError(f"lr must be finite and >= 0, got {self.lr}")
        _checkcompat(
            self.mom, self.metric, self.spectral, self.ada_beta, self.tangent_proj
        )

    @property
    def kind(self) -> OptModeName:
        """Closest legacy `OptModeName` tag for backwards compatibility."""
        return _modefor(self.metric, self.spectral)

    @property
    def supports_batched(self) -> bool:
        """True iff `metric` supports batched MoE experts (not activation-coupled)."""
        return self.metric.supports_batched

    def as_dict(self) -> dict[str, object]:
        """Return a summary mapping of this transform's resolved stages."""
        return {
            "mom": self.mom.kind,
            "metric": self.metric.kind,
            "spectral": self.spectral.kind,
            "ada_beta": self.ada_beta,
            "tangent_proj": self.tangent_proj,
            "decay": self.decay,
            "lr": self.lr,
        }


def scale_polar(*, steps: int = 5, ada_ns: bool = False) -> MatrixTx:
    """Compat alias: Polar Express (`polar(steps)` + optional `ada_scale`)."""
    return MatrixTx(polar(steps=steps), ada_beta=0.9 if ada_ns else None)


def scale_mndpolar(
    *, steps: int = 5, ada_ns: bool = False, curv_beta: float = 0.9
) -> MatrixTx:
    """Compat alias: bi-diagonal MND around Polar Express."""
    return MatrixTx(
        polar(steps=steps),
        metric=rms_equil(curv_beta),
        ada_beta=curv_beta if ada_ns else None,
    )


def scale_mnddiag(*, curv_beta: float = 0.9) -> MatrixTx:
    """Compat alias: bi-diagonal MND + spectral normalization."""
    return MatrixTx(spec_norm(), metric=rms_equil(curv_beta))


def scale_polya(*, ridge: float = 0.05) -> MatrixTx:
    """Compat alias: diagonal column-precision Polya--Gamma (`col_scale`)."""
    return MatrixTx(col_scale(ridge=ridge))


def scale_kronpolar(
    *,
    rank: int = 8,
    steps: int = 5,
    ada_ns: bool = False,
    curv_beta: float = 0.9,
    ridge: float = 0.05,
) -> MatrixTx:
    """Compat alias: two-sided `nystrom_both` + Polar Express."""
    return MatrixTx(
        polar(steps=steps),
        metric=nystrom_both(rank=rank, beta=curv_beta, ridge=ridge),
        ada_beta=curv_beta if ada_ns else None,
    )


def scale_krondiag(
    *, rank: int = 8, curv_beta: float = 0.9, ridge: float = 0.05
) -> MatrixTx:
    """Compat alias: two-sided `nystrom_both` + spectral normalization."""
    return MatrixTx(
        spec_norm(), metric=nystrom_both(rank=rank, beta=curv_beta, ridge=ridge)
    )


def scale_newton(
    *,
    rank: int = 8,
    steps: int = 5,
    ada_ns: bool = False,
    curv_beta: float = 0.9,
    ridge: float = 0.05,
) -> MatrixTx:
    """Compat alias: input-side `nystrom_left` (Newton--Muon) + Polar Express."""
    return MatrixTx(
        polar(steps=steps),
        metric=nystrom_left(rank=rank, beta=curv_beta, ridge=ridge),
        ada_beta=curv_beta if ada_ns else None,
    )


def scale_rmt(*, rank: int = 8) -> MatrixTx:
    """Compat alias: RMT spiked polar (`spiked_polar(rank, bulk='floor')`)."""
    return MatrixTx(spiked_polar(rank=rank, bulk="floor"))


def scale_relfaml(
    *, rank: int = 8, curv_beta: float = 0.9, secant_alpha: float = 0.0, **kw: float
) -> MatrixTx:
    """Compat alias: Relativistic FAML (`secant + rms_equil + spiked_polar(cut)`)."""
    alpha = float(kw.pop("secant", secant_alpha))
    if kw:
        raise TypeError(f"unexpected keyword argument(s): {', '.join(sorted(kw))}")
    return MatrixTx(
        spiked_polar(rank=rank, bulk="cut"),
        mom=secant(beta=0.9, alpha=alpha),
        metric=rms_equil(curv_beta),
        ada_beta=curv_beta,
    )


def scale_strip(*, width: int = 16) -> MatrixTx:
    """Compat alias: Walsh--Hadamard strip polar (`hadamard_polar`)."""
    return MatrixTx(hadamard_polar(width=width))


def scale_polypolar(*, rank: int = 0, width: int = 0) -> MatrixTx:
    """Compat alias: gauged zero-lag spiked-block polar (`diag_equil + block_polar`)."""
    return MatrixTx(block_polar(rank=rank, width=width), metric=diag_equil())


__all__ = [
    "MatrixTx",
    "scale_krondiag",
    "scale_kronpolar",
    "scale_mnddiag",
    "scale_mndpolar",
    "scale_newton",
    "scale_polar",
    "scale_polya",
    "scale_polypolar",
    "scale_relfaml",
    "scale_rmt",
    "scale_strip",
]
