"""Explicit Optax-style parameter-group partitioning (`partition`, `adam`, heads)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .matrix import MatrixTx
from .stages import SpectralTx

EmbedKindName = Literal["adam", "col_scale", "row_norm", "tied_lmo"]
NormKindName = Literal["adam", "gated", "vec_norm"]

_EMBED_MAP: dict[str, EmbedKindName] = {
    "adam": "adam",
    "col_scale": "col_scale",
    "row_norm": "row_norm",
    "tied_lmo": "tied_lmo",
}
_NORM_MAP: dict[str, NormKindName] = {
    "adam": "adam",
    "gated": "gated",
    "gated_norm": "gated",
    "vec_norm": "vec_norm",
}


def _pos(val: float, label: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"{label} must be finite and > 0, got {val}")
    return f


def _nonneg(val: float, label: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f < 0.0:
        raise ValueError(f"{label} must be finite and >= 0, got {val}")
    return f


def _beta(val: float) -> float:
    f = float(val)
    if not np.isfinite(f) or not (0.0 <= f < 1.0):
        raise ValueError(f"beta must be finite and in [0, 1), got {val}")
    return f


@dataclass(frozen=True)
class HeadTx:
    """Unified head transform (`adam`) usable in both `embed=` and `norms=`."""

    kind: Literal["adam"] = "adam"
    beta: float | None = None
    decay: float | None = None
    lr: float | None = None

    def __post_init__(self) -> None:
        if self.kind != "adam":
            raise ValueError(f"unsupported unified head kind {self.kind!r}")
        if self.beta is not None:
            _beta(self.beta)
        if self.decay is not None:
            _nonneg(self.decay, "decay")
        if self.lr is not None:
            _nonneg(self.lr, "lr")


@dataclass(frozen=True)
class EmbedTx:
    """Explicit embedding/readout transform with optional per-group controls."""

    kind: EmbedKindName
    cap: float = 0.0
    beta: float = 0.9
    ridge: float = 0.01
    decay: float | None = None
    lr: float | None = None
    beta_set: bool = False

    def __post_init__(self) -> None:
        norm = _EMBED_MAP.get(self.kind)
        if norm is None:
            raise ValueError(f"unsupported embed transform {self.kind!r}")
        if norm != self.kind:
            object.__setattr__(self, "kind", norm)
        if norm == "tied_lmo":
            _pos(self.cap, "tied_lmo cap")
        elif self.cap != 0.0:
            raise ValueError(f"embed transform {norm!r} does not accept cap={self.cap}")
        _beta(self.beta)
        _pos(self.ridge, "embed ridge")
        if self.decay is not None:
            _nonneg(self.decay, "embed decay")
        if self.lr is not None:
            _nonneg(self.lr, "embed lr")


@dataclass(frozen=True)
class NormTx:
    """Explicit 1D norm, bias, and site-control transform with per-group controls."""

    kind: NormKindName
    beta: float | None = None
    decay: float | None = None
    lr: float | None = None

    def __post_init__(self) -> None:
        norm = _NORM_MAP.get(self.kind)
        if norm is None:
            raise ValueError(f"unsupported norm transform {self.kind!r}")
        if norm != self.kind:
            object.__setattr__(self, "kind", norm)
        if self.beta is not None:
            _beta(self.beta)
        if self.decay is not None:
            _nonneg(self.decay, "norm decay")
        if self.lr is not None:
            _nonneg(self.lr, "norm lr")


def _coercemat(item: MatrixTx | SpectralTx) -> MatrixTx:
    if isinstance(item, MatrixTx):
        return item
    if isinstance(item, SpectralTx):
        ada = 0.9 if (item.kind == "spiked_polar" and item.bulk == "cut") else None
        return MatrixTx(item, ada_beta=ada)
    raise TypeError(
        f"matrix group requires MatrixTx, SpectralTx, or chain(...), got {type(item)!r}"
    )


def _coerceemb(item: EmbedTx | HeadTx | SpectralTx | MatrixTx) -> EmbedTx:
    if isinstance(item, EmbedTx):
        return item
    if isinstance(item, HeadTx):
        return EmbedTx(
            "adam",
            beta=0.8 if item.beta is None else item.beta,
            decay=item.decay,
            lr=item.lr,
            beta_set=item.beta is not None,
        )
    if isinstance(item, SpectralTx) and item.kind == "col_scale":
        return EmbedTx("col_scale", beta=item.beta, ridge=item.ridge, beta_set=True)
    if (
        isinstance(item, MatrixTx)
        and item.spectral.kind == "col_scale"
        and item.metric.kind == "identity"
    ):
        return EmbedTx(
            "col_scale",
            beta=item.spectral.beta,
            ridge=item.spectral.ridge,
            decay=item.decay,
            lr=item.lr,
            beta_set=True,
        )
    raise TypeError(
        "embed requires adam(), row_norm(), tied_lmo(), or col_scale(), "
        f"got {type(item)!r}"
    )


def _coercenorm(item: NormTx | HeadTx) -> NormTx:
    if isinstance(item, NormTx):
        return item
    if isinstance(item, HeadTx):
        return NormTx("adam", beta=item.beta, decay=item.decay, lr=item.lr)
    raise TypeError(
        f"norms requires adam(), vec_norm(), or gated_norm(), got {type(item)!r}"
    )


@dataclass(frozen=True)
class GroupPartition:
    """Explicit per-parameter-group transform partition (`optax.partition`)."""

    trunk: MatrixTx
    embed: EmbedTx
    norms: NormTx
    experts: MatrixTx | None = None

    def __post_init__(self) -> None:
        tr = _coercemat(self.trunk)
        em = _coerceemb(self.embed)
        nm = _coercenorm(self.norms)
        ex = None if self.experts is None else _coercemat(self.experts)
        if tr is not self.trunk:
            object.__setattr__(self, "trunk", tr)
        if em is not self.embed:
            object.__setattr__(self, "embed", em)
        if nm is not self.norms:
            object.__setattr__(self, "norms", nm)
        if ex is not self.experts:
            object.__setattr__(self, "experts", ex)
        if ex is not None and not ex.supports_batched:
            raise ValueError(
                f"experts metric {ex.metric.kind!r} requires per-matrix activations "
                "and is unsupported on batched MoE experts"
            )


def adam() -> HeadTx:
    """Unified gated AdamW head transform usable in both `embed=` and `norms=`."""
    return HeadTx("adam")


def row_norm() -> EmbedTx:
    """[BAUX-experimental] Stateless damped row-wise RMS normalization (0 var state)."""
    return EmbedTx("row_norm")


def tied_lmo(cap: float) -> EmbedTx:
    """Spectral-capped tied LMO embedding transform (requires `cap > 0`)."""
    return EmbedTx("tied_lmo", cap=float(cap))


def vec_norm() -> NormTx:
    """[BAUX-experimental] Stateless damped 1D element normalization (0 var state)."""
    return NormTx("vec_norm")


def gated_norm() -> NormTx:
    """Dense stateless 1D norm update transform (`gated_norm`)."""
    return NormTx("gated")


def embed_adam() -> EmbedTx:
    """Compat alias: gated AdamW transform for tied embeddings (`mHC4`)."""
    return EmbedTx("adam", beta=0.8)


def embed_polya(*, beta: float = 0.9, ridge: float = 0.01) -> EmbedTx:
    """Compat alias: deterministic diagonal column-precision scaling (`col_scale`)."""
    return EmbedTx("col_scale", beta=float(beta), ridge=float(ridge), beta_set=True)


def embed_rowpoly() -> EmbedTx:
    """Compat alias for `row_norm()`."""
    return row_norm()


def embed_tiedlmo(cap: float) -> EmbedTx:
    """Compat alias for `tied_lmo(cap)`."""
    return tied_lmo(cap)


def norm_adam() -> NormTx:
    """Compat alias: gated AdamW transform for 1D norms/biases/site controls."""
    return NormTx("adam")


def norm_gated() -> NormTx:
    """Compat alias for `gated_norm()`."""
    return gated_norm()


def norm_pvec() -> NormTx:
    """Compat alias for `vec_norm()`."""
    return vec_norm()


def apply_head(
    head: HeadTx | EmbedTx | NormTx,
    *,
    beta: float | None = None,
    decay: float | None = None,
    lr: float | None = None,
) -> HeadTx | EmbedTx | NormTx:
    """Attach per-group `beta`/`decay`/`lr` controls onto a non-matrix head."""
    out = head
    if beta is not None:
        if isinstance(out, EmbedTx):
            out = replace(out, beta=beta, beta_set=True)
        else:
            out = replace(out, beta=beta)
    if decay is not None:
        out = replace(out, decay=decay)
    if lr is not None:
        out = replace(out, lr=lr)
    return out


MatInput = MatrixTx | SpectralTx
EmbedInput = EmbedTx | HeadTx | SpectralTx | MatrixTx
NormInput = NormTx | HeadTx


def partition(
    *,
    trunk: MatInput,
    embed: EmbedInput,
    norms: NormInput,
    experts: MatInput | None = None,
) -> GroupPartition:
    """Partition model parameters into explicit per-group update transforms."""
    return GroupPartition(
        trunk=_coercemat(trunk),
        embed=_coerceemb(embed),
        norms=_coercenorm(norms),
        experts=None if experts is None else _coercemat(experts),
    )


__all__ = [
    "EmbedInput",
    "EmbedKindName",
    "EmbedTx",
    "GroupPartition",
    "HeadTx",
    "MatInput",
    "NormInput",
    "NormKindName",
    "NormTx",
    "adam",
    "apply_head",
    "embed_adam",
    "embed_polya",
    "embed_rowpoly",
    "embed_tiedlmo",
    "gated_norm",
    "norm_adam",
    "norm_gated",
    "norm_pvec",
    "partition",
    "row_norm",
    "tied_lmo",
    "vec_norm",
]
