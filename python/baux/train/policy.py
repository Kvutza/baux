"""Stage-4 post-conditioners, step controls, and explicit guard/prox policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

ProxKind = Literal["clamp", "sign", "relu", "none"]


def _nonneg(val: float, name: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val}")
    return f


def _pos(val: float, name: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val}")
    return f


def _beta(val: float, name: str) -> float:
    f = float(val)
    if not np.isfinite(f) or not (0.0 <= f < 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1), got {val}")
    return f


@dataclass(frozen=True)
class PostTx:
    """Stage-4 modifier: `ada_scale`, `tangent_proj`, or `weight_decay`."""

    ada_beta: float | None = None
    tangent_proj: bool | None = None
    decay: float | None = None

    def __post_init__(self) -> None:
        if self.ada_beta is not None:
            _beta(self.ada_beta, "ada_scale beta")
        if self.decay is not None:
            _nonneg(self.decay, "decay")


@dataclass(frozen=True)
class LrTx:
    """Per-group or top-level learning-rate scaling (`scale_lr`)."""

    lr: float
    lr_embed: float | None = None

    def __post_init__(self) -> None:
        _nonneg(self.lr, "lr")
        if self.lr_embed is not None:
            _nonneg(self.lr_embed, "lr_embed")


@dataclass(frozen=True)
class GuardTx:
    """Explicit step-size reliability guard hyperparameters (`GuardCfg`)."""

    beta: float = 0.9
    spike: float = 2.5
    floor: float = 0.5

    def __post_init__(self) -> None:
        _beta(self.beta, "guard beta")
        _pos(self.spike, "guard spike")
        fl = float(self.floor)
        if not np.isfinite(fl) or not (0.0 < fl <= 1.0):
            raise ValueError(f"guard floor must be in (0, 1], got {self.floor}")


@dataclass(frozen=True)
class ProxTx:
    """Explicit composite Moreau proximal policy (`ProxPolicy`)."""

    kind: ProxKind = "clamp"
    gamma: float = 1.0
    gp: float = 4.0
    tau: float = 0.15

    def __post_init__(self) -> None:
        if self.kind not in ("clamp", "sign", "relu", "none"):
            raise ValueError(f"unsupported prox kind {self.kind!r}")
        if self.kind != "none":
            _pos(self.gamma, "prox gamma")
            _pos(self.gp, "prox gp")
            _pos(self.tau, "prox tau")


def ada_scale(beta: float = 0.9) -> PostTx:
    """Stage 4: adaptive Frobenius scale denominator (`AdaNs`)."""
    return PostTx(ada_beta=float(beta))


def tangent_proj() -> PostTx:
    """Stage 4: metric Gram--Schmidt radial tangent projection (`emit_mgs`)."""
    return PostTx(tangent_proj=True)


def weight_decay(decay: float = 0.01) -> PostTx:
    """Stage 4: decoupled weight decay (per-group or top-level default)."""
    return PostTx(decay=float(decay))


def scale_lr(lr: float, *, embed: float | None = None) -> LrTx:
    """Configure per-group learning rate (or top-level default + optional `embed`)."""
    return LrTx(lr=float(lr), lr_embed=None if embed is None else float(embed))


def step_guard(beta: float = 0.9, spike: float = 2.5, floor: float = 0.5) -> GuardTx:
    """Explicitly configure `GuardCfg` step-size reliability guard."""
    return GuardTx(beta=float(beta), spike=float(spike), floor=float(floor))


def prox_clamp(gamma: float = 1.0, gp: float = 4.0, tau: float = 0.15) -> ProxTx:
    """Explicitly enable Moreau `Clamp` proximal step policy on `mHC4`."""
    return ProxTx("clamp", gamma=float(gamma), gp=float(gp), tau=float(tau))


def no_prox() -> ProxTx:
    """Explicitly disable Moreau proximal step policy (`ProxPolicy::none`)."""
    return ProxTx("none")


DecayTx = PostTx

__all__ = [
    "DecayTx",
    "GuardTx",
    "LrTx",
    "PostTx",
    "ProxKind",
    "ProxTx",
    "ada_scale",
    "no_prox",
    "prox_clamp",
    "scale_lr",
    "step_guard",
    "tangent_proj",
    "weight_decay",
]
