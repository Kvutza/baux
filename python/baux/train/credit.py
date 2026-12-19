"""Algebraic credit-assignment transforms (`Backprop`, `Kacz`, `Eki`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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


@dataclass(frozen=True)
class Backprop:
    """Exact reverse-mode backpropagation (`W^T` GEMMs and analytical VJPs)."""

    kind: str = "backprop"


@dataclass(frozen=True)
class Kacz:
    """`100% weight-transport-free` Dual Block Kaczmarz forward-operator pullback."""

    rows: int = 16
    iters: int = 0
    vel: float = 0.0
    spd_steps: int = 12
    ridge: float = 0.05
    deflate: bool = True

    def __post_init__(self) -> None:
        if int(self.rows) < 1:
            raise ValueError(f"kacz rows must be >= 1, got {self.rows}")
        if int(self.iters) < 0:
            raise ValueError(f"kacz iters must be >= 0, got {self.iters}")
        if int(self.spd_steps) < 1:
            raise ValueError(f"kacz spd_steps must be >= 1, got {self.spd_steps}")
        _nonneg(self.vel, "kacz vel")
        _pos(self.ridge, "kacz ridge")


@dataclass(frozen=True)
class Eki:
    """[BAUX-experimental] Derivative-free Woodbury EKI pullback (`mHC4`)."""

    rows: int = 32
    iters: int = 1
    ridge: float = 0.05

    def __post_init__(self) -> None:
        if int(self.rows) < 1:
            raise ValueError(f"eki rows must be >= 1, got {self.rows}")
        if int(self.iters) < 0:
            raise ValueError(f"eki iters must be >= 0, got {self.iters}")
        _pos(self.ridge, "eki ridge")


CreditTx = Backprop | Kacz | Eki


def backprop() -> Backprop:
    """Exact reverse-mode backpropagation credit transform."""
    return Backprop()


def kacz(
    rows: int = 16,
    *,
    iters: int = 0,
    vel: float = 0.0,
    spd_steps: int = 12,
    ridge: float = 0.05,
    deflate: bool = True,
) -> Kacz:
    """Weight-transport-free Dual Block Kaczmarz credit transform."""
    return Kacz(
        rows=int(rows),
        iters=int(iters),
        vel=float(vel),
        spd_steps=int(spd_steps),
        ridge=float(ridge),
        deflate=bool(deflate),
    )


def eki(rows: int = 32, *, iters: int = 1, ridge: float = 0.05) -> Eki:
    """[BAUX-experimental] Derivative-free Woodbury EKI credit transform."""
    return Eki(rows=int(rows), iters=int(iters), ridge=float(ridge))


__all__ = [
    "Backprop",
    "CreditTx",
    "Eki",
    "Kacz",
    "backprop",
    "eki",
    "kacz",
]
