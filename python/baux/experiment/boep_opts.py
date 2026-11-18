"""Validated unified-IR pretraining optimizer option types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np

BoepArch = Literal["dense", "mhc4"]
BoepSchedule = Literal["wsd", "cosine", "wsqd"]
BoepMode = Literal[
    "polar",
    "rmt-polar",
    "newton-polar",
    "kron-polar",
    "mnd-polar",
    "mnd-diag",
    "kron-diag",
    "polya",
]
BoepPull = Literal["expect", "kacz"]
BoepDtype = Literal["f32", "bf16", "f16"]


class BoepKw(TypedDict, total=False):
    """Keyword arguments for `baux.experiment.boep`."""

    arch: BoepArch
    lr: float
    lr_embed: float
    ridge: float
    decay: float
    momentum: float
    schedule: BoepSchedule
    mode: BoepMode
    pull: BoepPull
    dtype: BoepDtype
    skip_batches: int
    kron_rank: int
    polar_steps: int
    tied_cap: float
    ada_ns: bool
    kacz_iters: int
    kacz_vel: float
    metric_gs: bool
    shortlist_k: int
    keep_checkpoints: int
    skip_checks: bool
    schedule_path: str


@dataclass(frozen=True)
class BoepOpts:
    """Validated unified-IR pretraining optimizer options."""

    arch: BoepArch = "mhc4"
    lr: float = 0.0025
    lr_embed: float = 0.008
    ridge: float = 0.05
    decay: float = 0.01
    momentum: float = 0.9
    schedule: BoepSchedule = "wsd"
    mode: BoepMode = "newton-polar"
    pull: BoepPull = "expect"
    dtype: BoepDtype = "bf16"
    skip_batches: int = 2
    kron_rank: int = 8
    polar_steps: int = 5
    tied_cap: float = 0.0
    ada_ns: bool = False
    kacz_iters: int = 0
    kacz_vel: float = 0.0
    metric_gs: bool = False
    shortlist_k: int = 8
    keep_checkpoints: int = 0
    skip_checks: bool = False
    schedule_path: str = ""

    def __post_init__(self) -> None:
        for label, val in (
            ("lr", self.lr),
            ("lr_embed", self.lr_embed),
            ("ridge", self.ridge),
        ):
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"boep {label} must be finite and positive, got {val}")
        for label, val in (
            ("decay", self.decay),
            ("tied_cap", self.tied_cap),
            ("kacz_vel", self.kacz_vel),
        ):
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"boep {label} must be finite and >= 0, got {val}")
        if not np.isfinite(self.momentum) or not (0.0 <= self.momentum < 1.0):
            raise ValueError(f"boep momentum must be in [0, 1), got {self.momentum}")
        for label, val, allowed in (
            ("arch", self.arch, ("dense", "mhc4")),
            ("schedule", self.schedule, ("wsd", "cosine", "wsqd")),
            (
                "mode",
                self.mode,
                (
                    "polar",
                    "rmt-polar",
                    "newton-polar",
                    "kron-polar",
                    "mnd-polar",
                    "mnd-diag",
                    "kron-diag",
                    "polya",
                ),
            ),
            ("pull", self.pull, ("expect", "kacz")),
            ("dtype", self.dtype, ("f32", "bf16", "f16")),
        ):
            if val not in allowed:
                raise ValueError(f"unsupported boep {label} {val!r}")
        if self.skip_batches < 0:
            raise ValueError("boep skip_batches must be >= 0")
        if not (1 <= self.kron_rank <= 32):
            raise ValueError("boep kron_rank must be in 1..=32")
        if not (1 <= self.polar_steps <= 5):
            raise ValueError("boep polar_steps must be in 1..=5")
        if self.kacz_iters < 0:
            raise ValueError("boep kacz_iters must be >= 0")
        if self.shortlist_k <= 0:
            raise ValueError("boep shortlist_k must be >= 1")
        if self.keep_checkpoints < 0:
            raise ValueError("boep keep_checkpoints must be >= 0")


__all__ = [
    "BoepArch",
    "BoepDtype",
    "BoepKw",
    "BoepMode",
    "BoepOpts",
    "BoepPull",
    "BoepSchedule",
]
