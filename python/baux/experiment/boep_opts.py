"""Validated unified-IR pretraining optimizer option types."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from typing import Any, Literal, TypedDict, cast

import numpy as np

from ..train.optim import (
    DTYPE_NAMES,
    EMBED_OPTS,
    EXPERT_OPTS,
    NORM_OPTS,
    OPT_MODES,
    PULL_MODES,
    RECIPE_NAMES,
    SCHED_NAMES,
    DTypeName,
    EmbedOptName,
    ExpertOptName,
    NormOptName,
    OptModeName,
    PullModeName,
    RecipeName,
    ScheduleKind,
)
from ..train.tx import OptSpec

BoepArch = Literal["dense", "mhc4"]
BoepSchedule = ScheduleKind
BoepMode = OptModeName
BoepPull = PullModeName
BoepDtype = DTypeName
BoepRecipe = RecipeName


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
    expert_opt: ExpertOptName
    embed_opt: EmbedOptName
    norm_opt: NormOptName
    dtype: BoepDtype
    skip_batches: int
    kron_rank: int
    strip_width: int
    polar_steps: int
    tied_cap: float
    ada_ns: bool
    kacz_iters: int
    kacz_vel: float
    metric_gs: bool
    secant: float
    shortlist_k: int
    keep_checkpoints: int
    skip_checks: bool
    schedule_path: str
    recipe: BoepRecipe
    history_path: str
    opt_spec: OptSpec | None


_CHOICES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("arch", ("dense", "mhc4")),
    ("schedule", SCHED_NAMES),
    ("mode", OPT_MODES),
    ("pull", PULL_MODES),
    ("expert_opt", EXPERT_OPTS),
    ("embed_opt", EMBED_OPTS),
    ("norm_opt", NORM_OPTS),
    ("dtype", DTYPE_NAMES),
    ("recipe", RECIPE_NAMES),
)
_NONNEG_INTS = ("skip_batches", "kacz_iters", "shortlist_k", "keep_checkpoints")
_INTBOUNDS = (("kron_rank", 1, 32), ("strip_width", 4, 32), ("polar_steps", 1, 5))


def _checkfloats(opts: BoepOpts) -> None:
    for label, val in (
        ("lr", opts.lr),
        ("lr_embed", opts.lr_embed),
        ("ridge", opts.ridge),
    ):
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"boep {label} must be finite and positive, got {val}")
    for label, val in (
        ("decay", opts.decay),
        ("tied_cap", opts.tied_cap),
        ("kacz_vel", opts.kacz_vel),
        ("secant", opts.secant),
    ):
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"boep {label} must be finite and >= 0, got {val}")
    if not np.isfinite(opts.momentum) or not (0.0 <= opts.momentum < 1.0):
        raise ValueError(f"boep momentum must be in [0, 1), got {opts.momentum}")


def _checkchoices(opts: BoepOpts) -> None:
    for label, allowed in _CHOICES:
        val = getattr(opts, label)
        if val not in allowed:
            raise ValueError(f"unsupported boep {label} {val!r}")


def _checkints(opts: BoepOpts) -> None:
    for label in _NONNEG_INTS:
        if getattr(opts, label) < 0:
            raise ValueError(f"boep {label} must be >= 0")
    for label, lo, hi in _INTBOUNDS:
        if not (lo <= getattr(opts, label) <= hi):
            raise ValueError(f"boep {label} must be in {lo}..={hi}")


def _defaults(cls: type) -> dict[str, Any]:
    return {
        f.name: f.default for f in fields(cast("Any", cls)) if f.default is not MISSING
    }


def parse_boep(opts: BoepKw) -> BoepOpts:
    """Build a validated `BoepOpts` from keyword arguments."""
    defaults = _defaults(BoepOpts)
    unknown = sorted(set(opts) - set(defaults))
    if unknown:
        raise ValueError(f"unknown boep option(s): {', '.join(unknown)}")
    values: dict[str, Any] = {**defaults, **opts}
    coerced: dict[str, Any] = {}
    for name, default in defaults.items():
        val = values[name]
        if isinstance(default, bool):
            coerced[name] = bool(val)
        elif isinstance(default, int):
            coerced[name] = int(val)
        elif isinstance(default, float):
            coerced[name] = float(val)
        elif isinstance(default, str):
            coerced[name] = str(val)
        else:
            coerced[name] = val
    return BoepOpts(**coerced)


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
    mode: BoepMode = "nystrom_left"
    pull: BoepPull = "backprop"
    expert_opt: ExpertOptName = "auto"
    embed_opt: EmbedOptName = "auto"
    norm_opt: NormOptName = "auto"
    dtype: BoepDtype = "bf16"
    skip_batches: int = 2
    kron_rank: int = 8
    strip_width: int = 16
    polar_steps: int = 5
    tied_cap: float = 0.0
    ada_ns: bool = False
    kacz_iters: int = 0
    kacz_vel: float = 0.0
    metric_gs: bool = False
    secant: float = 0.0
    shortlist_k: int = 8
    keep_checkpoints: int = 0
    skip_checks: bool = False
    schedule_path: str = ""
    recipe: BoepRecipe = "fuse"
    history_path: str = ""
    opt_spec: OptSpec | None = None

    def __post_init__(self) -> None:
        if self.opt_spec is not None and not isinstance(self.opt_spec, OptSpec):
            raise TypeError(f"opt_spec must be OptSpec, got {type(self.opt_spec)!r}")
        _checkfloats(self)
        _checkchoices(self)
        _checkints(self)


__all__ = [
    "BoepArch",
    "BoepDtype",
    "BoepKw",
    "BoepMode",
    "BoepOpts",
    "BoepPull",
    "BoepRecipe",
    "BoepSchedule",
    "parse_boep",
]
