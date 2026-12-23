"""Declarative optimizer and learning-rate schedule specifications."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, TypedDict, Unpack

import numpy as np

from .ffi import _ext

ScheduleKind = Literal["wsd", "cosine", "wsqd"]
OptModeName = Literal[
    "polar",
    "hadamard_polar",
    "block_polar",
    "spiked_polar",
    "secant_spiked",
    "nystrom_left",
    "nystrom_polar",
    "equil_polar",
    "equil_diag",
    "nystrom_diag",
    "col_scale",
]
PullModeName = Literal["backprop", "kacz", "eki"]
ExpertOptName = Literal["auto", "match", "col_scale", "polar"]
EmbedOptName = Literal["auto", "adam", "col_scale", "row_norm", "tied_lmo"]
NormOptName = Literal["auto", "adam", "gated", "vec_norm"]
DTypeName = Literal["f32", "bf16", "f16"]
DeviceName = Literal["auto", "metal", "cuda", "cpu"]
RecipeName = Literal["separate", "fuse", "sink", "auto"]

OPT_MODES: tuple[str, ...] = (
    "polar",
    "hadamard_polar",
    "block_polar",
    "spiked_polar",
    "secant_spiked",
    "nystrom_left",
    "nystrom_polar",
    "equil_polar",
    "equil_diag",
    "nystrom_diag",
    "col_scale",
)
PULL_MODES: tuple[str, ...] = ("backprop", "kacz", "eki")
EXPERT_OPTS: tuple[str, ...] = ("auto", "match", "col_scale", "polar")
EMBED_OPTS: tuple[str, ...] = ("auto", "adam", "col_scale", "row_norm", "tied_lmo")
NORM_OPTS: tuple[str, ...] = ("auto", "adam", "gated", "vec_norm")
DTYPE_NAMES: tuple[str, ...] = ("f32", "bf16", "f16")
RECIPE_NAMES: tuple[str, ...] = ("separate", "fuse", "sink", "auto")
SCHED_NAMES: tuple[str, ...] = ("wsd", "cosine", "wsqd")

_OPT_MODES = frozenset(OPT_MODES)
_PULL_MODES = frozenset(PULL_MODES)
_EXPERT_OPTS = frozenset(EXPERT_OPTS)
_EMBED_OPTS = frozenset(EMBED_OPTS)
_NORM_OPTS = frozenset(NORM_OPTS)
_DTYPES = frozenset(DTYPE_NAMES)
_RECIPES = frozenset(RECIPE_NAMES)


def _checkgroup(
    expert_opt: str, embed_opt: str, norm_opt: str
) -> tuple[ExpertOptName, EmbedOptName, NormOptName]:
    ex = str(expert_opt).strip().lower()
    if ex not in _EXPERT_OPTS:
        raise ValueError(
            f"unsupported expert_opt {expert_opt!r}; "
            f"expected one of {sorted(_EXPERT_OPTS)}"
        )
    em = str(embed_opt).strip().lower()
    if em not in _EMBED_OPTS:
        raise ValueError(
            f"unsupported embed_opt {embed_opt!r}; "
            f"expected one of {sorted(_EMBED_OPTS)}"
        )
    nm = str(norm_opt).strip().lower()
    if nm not in _NORM_OPTS:
        raise ValueError(
            f"unsupported norm_opt {norm_opt!r}; expected one of {sorted(_NORM_OPTS)}"
        )
    return ex, em, nm  # type: ignore[return-value]


def _checkrecipe(recipe: str) -> RecipeName:
    val = str(recipe).strip().lower()
    if val not in _RECIPES:
        raise ValueError(
            f"unsupported recipe {recipe!r}; "
            "expected 'separate', 'fuse', 'sink', or 'auto'"
        )
    return val  # type: ignore[return-value]


def _posfloat(val: float, label: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"{label} must be finite and > 0, got {val}")
    return f


def _nonneg(val: float, label: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f < 0.0:
        raise ValueError(f"{label} must be finite and >= 0, got {val}")
    return f


def _normpull(pull: str) -> PullModeName:
    val = str(pull).strip().lower()
    if val not in ("backprop", "kacz", "eki"):
        raise ValueError(
            f"unsupported pull {pull!r}; expected 'backprop', 'kacz', or 'eki'"
        )
    return val  # type: ignore[return-value]


def _checkopt(
    mode: str,
    pull: str,
    dtype: str,
    momentum: float,
    bounds: tuple[int, int, int, int, int],
) -> tuple[PullModeName, float]:
    if mode not in _OPT_MODES:
        raise ValueError(
            f"unsupported mode {mode!r}; expected one of {sorted(_OPT_MODES)}"
        )
    norm_pull = _normpull(pull)
    if dtype not in _DTYPES:
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected 'f32', 'bf16', or 'f16'"
        )
    m = float(momentum)
    if not np.isfinite(m) or not (0.0 <= m < 1.0):
        raise ValueError(f"boep momentum must be in [0, 1), got {momentum}")
    kron_rank, strip_width, polar_steps, kacz_rows, kacz_iters = bounds
    # `0` selects automatic `O(log D)` sizing on both knobs.
    if not (0 <= kron_rank <= 32):
        raise ValueError(f"kron_rank must be in 0..=32, got {kron_rank}")
    if strip_width != 0 and not (4 <= strip_width <= 32):
        raise ValueError(f"strip_width must be 0 or in 4..=32, got {strip_width}")
    # Polar Express has 5 polynomials (POLAR in muon.rs); reject out-of-range.
    if not (1 <= polar_steps <= 5):
        raise ValueError(f"polar_steps must be in 1..=5, got {polar_steps}")
    if kacz_rows < 1 or kacz_iters < 0:
        raise ValueError(
            f"kacz_rows must be >= 1 and kacz_iters >= 0, got {kacz_rows}, {kacz_iters}"
        )
    return norm_pull, m


@dataclass(frozen=True)
class Schedule:
    """Callable learning-rate schedule evaluated in Rust (`schedule(step, total)`)."""

    kind: ScheduleKind = "wsd"
    warmup_frac: float = 0.03
    decay_frac: float = 0.20
    warmup: int = 32
    t0: float = 512.0

    def __post_init__(self) -> None:
        if self.kind not in ("wsd", "cosine", "wsqd"):
            raise ValueError(f"unknown schedule kind {self.kind!r}")
        _nonneg(self.warmup_frac, "warmup_frac")
        _nonneg(self.decay_frac, "decay_frac")
        if self.warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {self.warmup}")
        _posfloat(self.t0, "t0")

    def __call__(self, step_idx: int, total_steps: int) -> float:
        """Evaluate normalized learning-rate multiplier in `[0, 1]`."""
        step, total = int(step_idx), int(total_steps)
        if step < 0 or total < 0:
            raise ValueError(
                f"step_idx and total_steps must be >= 0, got {step_idx}, {total_steps}"
            )
        return float(
            _ext().schedule_eta(
                self.kind,
                max(step, 1),
                max(total, 1),
                float(self.warmup_frac),
                float(self.decay_frac),
                int(self.warmup),
                float(self.t0),
            )
        )


def warmup_decay(*, warmup: float = 0.03, decay: float = 0.20) -> Schedule:
    """Constant-plateau WSD schedule with `1 - sqrt` cooldown (`[HBK+24]`)."""
    return Schedule(kind="wsd", warmup_frac=float(warmup), decay_frac=float(decay))


def cosine_decay() -> Schedule:
    """Cosine annealing schedule decaying from `1.0` to `0.10`."""
    return Schedule(kind="cosine")


def sqrt_decay(*, warmup: int = 32, t0: float = 512.0, decay: float = 0.15) -> Schedule:
    """Horizon-free shifted inverse-sqrt schedule (`sqrt(t0 / (t + t0))`)."""
    return Schedule(
        kind="wsqd", warmup=int(warmup), t0=float(t0), decay_frac=float(decay)
    )


@dataclass(frozen=True)
class Optimizer:
    """Immutable unified-IR optimizer configuration (`opt | schedule`)."""

    mode: OptModeName
    lr: float
    lr_embed: float
    decay: float
    momentum: float
    schedule: Schedule
    ridge: float = 0.05
    pull: PullModeName = "backprop"
    dtype: DTypeName = "bf16"
    kron_rank: int = 8
    strip_width: int = 16
    polar_steps: int = 5
    tied_cap: float = 0.0
    ada_ns: bool = False
    kacz_rows: int = 16
    kacz_iters: int = 0
    kacz_vel: float = 0.0
    metric_gs: bool = False
    secant: float = 0.0
    expert_opt: ExpertOptName = "auto"
    embed_opt: EmbedOptName = "auto"
    norm_opt: NormOptName = "auto"
    recipe: RecipeName = "fuse"

    def __or__(self, other: Schedule) -> Optimizer:
        if not isinstance(other, Schedule):
            return NotImplemented
        return replace(self, schedule=other)


class _BoepKw(TypedDict, total=False):
    mode: OptModeName
    lr: float
    lr_embed: float
    ridge: float
    decay: float
    momentum: float
    pull: PullModeName
    expert_opt: ExpertOptName
    embed_opt: EmbedOptName
    norm_opt: NormOptName
    dtype: DTypeName
    kron_rank: int
    strip_width: int
    polar_steps: int
    tied_cap: float
    ada_ns: bool
    kacz_rows: int
    kacz_iters: int
    kacz_vel: float
    metric_gs: bool
    secant: float
    recipe: RecipeName
    schedule: Schedule | None


class _MuonKw(TypedDict, total=False):
    lr: float
    lr_embed: float
    decay: float
    momentum: float
    dtype: DTypeName
    polar_steps: int
    tied_cap: float
    ada_ns: bool
    recipe: RecipeName
    schedule: Schedule | None


_BOEP_KEYS = frozenset(_BoepKw.__annotations__)
_MUON_KEYS = frozenset(_MuonKw.__annotations__)


def _bsched(kw: _BoepKw) -> Schedule:
    schedule = kw.get("schedule")
    sched = warmup_decay() if schedule is None else schedule
    if not isinstance(sched, Schedule):
        raise TypeError(f"expected Schedule, got {type(sched)!r}")
    return sched


_DEF_LR = 0.0025
_DEF_ELR = 0.008
_DEF_RIDGE = 0.05
_DEF_DECAY = 0.01
_DEF_MOM = 0.9
_DEF_MODE: OptModeName = "nystrom_left"
_DEF_PULL: PullModeName = "backprop"
_DEF_DTYPE: DTypeName = "bf16"
_DEF_RECIPE: RecipeName = "fuse"


def _bvals(kw: _BoepKw) -> tuple[float, float, float, float]:
    return (
        _posfloat(kw.get("lr", _DEF_LR), "lr"),
        _posfloat(kw.get("lr_embed", _DEF_ELR), "lr_embed"),
        _posfloat(kw.get("ridge", _DEF_RIDGE), "ridge"),
        _nonneg(kw.get("decay", _DEF_DECAY), "decay"),
    )


def _btail(kw: _BoepKw) -> tuple[float, float, float]:
    return (
        _nonneg(kw.get("tied_cap", 0.0), "tied_cap"),
        _nonneg(kw.get("kacz_vel", 0.0), "kacz_vel"),
        _nonneg(kw.get("secant", 0.0), "secant"),
    )


def boep(**kw: Unpack[_BoepKw]) -> Optimizer:
    """Unified-IR metric-pullback / BO-EP optimizer configuration."""
    bad = set(kw) - _BOEP_KEYS
    if bad:
        raise TypeError(f"boep() got unexpected keyword arguments: {sorted(bad)}")
    mode: OptModeName = kw.get("mode", _DEF_MODE)
    pull: PullModeName = kw.get("pull", _DEF_PULL)
    dtype: DTypeName = kw.get("dtype", _DEF_DTYPE)
    ex, em, nm = _checkgroup(
        kw.get("expert_opt", "auto"),
        kw.get("embed_opt", "auto"),
        kw.get("norm_opt", "auto"),
    )
    b = (
        int(kw.get("kron_rank", 8)),
        int(kw.get("strip_width", 16)),
        int(kw.get("polar_steps", 5)),
        int(kw.get("kacz_rows", 16)),
        int(kw.get("kacz_iters", 0)),
    )
    norm_pull, m = _checkopt(mode, pull, dtype, kw.get("momentum", _DEF_MOM), b)
    recipe = _checkrecipe(kw.get("recipe", _DEF_RECIPE))
    v = _bvals(kw)
    t = _btail(kw)
    return Optimizer(
        mode=mode,
        lr=v[0],
        lr_embed=v[1],
        ridge=v[2],
        decay=v[3],
        momentum=m,
        schedule=_bsched(kw),
        pull=norm_pull,
        dtype=dtype,
        kron_rank=b[0],
        strip_width=b[1],
        polar_steps=b[2],
        tied_cap=t[0],
        ada_ns=bool(kw.get("ada_ns", False)),
        kacz_rows=b[3],
        kacz_iters=b[4],
        kacz_vel=t[1],
        metric_gs=bool(kw.get("metric_gs", False)),
        secant=t[2],
        expert_opt=ex,
        embed_opt=em,
        norm_opt=nm,
        recipe=recipe,
    )


def muon(**kw: Unpack[_MuonKw]) -> Optimizer:
    """Polar Express spectral-orthogonalization baseline on the unified BO-EP IR."""
    bad = set(kw) - _MUON_KEYS
    if bad:
        raise TypeError(f"muon() got unexpected keyword arguments: {sorted(bad)}")
    return boep(
        mode="polar",
        lr=kw.get("lr", 0.0025),
        lr_embed=kw.get("lr_embed", 0.004),
        ridge=0.05,
        decay=kw.get("decay", 0.01),
        momentum=kw.get("momentum", 0.95),
        pull="backprop",
        dtype=kw.get("dtype", "bf16"),
        polar_steps=kw.get("polar_steps", 5),
        tied_cap=kw.get("tied_cap", 0.0),
        ada_ns=kw.get("ada_ns", False),
        recipe=kw.get("recipe", "fuse"),
        schedule=kw.get("schedule"),
    )
