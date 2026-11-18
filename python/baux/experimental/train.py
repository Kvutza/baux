"""Pure functional unified-IR neural training over Apple Metal 4, CUDA Tile IR, and CPU.

Declarative models (`Transformer`, `Mhc`, `Fbt`), composable optimizers (`boep`,
`muon`) and callable schedules (`warmup_decay`, `cosine_decay`, `sqrt_decay`),
pure linear-ownership transitions (`init`, `step`, `scan`, `submit`),
read-only evaluation (`loss`, `stats`, `digest`), and SafeTensors persistence
(`save`, `dumps`, `load`).
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import click
import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from .._seed import _resolveseed
from .fbt import Fbt

if TYPE_CHECKING:
    StepGuard: type[StepGuardProto]

ScheduleKind = Literal["wsd", "cosine", "wsqd"]
OptModeName = Literal[
    "polar",
    "rmt-polar",
    "newton-polar",
    "kron-polar",
    "mnd-polar",
    "mnd-diag",
    "kron-diag",
    "polya",
]
PullModeName = Literal["expect", "kacz"]
DTypeName = Literal["f32", "bf16", "f16"]
DeviceName = Literal["auto", "metal", "cuda", "cpu"]

_OPT_MODES = frozenset(
    (
        "polar",
        "rmt-polar",
        "newton-polar",
        "kron-polar",
        "mnd-polar",
        "mnd-diag",
        "kron-diag",
        "polya",
    )
)
_PULL_MODES = frozenset(("expect", "kacz"))
_DTYPES = frozenset(("f32", "bf16", "f16"))

_MetricsTuple = tuple[float, float, int, float, int]
_StatsTuple = tuple[bool, int, int, list[tuple[str, float]]]
_LayoutEntry = tuple[str, int, tuple[int, ...]]
_RawLayoutEntry = tuple[str, int, list[int]]


class _KeyLike(Protocol):
    def seed(self) -> int: ...


SeedInput = int | Generator | _KeyLike | None
Batch = tuple[ArrayLike, ArrayLike]
ScaleInput = float | Callable[[int], float] | None
CheckpointSource = str | os.PathLike[str] | bytes | bytearray | memoryview


class StepGuardProto(Protocol):
    """Immutable Rust-backed step-size reliability guard."""

    @property
    def ema_loss(self) -> float:
        """Current exponential moving average loss."""
        ...

    @property
    def scale(self) -> float:
        """Current step-size trust-region multiplier."""
        ...

    @property
    def backoffs(self) -> int:
        """Total divergence or non-finite backoffs observed."""
        ...

    def observe(self, loss: float) -> tuple[StepGuardProto, float]:
        """Pure transition returning `(next_guard, step_scale)`."""
        ...


class _PendingProto(Protocol):
    @property
    def done(self) -> bool: ...

    def wait(self) -> tuple[_ArenaProto, _MetricsTuple]: ...


class _ArenaProto(Protocol):
    @property
    def param_count(self) -> int: ...

    @property
    def seq_len(self) -> int: ...

    @property
    def step_count(self) -> int: ...

    @property
    def consumed(self) -> bool: ...

    def step(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        lr: float,
        lr_embed: float,
        eta: float = 1.0,
    ) -> tuple[_ArenaProto, _MetricsTuple]: ...

    def submit(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        lr: float,
        lr_embed: float,
        eta: float = 1.0,
    ) -> _PendingProto: ...

    def loss(
        self,
        tokens: NDArray[np.uint32],
        labels: NDArray[np.uint32],
        zero: list[str] | None = None,
    ) -> float: ...

    def stats(self) -> _StatsTuple: ...

    def save_bytes(self) -> bytes: ...

    def load_bytes(self, blob: bytes) -> _ArenaProto: ...

    def save_manager(self, root: str, keep: int) -> None: ...

    def load_manager(self, root: str, step: int | None) -> tuple[_ArenaProto, int]: ...

    def digest(self) -> str: ...

    def layout(self) -> list[_RawLayoutEntry]: ...


class _ArenaFactory(Protocol):
    def dense(
        self,
        layers: int,
        width: int,
        q_heads: int,
        kv_heads: int,
        ff_width: int,
        vocab: int,
        seq_len: int,
        seed: int,
        *,
        mode: str = "newton-polar",
        pull: str = "expect",
        dtype: str = "bf16",
        device: str = "auto",
        ridge: float = 0.05,
        momentum: float = 0.9,
        decay: float = 0.0,
        kron_rank: int = 8,
        polar_steps: int = 5,
        tied_cap: float = 0.0,
        ada_ns: bool = False,
        kacz_rows: int = 16,
        kacz_iters: int = 0,
        kacz_vel: float = 0.0,
        metric_gs: bool = False,
    ) -> _ArenaProto: ...

    def mhc(
        self,
        layers: int = 5,
        d_model: int = 512,
        q_heads: int = 8,
        kv_heads: int = 1,
        head_dim: int = 64,
        ffn_width: int = 256,
        experts: int = 64,
        top_k: int = 3,
        vocab: int = 262_144,
        context: int = 4096,
        shortlist_k: int = 8,
        seed: int = 42,
        *,
        mode: str = "newton-polar",
        pull: str = "expect",
        device: str = "auto",
        ridge: float = 0.01,
        momentum: float = 0.9,
        decay: float = 0.0,
        kacz_rows: int = 16,
        kacz_iters: int = 2,
        dtype: str = "f32",
        polar_steps: int = 5,
        kron_rank: int = 8,
    ) -> _ArenaProto: ...


class _FbtExtProto(Protocol):
    StepGuard: type[StepGuardProto]
    Arena: _ArenaFactory | None

    def schedule_eta(
        self,
        kind: str,
        round: int,
        total: int,
        warmup_frac: float = 0.03,
        decay_frac: float = 0.20,
        warmup: int = 32,
        t0: float = 512.0,
    ) -> float: ...

    def checkpoint_steps(self, root: str) -> list[int]: ...

    def rollback(self, root: str, step: int) -> list[int]: ...

    def save_states(
        self,
        items: list[tuple[str, _ArenaProto]],
        root: str,
        step: int,
        keep: int,
    ) -> None: ...

    def load_states(
        self,
        items: list[tuple[str, _ArenaProto]],
        root: str,
        step: int | None,
    ) -> list[tuple[str, _ArenaProto]]: ...


def _ext() -> _FbtExtProto:
    from .. import baux_rust

    mod = getattr(baux_rust, "fbt", None)
    if mod is None:
        raise RuntimeError("baux_rust.fbt submodule is unavailable")
    return cast("_FbtExtProto", mod)


def _arenacls() -> _ArenaFactory:
    cls = getattr(_ext(), "Arena", None)
    if cls is None:
        raise RuntimeError("baux_rust.fbt.Arena is unavailable")
    return cast("_ArenaFactory", cls)


def _u32vec(value: ArrayLike, name: str) -> NDArray[np.uint32]:
    raw = np.asarray(value)
    if raw.ndim == 0 or raw.ndim > 2:
        raise ValueError(
            f"{name} must be a 1D or 2D integer array, got shape {raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}")
    if raw.size > 0 and (int(np.min(raw)) < 0 or int(np.max(raw)) > 0xFFFF_FFFF):
        raise ValueError(f"{name} values must lie in [0, 2^32 - 1]")
    return np.ascontiguousarray(raw, dtype=np.uint32).reshape(-1)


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


@dataclass(frozen=True)
class Transformer:
    """Declarative Pre-LN SwiGLU RoPE Transformer architecture."""

    layers: int = 4
    width: int = 256
    q_heads: int = 4
    kv_heads: int = 2
    ff_width: int = 512
    vocab: int = 2048

    def __post_init__(self) -> None:
        for name in ("layers", "width", "q_heads", "kv_heads", "ff_width", "vocab"):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(
                    f"Transformer.{name} must be a positive int, got {val!r}"
                )
        if self.q_heads * 64 != self.width:
            expected = self.q_heads * 64
            raise ValueError(
                f"Transformer.width={self.width} must equal q_heads * 64 ({expected})"
            )
        if self.q_heads % self.kv_heads != 0:
            raise ValueError(
                f"Transformer.q_heads={self.q_heads} must be divisible by "
                f"kv_heads={self.kv_heads}"
            )

    @property
    def qkv_width(self) -> int:
        """Combined QKV projection output width."""
        return (self.q_heads + 2 * self.kv_heads) * 64

    @property
    def layout(self) -> tuple[_LayoutEntry, ...]:
        """Canonical `(name, offset, shape)` parameter layout."""
        d = self.width
        qkv_w = self.qkv_width
        ff = self.ff_width
        cursor = 0
        entries: list[_LayoutEntry] = []

        def add(name: str, shape: tuple[int, ...]) -> None:
            nonlocal cursor
            entries.append((name, cursor, shape))
            size = 1
            for dim in shape:
                size *= dim
            cursor += size

        add("embedding_readout", (self.vocab, d))
        for layer in range(self.layers):
            add(f"l{layer}.att_norm", (d,))
            add(f"l{layer}.qkv", (d, qkv_w))
            add(f"l{layer}.out", (d, d))
            add(f"l{layer}.ffn_norm", (d,))
            add(f"l{layer}.gate_up", (d, ff * 2))
            add(f"l{layer}.down", (ff, d))
        add("final_norm", (d,))
        return tuple(entries)

    @property
    def param_count(self) -> int:
        """Total parameter count."""
        _, off, shape = self.layout[-1]
        tail = 1
        for dim in shape:
            tail *= dim
        return off + tail


@dataclass(frozen=True)
class Mhc:
    """Declarative `mHC4` + `PISA` block-sparse attention + routed SwiGLU MoE."""

    layers: int = 5
    d_model: int = 512
    q_heads: int = 8
    kv_heads: int = 1
    head_dim: int = 64
    ffn_width: int = 256
    experts: int = 64
    top_k: int = 3
    vocab: int = 262_144
    context: int = 4096
    shortlist_k: int = 8

    def __post_init__(self) -> None:
        for name in (
            "layers",
            "d_model",
            "q_heads",
            "kv_heads",
            "head_dim",
            "ffn_width",
            "experts",
            "top_k",
            "vocab",
            "context",
            "shortlist_k",
        ):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(f"Mhc.{name} must be a positive int, got {val!r}")
        if self.q_heads * self.head_dim != self.d_model:
            expected = self.q_heads * self.head_dim
            raise ValueError(
                f"Mhc.d_model={self.d_model} must equal q_heads * head_dim ({expected})"
            )
        if self.q_heads % self.kv_heads != 0:
            raise ValueError(
                f"Mhc.q_heads={self.q_heads} must be divisible by "
                f"kv_heads={self.kv_heads}"
            )
        if self.top_k > self.experts:
            raise ValueError(
                f"Mhc.top_k={self.top_k} must be <= experts={self.experts}"
            )


Model = Transformer | Mhc | Fbt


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
    pull: PullModeName = "expect"
    dtype: DTypeName = "bf16"
    kron_rank: int = 8
    polar_steps: int = 5
    tied_cap: float = 0.0
    ada_ns: bool = False
    kacz_rows: int = 16
    kacz_iters: int = 0
    kacz_vel: float = 0.0
    metric_gs: bool = False

    def __or__(self, other: Schedule) -> Optimizer:
        if not isinstance(other, Schedule):
            return NotImplemented
        return replace(self, schedule=other)


def boep(
    *,
    mode: OptModeName = "newton-polar",
    lr: float = 0.0025,
    lr_embed: float = 0.008,
    ridge: float = 0.05,
    decay: float = 0.01,
    momentum: float = 0.9,
    pull: PullModeName = "expect",
    dtype: DTypeName = "bf16",
    kron_rank: int = 8,
    polar_steps: int = 5,
    tied_cap: float = 0.0,
    ada_ns: bool = False,
    kacz_rows: int = 16,
    kacz_iters: int = 0,
    kacz_vel: float = 0.0,
    metric_gs: bool = False,
    schedule: Schedule | None = None,
) -> Optimizer:
    """Unified-IR metric-pullback / BO-EP optimizer configuration.

    `kacz_iters=0` selects the architecture default (dense: shape-picked
    iteration count; mhc4/Fbt: 2). Positive values override it.
    """
    if mode not in _OPT_MODES:
        raise ValueError(
            f"unsupported mode {mode!r}; expected one of {sorted(_OPT_MODES)}"
        )
    if pull not in _PULL_MODES:
        raise ValueError(f"unsupported pull {pull!r}; expected 'expect' or 'kacz'")
    if dtype not in _DTYPES:
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected 'f32', 'bf16', or 'f16'"
        )
    m = float(momentum)
    if not np.isfinite(m) or not (0.0 <= m < 1.0):
        raise ValueError(f"boep momentum must be in [0, 1), got {momentum}")
    sched = warmup_decay() if schedule is None else schedule
    if not isinstance(sched, Schedule):
        raise TypeError(f"expected Schedule, got {type(sched)!r}")
    if not (1 <= int(kron_rank) <= 32):
        raise ValueError(f"kron_rank must be in 1..=32, got {kron_rank}")
    # Polar Express has 5 polynomials (POLAR in muon.rs); the lowering
    # clamps to that count, so reject instead of silently changing the run.
    if not (1 <= int(polar_steps) <= 5):
        raise ValueError(f"polar_steps must be in 1..=5, got {polar_steps}")
    if int(kacz_rows) < 1:
        raise ValueError(f"kacz_rows must be >= 1, got {kacz_rows}")
    if int(kacz_iters) < 0:
        raise ValueError(f"kacz_iters must be >= 0, got {kacz_iters}")
    return Optimizer(
        mode=mode,
        lr=_posfloat(lr, "lr"),
        lr_embed=_posfloat(lr_embed, "lr_embed"),
        ridge=_posfloat(ridge, "ridge"),
        decay=_nonneg(decay, "decay"),
        momentum=m,
        schedule=sched,
        pull=pull,
        dtype=dtype,
        kron_rank=int(kron_rank),
        polar_steps=int(polar_steps),
        tied_cap=_nonneg(tied_cap, "tied_cap"),
        ada_ns=bool(ada_ns),
        kacz_rows=int(kacz_rows),
        kacz_iters=int(kacz_iters),
        kacz_vel=_nonneg(kacz_vel, "kacz_vel"),
        metric_gs=bool(metric_gs),
    )


def muon(
    *,
    lr: float = 0.0025,
    lr_embed: float = 0.004,
    decay: float = 0.01,
    momentum: float = 0.95,
    dtype: DTypeName = "bf16",
    polar_steps: int = 5,
    tied_cap: float = 0.0,
    ada_ns: bool = False,
    schedule: Schedule | None = None,
) -> Optimizer:
    """Polar Express Muon baseline optimizer on the same unified IR."""
    return boep(
        mode="polar",
        lr=lr,
        lr_embed=lr_embed,
        ridge=0.05,
        decay=decay,
        momentum=momentum,
        pull="expect",
        dtype=dtype,
        polar_steps=polar_steps,
        tied_cap=tied_cap,
        ada_ns=ada_ns,
        schedule=schedule,
    )


def __getattr__(name: str) -> type[StepGuardProto]:
    if name == "StepGuard":
        return _ext().StepGuard
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class Metrics:
    """Per-step telemetry emitted by a single neural training transition."""

    loss: float
    lr_scale: float
    guard_scale: float
    backoffs: int
    step_wall_ms: float
    step: int

    @property
    def gpu_ms(self) -> float:
        """Compatibility alias for host-measured step_wall_ms."""
        return self.step_wall_ms


@dataclass(frozen=True)
class WeightStats:
    """Finite-value scan and largest parameter tensor magnitudes."""

    finite: bool
    nan_count: int
    inf_count: int
    max_abs: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class State:
    """Linearly-owned immutable token over a resident unified-IR parameter arena.

    Pure transitions (`step`, `scan`, `submit`, `load`) donate the underlying
    arena from `state` to `next_state` with zero weight copies. Reusing a
    consumed `State` raises `ValueError`.
    """

    model: Model
    optimizer: Optimizer
    seq_len: int
    steps: int
    seed: int
    step: int
    lr_scale: float
    device: str
    _arena: _ArenaProto

    @property
    def param_count(self) -> int:
        """Total resident parameter count."""
        return int(self._arena.param_count)

    @property
    def layout(self) -> tuple[_LayoutEntry, ...]:
        """Canonical `(name, offset, shape)` parameter layout."""
        return tuple(
            (name, int(offset), tuple(int(s) for s in shape))
            for name, offset, shape in self._arena.layout()
        )

    @property
    def consumed(self) -> bool:
        """Return whether a prior linear transition has donated this arena."""
        return bool(self._arena.consumed)

    def digest(self) -> str:
        """Return the 64-character lowercase hexadecimal BLAKE3 weight digest."""
        return str(self._arena.digest())


class Pending:
    """Handle to an in-flight asynchronous unified-IR training step."""

    def __init__(self, template: State, eff_scale: float, raw: _PendingProto) -> None:
        self._template = template
        self._eff_scale = eff_scale
        self._raw = raw

    @property
    def done(self) -> bool:
        """Return whether the background training step has completed."""
        return bool(self._raw.done)

    def wait(self) -> tuple[State, Metrics]:
        """Wait (releasing the GIL) and return `(next_state, metrics)`."""
        next_arena, (nll, guard_scale, backoffs, step_wall_ms, step_no) = (
            self._raw.wait()
        )
        next_state = replace(
            self._template,
            step=int(step_no),
            lr_scale=float(self._eff_scale),
            _arena=next_arena,
        )
        metrics = Metrics(
            loss=float(nll),
            lr_scale=float(self._eff_scale),
            guard_scale=float(guard_scale),
            backoffs=int(backoffs),
            step_wall_ms=float(step_wall_ms),
            step=int(step_no),
        )
        return next_state, metrics


def _device(device: str) -> str:
    dev = str(device).strip().lower()
    if dev not in ("auto", "metal", "cuda", "cpu"):
        raise ValueError(
            f"unsupported device {device!r}; expected 'auto', 'metal', 'cuda', or 'cpu'"
        )
    if dev == "auto":
        return "metal" if sys.platform == "darwin" else "cuda"
    return dev


def init(
    model: Model,
    optimizer: Optimizer | None = None,
    *,
    key: SeedInput = None,
    seed: int | Generator | None = None,
    seq_len: int | None = None,
    steps: int = 128,
    device: str = "auto",
) -> State:
    """Initialize a resident unified-IR `State` on Metal 4, CUDA Tile IR, or CPU."""
    if not isinstance(model, (Transformer, Mhc, Fbt)):
        raise TypeError(f"expected Transformer, Mhc, or Fbt model, got {type(model)!r}")
    opt = boep() if optimizer is None else optimizer
    if not isinstance(opt, Optimizer):
        raise TypeError(f"expected Optimizer, got {type(opt)!r}")
    dev = _device(device)
    total_steps = int(steps)
    if total_steps <= 0:
        raise ValueError(f"steps must be >= 1, got {steps}")
    resolved_seed = _resolveseed(seed, key, repr((model, opt)).encode("utf-8"))
    arena_cls = _arenacls()

    if isinstance(model, Transformer):
        length = 256 if seq_len is None else int(seq_len)
        if length <= 0:
            raise ValueError(f"seq_len must be >= 1, got {length}")
        arena = arena_cls.dense(
            model.layers,
            model.width,
            model.q_heads,
            model.kv_heads,
            model.ff_width,
            model.vocab,
            length,
            resolved_seed,
            mode=opt.mode,
            pull=opt.pull,
            dtype=opt.dtype,
            device=dev,
            ridge=float(opt.ridge),
            momentum=float(opt.momentum),
            decay=float(opt.decay),
            kron_rank=int(opt.kron_rank),
            polar_steps=int(opt.polar_steps),
            tied_cap=float(opt.tied_cap),
            ada_ns=bool(opt.ada_ns),
            kacz_rows=int(opt.kacz_rows),
            kacz_iters=int(opt.kacz_iters),
            kacz_vel=float(opt.kacz_vel),
            metric_gs=bool(opt.metric_gs),
        )
    elif isinstance(model, Mhc):
        if (
            float(opt.tied_cap) != 0.0
            or opt.ada_ns
            or float(opt.kacz_vel) != 0.0
            or opt.metric_gs
        ):
            raise ValueError(
                "tied_cap/ada_ns/kacz_vel/metric_gs are only supported "
                "for Transformer (dense) models"
            )
        length = int(model.context) if seq_len is None else int(seq_len)
        if length <= 0:
            raise ValueError(f"seq_len must be >= 1, got {length}")
        arena = arena_cls.mhc(
            layers=model.layers,
            d_model=model.d_model,
            q_heads=model.q_heads,
            kv_heads=model.kv_heads,
            head_dim=model.head_dim,
            ffn_width=model.ffn_width,
            experts=model.experts,
            top_k=model.top_k,
            vocab=model.vocab,
            context=length,
            shortlist_k=model.shortlist_k,
            seed=resolved_seed,
            mode=opt.mode,
            pull=opt.pull,
            device=dev,
            ridge=float(opt.ridge),
            momentum=float(opt.momentum),
            decay=float(opt.decay),
            kacz_rows=int(opt.kacz_rows),
            kacz_iters=int(opt.kacz_iters),
            dtype=opt.dtype,
            polar_steps=int(opt.polar_steps),
            kron_rank=int(opt.kron_rank),
        )
    else:
        if (
            float(opt.tied_cap) != 0.0
            or opt.ada_ns
            or float(opt.kacz_vel) != 0.0
            or opt.metric_gs
        ):
            raise ValueError(
                "tied_cap/ada_ns/kacz_vel/metric_gs are only supported "
                "for Transformer (dense) models"
            )
        length = int(model.context) if seq_len is None else int(seq_len)
        if length <= 0:
            raise ValueError(f"seq_len must be >= 1, got {length}")
        arena = arena_cls.mhc(
            layers=5,
            d_model=512,
            q_heads=8,
            kv_heads=1,
            head_dim=64,
            ffn_width=256,
            experts=64,
            top_k=3,
            vocab=262_144,
            context=length,
            shortlist_k=8,
            seed=resolved_seed,
            mode=opt.mode,
            pull=opt.pull,
            device=dev,
            ridge=float(opt.ridge),
            momentum=float(opt.momentum),
            decay=float(opt.decay),
            kacz_rows=int(opt.kacz_rows),
            kacz_iters=int(opt.kacz_iters),
            dtype=opt.dtype,
            polar_steps=int(opt.polar_steps),
            kron_rank=int(opt.kron_rank),
        )

    return State(
        model=model,
        optimizer=opt,
        seq_len=length,
        steps=total_steps,
        seed=resolved_seed,
        step=0,
        lr_scale=opt.schedule(1, total_steps),
        device=dev,
        _arena=arena,
    )


def _effscale(state: State, lr_scale: float | None) -> float:
    if lr_scale is not None:
        val = float(lr_scale)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"lr_scale must be finite and >= 0, got {lr_scale}")
        return val
    return state.optimizer.schedule(state.step + 1, state.steps)


def step(
    state: State,
    tokens: ArrayLike,
    labels: ArrayLike,
    *,
    lr_scale: float | None = None,
) -> tuple[State, Metrics]:
    """Execute one pure linear-ownership unified-IR training step."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    toks = _u32vec(tokens, "tokens")
    lbls = _u32vec(labels, "labels")
    eff = _effscale(state, lr_scale)
    opt = state.optimizer
    next_arena, raw = state._arena.step(
        toks,
        lbls,
        float(opt.lr),
        float(opt.lr_embed),
        eff,
    )
    nll, guard_scale, backoffs, step_wall_ms, step_no = raw
    next_state = replace(state, step=int(step_no), lr_scale=eff, _arena=next_arena)
    metrics = Metrics(
        loss=float(nll),
        lr_scale=eff,
        guard_scale=float(guard_scale),
        backoffs=int(backoffs),
        step_wall_ms=float(step_wall_ms),
        step=int(step_no),
    )
    return next_state, metrics


def submit(
    state: State,
    tokens: ArrayLike,
    labels: ArrayLike,
    *,
    lr_scale: float | None = None,
) -> Pending:
    """Launch an asynchronous unified-IR training step, donating `state` linearly."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    toks = _u32vec(tokens, "tokens")
    lbls = _u32vec(labels, "labels")
    eff = _effscale(state, lr_scale)
    opt = state.optimizer
    raw = state._arena.submit(
        toks,
        lbls,
        float(opt.lr),
        float(opt.lr_embed),
        eff,
    )
    return Pending(state, eff, raw)


def _scanscale(lr_scale: ScaleInput, idx: int) -> float | None:
    if lr_scale is None or isinstance(lr_scale, (int, float)):
        return None if lr_scale is None else float(lr_scale)
    return float(lr_scale(idx))


def scan(
    state: State,
    batches: Iterable[Batch],
    *,
    lr_scale: ScaleInput = None,
    prefetch: bool = False,
) -> tuple[State, tuple[Metrics, ...]]:
    """Pure left-fold of `(tokens, labels)` batches through `step`."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    cur = state
    trace: list[Metrics] = []
    if not prefetch:
        for idx, (tokens, labels) in enumerate(batches):
            cur, metrics = step(cur, tokens, labels, lr_scale=_scanscale(lr_scale, idx))
            trace.append(metrics)
        return cur, tuple(trace)

    it = iter(batches)
    try:
        first_toks, first_lbls = next(it)
    except StopIteration:
        return cur, ()
    idx = 0
    pending = submit(cur, first_toks, first_lbls, lr_scale=_scanscale(lr_scale, idx))
    for next_toks, next_lbls in it:
        next_t = _u32vec(next_toks, "tokens")
        next_l = _u32vec(next_lbls, "labels")
        cur, metrics = pending.wait()
        trace.append(metrics)
        idx += 1
        pending = submit(cur, next_t, next_l, lr_scale=_scanscale(lr_scale, idx))
    cur, metrics = pending.wait()
    trace.append(metrics)
    return cur, tuple(trace)


def loss(
    state: State,
    tokens: ArrayLike,
    labels: ArrayLike,
    *,
    zero: str | Sequence[str] | None = None,
) -> float:
    """Read-only cross-entropy loss (optionally zeroing named tensor spans)."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    toks = _u32vec(tokens, "tokens")
    lbls = _u32vec(labels, "labels")
    names: list[str] | None = None
    if zero is not None:
        names = [zero] if isinstance(zero, str) else [str(t) for t in zero]
        if not names:
            raise ValueError("zero must name at least one tensor when provided")
    return float(state._arena.loss(toks, lbls, names))


def stats(state: State) -> WeightStats:
    """Read-only finiteness and magnitude summary over resident weights."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    finite, nan_count, inf_count, max_abs = state._arena.stats()
    return WeightStats(
        finite=bool(finite),
        nan_count=int(nan_count),
        inf_count=int(inf_count),
        max_abs=tuple((str(n), float(v)) for n, v in max_abs),
    )


def digest(state: State) -> str:
    """Return the 64-character lowercase hexadecimal BLAKE3 weight digest."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    return state.digest()


def dumps(state: State) -> bytes:
    """Serialize resident weights and optimizer state to SafeTensors bytes.

    The blob carries every persistent buffer the next step reads
    (momentum, preconditioners, RMT/spike bases, guard controller)
    plus the host step counter, so loading it into a fresh state
    reproduces the next step exactly.
    """
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    return bytes(state._arena.save_bytes())


def _managerroot(path: Path) -> bool:
    """Return True when `path` names a checkpoint root instead of a single file."""
    return "{round}" not in str(path) and path.suffix != ".safetensors"


def checkpoints(root: str | os.PathLike[str]) -> list[int]:
    """Sorted step numbers with a complete checkpoint under `root`."""
    return [int(s) for s in _ext().checkpoint_steps(str(root))]


def latest_step(root: str | os.PathLike[str]) -> int | None:
    """Newest checkpointed step under `root`, or None when empty."""
    steps = checkpoints(root)
    return steps[-1] if steps else None


def rollback(root: str | os.PathLike[str], step: int) -> list[int]:
    """Delete every checkpoint after `step` under `root`; return removed steps."""
    return [int(s) for s in _ext().rollback(str(root), int(step))]


def save(state: State, path: str | os.PathLike[str], keep: int = 0) -> Path:
    """Atomically save a checkpoint.

    A `.safetensors` path (or one containing `{round}`) writes a single
    file, atomically. Any other path is a checkpoint root: the Rust
    manager writes step `state.step` under it with an inventory
    manifest, keeping only the newest `keep` steps when `keep > 0`.
    """
    dst = Path(path)
    if _managerroot(dst):
        state._arena.save_manager(str(dst), int(keep))
        return dst / str(int(state.step))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    tmp.write_bytes(dumps(state))
    tmp.replace(dst)
    return dst


def save_all(
    states: dict[str, State], path: str | os.PathLike[str], keep: int = 0
) -> Path:
    """Atomically save several model states as one composite checkpoint step.

    All states must be at the same step. The Rust manager writes one
    step folder holding one SafeTensors file per named component plus
    an inventory manifest; see `save`.
    """
    if not states:
        raise ValueError("save_all requires at least one state")
    steps = {int(s.step) for s in states.values()}
    if len(steps) != 1:
        raise ValueError(f"save_all states must share one step, got {sorted(steps)}")
    step = steps.pop()
    _ext().save_states(
        [(name, s._arena) for name, s in states.items()], str(path), step, int(keep)
    )
    return Path(path) / str(step)


def _fromarena(state: State, next_arena: _ArenaProto) -> State:
    restored_step = int(next_arena.step_count)
    return replace(
        state,
        step=restored_step,
        lr_scale=state.optimizer.schedule(max(restored_step, 1), state.steps),
        _arena=next_arena,
    )


def _loadraw(state: State, raw: bytes) -> State:
    if not raw:
        raise ValueError("safetensors checkpoint is empty")
    return _fromarena(state, state._arena.load_bytes(raw))


def load(state: State, source: CheckpointSource) -> State:
    """Restore a checkpoint from bytes, a file, or a manager root directory.

    FBIP value reconstruction: tensors present in the file are
    restored and shape-checked, and the step counter is taken from
    the checkpoint (the arena's restored `step_count`), so loading
    `dumps(s)` reproduces `s` as a value. A legacy weights-only file
    carries no step counter, so the donated arena's counter is kept
    and the load warm-starts with fresh optimizer state. A directory
    source loads the latest manager step via the Rust manager.
    """
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    if isinstance(source, (str, os.PathLike)):
        src = Path(source)
        if src.is_dir():
            new_arena, _found = state._arena.load_manager(str(src), None)
            return _fromarena(state, new_arena)
        raw = src.read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    else:
        raise TypeError(f"expected path or bytes-like object, got {type(source)!r}")
    return _loadraw(state, raw)


def load_all(
    templates: dict[str, State],
    source: str | os.PathLike[str],
    step: int | None = None,
) -> dict[str, State]:
    """Restore a composite manager checkpoint into donated template states.

    Each named template is donated and replaced by the restored state
    for that component. Components present in the checkpoint but not
    in `templates` are left unrestored (partial restore).
    """
    for template in templates.values():
        if not isinstance(template, State):
            raise TypeError(f"expected fbt.State, got {type(template)!r}")
    loaded = _ext().load_states(
        [(name, t._arena) for name, t in templates.items()], str(source), step
    )
    return {name: _fromarena(templates[name], arena) for name, arena in loaded}


@click.command(name="train")
@click.option("--preset", default="fineweb_slowrun_100m_v1")
@click.option("--arch", type=click.Choice(["dense", "mhc4"]), default="mhc4")
@click.option("--mode", default="newton-polar")
@click.option("--pull", type=click.Choice(["expect", "kacz"]), default="expect")
@click.option("--dtype", type=click.Choice(["f32", "bf16", "f16"]), default="bf16")
@click.option(
    "--device", type=click.Choice(["auto", "metal", "cuda", "cpu"]), default="auto"
)
@click.option("--rounds", type=int, default=48)
@click.option("--seq-len", "--tokens", "seq_len", type=int, default=4096)
@click.option(
    "--check-interval", "--val-interval", "check_interval", type=int, default=48
)
@click.option("--lr", type=float, default=0.0025)
@click.option("--lr-embed", type=float, default=0.008)
@click.option("--ridge", type=float, default=0.05)
@click.option("--decay", type=float, default=0.01)
@click.option("--momentum", type=float, default=0.9)
@click.option("--schedule", type=click.Choice(["wsd", "cosine", "wsqd"]), default="wsd")
@click.option("--skip-batches", type=int, default=2)
@click.option("--kron-rank", type=int, default=8)
@click.option("--polar-steps", type=int, default=5)
@click.option("--tied-cap", type=float, default=0.0)
@click.option("--ada-ns", is_flag=True)
@click.option("--kacz-iters", type=int, default=0)
@click.option("--kacz-vel", type=float, default=0.0)
@click.option("--metric-gs", is_flag=True)
@click.option("--layers", type=int, default=None)
@click.option("--width", type=int, default=None)
@click.option("--heads", type=int, default=None)
@click.option("--kv-heads", type=int, default=None)
@click.option("--head-dim", type=int, default=None)
@click.option("--ff", type=int, default=None)
@click.option("--experts", type=int, default=None)
@click.option("--top-k", type=int, default=None)
@click.option("--shortlist-k", type=int, default=8)
@click.option("--seed", type=int, default=42)
@click.option("--save", default=None)
@click.option("--load", default=None)
def _cmd(
    preset,
    arch,
    mode,
    pull,
    dtype,
    device,
    rounds,
    seq_len,
    check_interval,
    lr,
    lr_embed,
    ridge,
    decay,
    momentum,
    schedule,
    skip_batches,
    kron_rank,
    polar_steps,
    tied_cap,
    ada_ns,
    kacz_iters,
    kacz_vel,
    metric_gs,
    layers,
    width,
    heads,
    kv_heads,
    head_dim,
    ff,
    experts,
    top_k,
    shortlist_k,
    seed,
    save,
    load,
) -> None:
    from .. import baux_rust

    report = baux_rust.fbt.train_boep(
        preset,
        arch=arch,
        rounds=rounds,
        seq_len=seq_len,
        check_interval=check_interval,
        lr=lr,
        lr_embed=lr_embed,
        ridge=ridge,
        decay=decay,
        momentum=momentum,
        schedule=schedule,
        seed=seed,
        save_path=save,
        load_path=load,
        device=device,
        mode=mode,
        dtype=dtype,
        pull=pull,
        skip_batches=skip_batches,
        kron_rank=kron_rank,
        polar_steps=polar_steps,
        tied_cap=tied_cap,
        ada_ns=ada_ns,
        kacz_iters=kacz_iters,
        kacz_vel=kacz_vel,
        metric_gs=metric_gs,
        layers=layers,
        width=width,
        q_heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        ff_dim=ff,
        experts=experts,
        top_k=top_k,
        shortlist_k=shortlist_k,
    )
    print(json.dumps(report, sort_keys=True))


def _cli(argv: Sequence[str] | None = None) -> int:
    try:
        _cmd.main(args=list(argv) if argv is not None else None, standalone_mode=False)
    except click.exceptions.Exit as exc:
        return int(exc.exit_code or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "Batch",
    "CheckpointSource",
    "DTypeName",
    "DeviceName",
    "Fbt",
    "Metrics",
    "Mhc",
    "Model",
    "OptModeName",
    "Optimizer",
    "Pending",
    "PullModeName",
    "ScaleInput",
    "Schedule",
    "SeedInput",
    "State",
    "StepGuard",
    "StepGuardProto",
    "Transformer",
    "WeightStats",
    "boep",
    "checkpoints",
    "cosine_decay",
    "digest",
    "dumps",
    "init",
    "latest_step",
    "load",
    "load_all",
    "loss",
    "muon",
    "rollback",
    "save",
    "save_all",
    "scan",
    "sqrt_decay",
    "stats",
    "step",
    "submit",
    "warmup_decay",
]
