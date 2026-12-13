"""Pure linear-ownership transitions (`init`, `step`, `submit`, `scan`, `loss`)."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypedDict

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from .._seed import _resolveseed
from .ffi import _arenacls, _u32vec
from .model import Mhc, Model, Transformer
from .optim import Optimizer, RecipeName, _checkrecipe, boep
from .profile import StepProfile, from_raw
from .state import Metrics, Pending, State, WeightStats

if TYPE_CHECKING:
    from ..baux_rust import _Arena


def _isfbt(model: object) -> bool:
    mod = sys.modules.get("baux.experimental.fbt")
    cls = getattr(mod, "Fbt", None)
    return isinstance(cls, type) and isinstance(model, cls)


class _KeyLike(Protocol):
    def seed(self) -> int: ...


SeedInput = int | Generator | _KeyLike | None
Batch = tuple[ArrayLike, ArrayLike]
ScaleInput = float | Callable[[int], float] | None


def _device(device: str) -> str:
    dev = str(device).strip().lower()
    if dev not in ("auto", "metal", "cuda", "cpu"):
        raise ValueError(
            f"unsupported device {device!r}; expected 'auto', 'metal', 'cuda', or 'cpu'"
        )
    if dev == "auto":
        return "metal" if sys.platform == "darwin" else "cuda"
    return dev


class _OptKw(TypedDict):
    mode: str
    pull: str
    dtype: str
    device: str
    ridge: float
    momentum: float
    decay: float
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
    recipe: str
    manifest_path: str


def _optkwargs(opt: Optimizer, dev: str, manifest: str | None = None) -> _OptKw:
    return {
        "mode": opt.mode,
        "pull": opt.pull,
        "dtype": opt.dtype,
        "device": dev,
        "ridge": float(opt.ridge),
        "momentum": float(opt.momentum),
        "decay": float(opt.decay),
        "kron_rank": int(opt.kron_rank),
        "strip_width": int(opt.strip_width),
        "polar_steps": int(opt.polar_steps),
        "tied_cap": float(opt.tied_cap),
        "ada_ns": bool(opt.ada_ns),
        "kacz_rows": int(opt.kacz_rows),
        "kacz_iters": int(opt.kacz_iters),
        "kacz_vel": float(opt.kacz_vel),
        "metric_gs": bool(opt.metric_gs),
        "secant": float(opt.secant),
        "recipe": opt.recipe,
        "manifest_path": manifest or "",
    }


def _buildarena(
    model: Model,
    opt: Optimizer,
    seq_len: int | None,
    seed: int,
    dev: str,
    manifest: str | None = None,
) -> tuple[_Arena, int]:
    arena_cls = _arenacls()
    kw = _optkwargs(opt, dev, manifest)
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
            seed,
            **kw,
        )
        return arena, length
    length = int(model.context) if seq_len is None else int(seq_len)
    if length <= 0:
        raise ValueError(f"seq_len must be >= 1, got {length}")
    if isinstance(model, Mhc):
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
            chunk_rows=model.chunk_rows,
            seed=seed,
            **kw,
        )
        return arena, length
    return arena_cls.mhc(context=length, seed=seed, **kw), length


def _seedtag(model: Model, opt: Optimizer) -> bytes:
    opt_repr = repr(opt).removesuffix(f", recipe={opt.recipe!r})") + ")"
    return f"({model!r}, {opt_repr})".encode()


def init(
    model: Model,
    optimizer: Optimizer | None = None,
    *,
    key: SeedInput = None,
    seed: int | Generator | None = None,
    seq_len: int | None = None,
    steps: int = 128,
    device: str = "auto",
    recipe: RecipeName | None = None,
    manifest: str | None = None,
) -> State:
    """Initialize a resident unified-IR `State` on Metal 4, CUDA Tile IR, or CPU."""
    if not (isinstance(model, (Transformer, Mhc)) or _isfbt(model)):
        raise TypeError(f"expected Transformer, Mhc, or Fbt model, got {type(model)!r}")
    opt = boep() if optimizer is None else optimizer
    if not isinstance(opt, Optimizer):
        raise TypeError(f"expected Optimizer, got {type(opt)!r}")
    if recipe is not None:
        opt = replace(opt, recipe=_checkrecipe(recipe))
    dev = _device(device)
    total_steps = int(steps)
    if total_steps <= 0:
        raise ValueError(f"steps must be >= 1, got {steps}")
    resolved_seed = _resolveseed(seed, key, _seedtag(model, opt))
    arena, length = _buildarena(model, opt, seq_len, resolved_seed, dev, manifest)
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
        toks, lbls, float(opt.lr), float(opt.lr_embed), eff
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


def profile(
    state: State,
    tokens: ArrayLike,
    labels: ArrayLike,
    *,
    lr_scale: float | None = None,
) -> tuple[State, Metrics, StepProfile]:
    """Execute one profiled step returning `(next_state, metrics, StepProfile)`."""
    if not isinstance(state, State):
        raise TypeError(f"expected fbt.State, got {type(state)!r}")
    toks = _u32vec(tokens, "tokens")
    lbls = _u32vec(labels, "labels")
    eff = _effscale(state, lr_scale)
    opt = state.optimizer
    next_arena, raw_m, raw_p = state._arena.profile(
        toks, lbls, float(opt.lr), float(opt.lr_embed), eff
    )
    nll, guard_scale, backoffs, step_wall_ms, step_no = raw_m
    next_state = replace(state, step=int(step_no), lr_scale=eff, _arena=next_arena)
    metrics = Metrics(
        loss=float(nll),
        lr_scale=eff,
        guard_scale=float(guard_scale),
        backoffs=int(backoffs),
        step_wall_ms=float(step_wall_ms),
        step=int(step_no),
    )
    return next_state, metrics, from_raw(raw_p)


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
    raw = state._arena.submit(toks, lbls, float(opt.lr), float(opt.lr_embed), eff)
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
