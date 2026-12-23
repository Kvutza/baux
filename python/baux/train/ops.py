"""Pure linear-ownership transitions (`init`, `step`, `submit`, `scan`, `loss`)."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from .._seed import _resolveseed
from .encode import ArchName, encode_opt, from_legacy
from .ffi import _arenacls, _u32vec
from .model import (
    CausalAttn,
    Dosa,
    FullSoftmax,
    LocalWindow,
    MhcResidual,
    Model,
    Pisa,
    Quest,
    Residual,
    SharedMoe,
    SparseAttn,
    SwiGlu,
    Transformer,
)
from .optim import Optimizer, RecipeName, _checkrecipe, boep
from .presets import CompileConfig
from .profile import StepProfile, from_raw
from .state import Metrics, Pending, State, WeightStats
from .tx import OptSpec

if TYPE_CHECKING:
    from ..bx import _Arena


def _rejectfbt(model: object) -> bool:
    mod = sys.modules.get("baux.experimental.fbt")
    cls = getattr(mod, "Fbt", None)
    return isinstance(cls, type) and isinstance(model, cls)


class _KeyLike(Protocol):
    def seed(self) -> int: ...


SeedInput = int | Generator | _KeyLike | None
Batch = tuple[ArrayLike, ArrayLike]
ScaleInput = float | Callable[[int], float] | None
TrainOpt = OptSpec | Optimizer


def _device(device: str) -> str:
    dev = str(device).strip().lower()
    if dev not in ("auto", "metal", "cuda", "cpu"):
        raise ValueError(
            f"unsupported device {device!r}; expected 'auto', 'metal', 'cuda', or 'cpu'"
        )
    return dev


def _attnname(attention: SparseAttn) -> str:
    indexer = attention.indexer
    if isinstance(indexer, LocalWindow):
        return "localwindow"
    if isinstance(indexer, Quest):
        return "quest"
    if isinstance(indexer, Pisa):
        return "pisa"
    raise NotImplementedError(
        "unsupported indexer for bomhc; expected LocalWindow, Quest, or Pisa"
    )


def _buildspec(
    model: Model,
    opt: OptSpec,
    comp: CompileConfig,
    seq_len: int | None,
    seed: int,
    dev: str,
) -> tuple[_Arena, int]:
    arena_cls = _arenacls()
    hist = comp.history or ""
    man = comp.manifest or ""
    dense_model = (
        isinstance(model.residual, Residual)
        and isinstance(model.attention, CausalAttn)
        and isinstance(model.ffn, SwiGlu)
        and isinstance(model.readout, FullSoftmax)
        and model.layer_order is None
    )
    arch: ArchName = "dense" if dense_model else "moe"
    spec_dict = encode_opt(opt, arch=arch)
    length = model.context if seq_len is None else int(seq_len)
    if length <= 0:
        raise ValueError(f"seq_len must be >= 1, got {length}")
    if dense_model:
        arena = arena_cls.dense(
            model.layers,
            model.width,
            model.q_heads,
            model.kv_heads,
            model.ffn.width,
            model.vocab,
            length,
            seed,
            opt_spec=spec_dict,
            dtype=comp.dtype,
            device=dev,
            recipe=comp.recipe,
            history_path=hist,
            manifest_path=man,
        )
        return arena, length
    if length != model.context:
        raise ValueError("seq_len cannot override an explicit sparse model context")
    if isinstance(model.attention, SparseAttn) and isinstance(
        model.attention.indexer, Dosa
    ):
        raise NotImplementedError(
            "Dosa indexer is not supported by baux.train.init: bomhc has no "
            "learned DSA projection weights, so no indexer is substituted; "
            "call baux.train.dosa_topk directly on (q, k, weights, starts, "
            "ends, top_k)"
        )
    if not (
        isinstance(model.residual, MhcResidual)
        and model.residual.streams == 4
        and model.residual.sinkhorn_iters == 8
        and isinstance(model.ffn, SharedMoe)
        and model.ffn.shared == 1
        and not isinstance(model.attention, CausalAttn)
    ):
        raise NotImplementedError(
            "unsupported Transformer combination; bodense requires Residual + "
            "CausalAttn + SwiGlu + FullSoftmax, while bomhc requires "
            "MhcResidual(streams=4, sinkhorn_iters=8) + SharedMoe(shared=1) "
            "plus SparseAttn(indexer=LocalWindow() | Quest() | Pisa())"
        )
    arena = arena_cls.mhc(
        layers=model.layers,
        d_model=model.width,
        q_heads=model.q_heads,
        kv_heads=model.kv_heads,
        head_dim=model.head_dim,
        ffn_width=model.ffn.width,
        experts=model.ffn.experts,
        top_k=model.ffn.top_k,
        vocab=model.vocab,
        context=length,
        shortlist_k=0
        if isinstance(model.readout, FullSoftmax)
        else model.readout.negatives,
        chunk_rows=model.attention.chunk_rows,
        attn=_attnname(model.attention),
        block_size=model.attention.block_size,
        sel_k=model.attention.top_k,
        capacity=model.ffn.capacity_factor,
        layer_order=model.layer_order,
        seed=seed,
        opt_spec=spec_dict,
        dtype=comp.dtype,
        device=dev,
        recipe=comp.recipe,
        history_path=hist,
        manifest_path=man,
    )
    return arena, length


def _seedtag(model: Model, opt: OptSpec | Optimizer) -> bytes:
    if isinstance(opt, OptSpec):
        return f"({model!r}, {opt!r})".encode()
    opt_repr = repr(opt).removesuffix(f", recipe={opt.recipe!r})") + ")"
    return f"({model!r}, {opt_repr})".encode()


def _resolvecomp(
    compile: CompileConfig | None,
    recipe: RecipeName | None,
    manifest: str | None,
) -> CompileConfig:
    comp = CompileConfig() if compile is None else compile
    if not isinstance(comp, CompileConfig):
        raise TypeError(f"expected CompileConfig, got {type(comp)!r}")
    if recipe is not None:
        comp = replace(comp, recipe=_checkrecipe(recipe))
    if manifest is not None:
        comp = replace(comp, manifest=manifest)
    return comp


def _grouplrs(opt: OptSpec | Optimizer) -> tuple[float, float, float, float]:
    if isinstance(opt, OptSpec):
        return opt.group_lrs()
    return (float(opt.lr), float(opt.lr), float(opt.lr_embed), float(opt.lr_embed))


def init(
    model: Model,
    optimizer: OptSpec | Optimizer | None = None,
    compile: CompileConfig | None = None,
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
    if _rejectfbt(model):
        raise TypeError(
            "baux.experimental.fbt.Fbt is a standalone JAX/StableHLO trace of the "
            "legacy Metal fbt architecture and cannot be trained with baux.train.init "
            "(use baux.experimental.compile for Fbt, or baux.train.research() "
            "for the explicit unified-IR research preset)"
        )
    if not isinstance(model, Transformer):
        raise TypeError(f"expected Transformer model, got {type(model)!r}")
    opt: OptSpec | Optimizer = boep() if optimizer is None else optimizer
    if not isinstance(opt, (OptSpec, Optimizer)):
        raise TypeError(f"expected OptSpec or Optimizer, got {type(opt)!r}")
    dev = _device(device)
    total_steps = int(steps)
    if total_steps <= 0:
        raise ValueError(f"steps must be >= 1, got {steps}")
    arch: ArchName = "dense" if isinstance(model.residual, Residual) else "moe"
    if isinstance(opt, OptSpec):
        spec = opt
        comp = _resolvecomp(compile, recipe, manifest)
    else:
        spec, leg_comp = from_legacy(opt, arch=arch)
        base_comp = leg_comp if compile is None else compile
        comp = _resolvecomp(base_comp, recipe, manifest)
    resolved_seed = _resolveseed(seed, key, _seedtag(model, opt))
    arena, length = _buildspec(model, spec, comp, seq_len, resolved_seed, dev)
    return State(
        model=model,
        optimizer=opt,
        seq_len=length,
        steps=total_steps,
        seed=resolved_seed,
        step=0,
        lr_scale=opt.schedule(1, total_steps),
        device=arena.device,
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
        raise TypeError(f"expected baux.train.State, got {type(state)!r}")
    toks = _u32vec(tokens, "tokens")
    lbls = _u32vec(labels, "labels")
    eff = _effscale(state, lr_scale)
    lr, xlr, elr, nlr = _grouplrs(state.optimizer)
    next_arena, raw = state._arena.step(toks, lbls, lr, elr, eff, xlr, nlr)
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
        raise TypeError(f"expected baux.train.State, got {type(state)!r}")
    toks = _u32vec(tokens, "tokens")
    lbls = _u32vec(labels, "labels")
    eff = _effscale(state, lr_scale)
    lr, xlr, elr, nlr = _grouplrs(state.optimizer)
    next_arena, raw_m, raw_p = state._arena.profile(toks, lbls, lr, elr, eff, xlr, nlr)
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
        raise TypeError(f"expected baux.train.State, got {type(state)!r}")
    toks = _u32vec(tokens, "tokens")
    lbls = _u32vec(labels, "labels")
    eff = _effscale(state, lr_scale)
    lr, xlr, elr, nlr = _grouplrs(state.optimizer)
    raw = state._arena.submit(toks, lbls, lr, elr, eff, xlr, nlr)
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
        raise TypeError(f"expected baux.train.State, got {type(state)!r}")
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
        raise TypeError(f"expected baux.train.State, got {type(state)!r}")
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
        raise TypeError(f"expected baux.train.State, got {type(state)!r}")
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
        raise TypeError(f"expected baux.train.State, got {type(state)!r}")
    return state.digest()
