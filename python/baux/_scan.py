"""Splittable PRNG key primitives and pure loop combinators (`scan`, `pmap`)."""

from __future__ import annotations

import inspect
import sys as _sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike

from ._seed import SeedLike
from .bo import AskBatch
from .state import OptimizerState

if TYPE_CHECKING:
    from ._portfolio import PortfolioState
    from .baux_rust import Key as RustKey


type _BoState = OptimizerState | PortfolioState


class _TellLike(Protocol):
    def __call__(
        self,
        state: _BoState,
        x: object,
        y: ArrayLike,
        *,
        y_var: ArrayLike | None = None,
        return_mu: bool = True,
    ) -> tuple[_BoState, np.ndarray]: ...


def key(source: SeedLike | np.ndarray | None = None) -> RustKey:
    """Return a 128-bit splittable `Key` from `source`, or OS entropy when `None`."""
    from ._rust import Key

    k_attr = getattr(source, "key", None)
    if isinstance(k_attr, Key):
        return k_attr
    if isinstance(source, np.ndarray):
        return Key.from_bytes(np.ascontiguousarray(source).tobytes())
    if source is None or isinstance(source, (Key, bytes, int)):
        return Key(source)
    if isinstance(source, (bytearray, np.integer)):
        return Key(bytes(source) if isinstance(source, bytearray) else int(source))
    from ._seed import _resolveseed

    return Key(_resolveseed(source))


def split(k: RustKey, n: int = 2) -> tuple[RustKey, ...]:
    """Deterministically split `k` into `n` independent subkeys."""
    count = int(n)
    if count == 2:
        a, b = k.split()
        return (a, b)
    return tuple(k.split_n(count))


def fold(k: RustKey, tag: int) -> RustKey:
    """Deterministically fold an integer `tag` into `k`."""
    return k.fold(int(tag) & ((1 << 64) - 1))


class _StepTrace(dict[str, object]):
    def __init__(
        self, state: OptimizerState | PortfolioState, step: int, best_y: float | None
    ) -> None:
        super().__init__(step=step, best_y=best_y)
        self._state = state

    def __getitem__(self, key: str) -> object:
        if key == "digest" and "digest" not in self:
            self["digest"] = self._state.digest()
        return super().__getitem__(key)

    def get(self, key: object, default: object = None, /) -> object:
        if not isinstance(key, str):
            return default
        if key == "digest" and "digest" not in self:
            self["digest"] = self._state.digest()
        return super().get(key, default)


def _rootkey(state: OptimizerState | PortfolioState, k: SeedLike | None) -> RustKey:
    if k is None:
        return state.key
    return key(k)


def _takesstep(eval_fn: Callable[..., ArrayLike]) -> bool:
    try:
        sig = inspect.signature(eval_fn)
    except (TypeError, ValueError):
        return False
    pos = [
        p
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    has_var = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
    req = [p for p in pos if p.default is p.empty]
    if len(req) >= 2:
        return True
    if len(pos) == 1 and not has_var:
        return False
    return len(pos) >= 2 and len(req) != 1


def scan_loop(
    ask_fn: Callable[[_BoState, int], tuple[_BoState, AskBatch]],
    tell_fn: _TellLike,
    state: _BoState,
    k: SeedLike | None,
    steps: int,
    eval_fn: Callable[..., ArrayLike],
    *,
    num_arms: int = 1,
) -> tuple[_BoState, RustKey, list[dict[str, object]]]:
    """Fold `steps` rounds over `(state, key)`, returning `(state, key, traces)`."""
    n_steps = int(steps)
    if n_steps < 0:
        raise ValueError(f"steps must be >= 0, got {n_steps}")
    cur_key = _rootkey(state, k)
    cur = state.fork(cur_key)
    best = cur.best_y
    two_arg = _takesstep(eval_fn)
    traces: list[dict[str, object]] = []
    for t in range(n_steps):
        step_key, cur_key = split(cur_key, 2)
        s1, batch = ask_fn(cur.fork(step_key), num_arms)
        y_val = eval_fn(t, batch.points) if two_arg else eval_fn(batch.points)
        y_arr = np.asarray(y_val, dtype=float)
        cur, _ = tell_fn(s1, batch, y_arr, return_mu=False)
        y_col = y_arr.reshape(len(batch), -1)[:, 0]
        if y_col.size > 0:
            y_max = float(np.max(y_col))
            best = y_max if best is None or y_max > best else best
        traces.append(_StepTrace(cur, t, best))
    return cur, cur_key, traces


def pmap[T](
    state: OptimizerState,
    key: SeedLike | None,
    branches: int,
    branch_fn: Callable[[int, OptimizerState, RustKey], T],
) -> list[T]:
    """Fork `state` and split `key` across `branches`, running `branch_fn` in a pool."""
    n_branches = int(branches)
    if n_branches < 0:
        raise ValueError(f"branches must be >= 0, got {n_branches}")
    if n_branches == 0:
        return []
    subkeys = split(_rootkey(state, key), n_branches)
    if _sys.platform == "emscripten" or n_branches == 1:
        return [branch_fn(i, state.fork(bk), bk) for i, bk in enumerate(subkeys)]
    with ThreadPoolExecutor(max_workers=n_branches) as pool:
        futs = [
            pool.submit(branch_fn, i, state.fork(bk), bk)
            for i, bk in enumerate(subkeys)
        ]
        return [f.result() for f in futs]


__all__ = ["_StepTrace", "fold", "key", "pmap", "scan_loop", "split"]
