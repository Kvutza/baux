"""Observation submission, async ID completion, cancellation, and region restarts."""

from __future__ import annotations

from operator import index
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from . import _seed
from . import pytree as _pytree
from . import state as _state
from ._seed import _readonly
from .bo import AskBatch, AskId, _obs
from .state import OptimizerState


def _coercedpoints(state: OptimizerState, x: object) -> np.ndarray:
    if isinstance(x, AskBatch):
        return x.points
    if state.spec is not None and not isinstance(x, np.ndarray):
        arr = _pytree.ravel(x, state.spec)
        return _readonly(arr.reshape(1, -1) if arr.ndim == 1 else arr)
    if state.spec is not None and isinstance(x, np.ndarray):
        leaf0 = state.spec.leaves[0]
        is_root_embed = (
            len(state.spec.leaves) == 1
            and leaf0.path == ()
            and (leaf0.categorical is not None or leaf0.embed is not None)
        )
        encoded = (x.ndim == 1 and x.shape[0] == state.dim) or (
            x.ndim == 2 and x.shape[1] == state.dim
        )
        if is_root_embed and not encoded:
            arr = _pytree.ravel(x, state.spec)
            return _readonly(arr.reshape(1, -1) if arr.ndim == 1 else arr)
    arr = _readonly(cast("ArrayLike", x))
    if arr.ndim == 1 and arr.shape[0] == state.dim:
        return arr.reshape(1, state.dim)
    return arr


def _submitpure(
    state: OptimizerState,
    x: object,
    y: ArrayLike,
    y_var: ArrayLike | None,
    *,
    mode: str,
    return_mu: bool = True,
) -> tuple[OptimizerState, np.ndarray]:
    y_in = np.asarray(y, dtype=float)
    yvar_in = None if y_var is None else _readonly(y_var)
    obs_x, obs_y, obs_yvar = _obs(
        _coercedpoints(state, x), _readonly(y_in), yvar_in, state.dim
    )
    if obs_y.shape[0] == 0:
        return state, _readonly(y_in)
    obs_x, obs_y = _readonly(obs_x), _readonly(obs_y)
    obs_yvar = None if obs_yvar is None else _readonly(obs_yvar)
    step_seed = _seed._foldseed(state.seed, state.epoch + 1)
    fn = state._opt.import_observations if mode == "import" else state._opt.tell
    next_opt = fn(obs_x, obs_y, seed=step_seed, y_var=obs_yvar)
    next_state = _state._snapshot(state, next_opt)
    if not return_mu or not next_opt.has_surrogate():
        return next_state, _readonly(y_in)
    try:
        mu = np.asarray(next_opt.posterior_mu(obs_x), dtype=float)
    except Exception as error:
        raise RuntimeError(
            "observations accepted, but prediction retrieval failed; "
            "retry posterior_mu(state, x), not the submission"
        ) from error
    if y_in.ndim == 1 and mu.ndim == 2 and mu.shape[1] == 1:
        mu = mu.reshape(-1)
    return next_state, _readonly(mu)


def import_observations(
    state: OptimizerState,
    x: object,
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
    return_mu: bool = True,
) -> tuple[OptimizerState, np.ndarray]:
    """Pure transition adding external rows without completing a pending batch."""
    return _submitpure(state, x, y, y_var, mode="import", return_mu=return_mu)


def complete(
    state: OptimizerState,
    ids: AskBatch | tuple[AskId, ...] | list[AskId],
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
) -> OptimizerState:
    """Pure transition completing a subset of pending regional evaluation IDs."""
    identities = ids.ids if isinstance(ids, AskBatch) else tuple(ids)
    if any(not isinstance(i, AskId) for i in identities):
        raise TypeError("complete expects AskId values")
    raw_ids = [index(i.value) for i in identities]
    y_arr = _readonly(y)
    if y_arr.ndim == 1:
        y_arr = _readonly(y_arr.reshape(-1, 1))
    if y_arr.ndim != 2 or y_arr.shape[0] != len(raw_ids) or y_arr.shape[1] < 1:
        raise ValueError(
            f"y must have shape ({len(raw_ids)}, m) with m >= 1, got {y_arr.shape}"
        )
    yvar_arr = None if y_var is None else _readonly(y_var)
    if yvar_arr is not None:
        if yvar_arr.ndim == 1:
            yvar_arr = _readonly(yvar_arr.reshape(-1, 1))
        if yvar_arr.shape != y_arr.shape:
            raise ValueError(
                f"y_var must have shape {y_arr.shape}, got {yvar_arr.shape}"
            )
    step_seed = _seed._foldseed(state.seed, state.epoch + 1)
    next_opt = state._opt.complete_ids(raw_ids, y_arr, seed=step_seed, y_var=yvar_arr)
    return _state._snapshot(state, next_opt)


def cancel(
    state: OptimizerState,
    ids: AskBatch | tuple[AskId, ...] | list[AskId],
) -> OptimizerState:
    """Pure transition retiring unevaluated IDs without recording a reward."""
    identities = ids.ids if isinstance(ids, AskBatch) else tuple(ids)
    if any(not isinstance(i, AskId) for i in identities):
        raise TypeError("cancel expects AskId values")
    raw_ids = [index(i.value) for i in identities]
    step_seed = _seed._foldseed(state.seed, state.epoch + 1)
    next_opt = state._opt.cancel_ids(raw_ids, seed=step_seed)
    return _state._snapshot(state, next_opt)


def restart_region(
    state: OptimizerState, slot: int, center: object
) -> tuple[OptimizerState, tuple[AskId, ...]]:
    """Restart a regional slot at `center`, returning `(next_state, abandoned_ids)`.

    Requires a multi-region optimizer that has completed warm-up; otherwise a
    `RuntimeError` (no regions) or `ValueError` (warm-up incomplete) is raised.
    """
    if not state.identified:
        raise RuntimeError("region restart requires a multi-region optimizer")
    center_arr = _coercedpoints(state, center).reshape(-1)
    if center_arr.shape != (state.dim,):
        raise ValueError(
            f"center must have shape ({state.dim},), got {center_arr.shape}"
        )
    step_seed = _seed._foldseed(state.seed, state.epoch + 1)
    next_opt, abandoned_raw = state._opt.restart_region(
        index(slot), _readonly(center_arr), seed=step_seed
    )
    return _state._snapshot(state, next_opt), tuple(
        AskId(int(i)) for i in abandoned_raw
    )
