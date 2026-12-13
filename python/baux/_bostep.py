"""Pure single-region BO transitions (`init_bo`, `ask_bo`, `tell_bo`)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import _seed
from . import _submit as _sub
from . import state as _state
from ._seed import DeviceLike, SeedLike, _readonly
from .bo import AskBatch, AskId
from .config.encode import supports
from .config.optimizer import OptimizerConfig
from .state import OptimizerState


def init_bo(
    domain: object,
    cfg: OptimizerConfig | None = None,
    *,
    key: SeedLike | None = None,
    seed: SeedLike | None = None,
    low: object = 0.0,
    high: object = 1.0,
    device: DeviceLike = "cpu",
) -> OptimizerState:
    """Create an immutable single-region BO `OptimizerState`."""
    resolved = OptimizerConfig() if cfg is None else cfg
    if not supports(resolved):
        raise ValueError(f"unsupported optimizer config: {resolved!r}")
    spec, bounds = _state._parsedomain(domain, low, high)
    resolved = _state._applytied(resolved, spec)
    base_seed = _seed._resolveseed(seed, key, _state._seedbytes(spec, bounds, resolved))
    return _state._buildstate(bounds, resolved, base_seed, _seed._normdev(device), spec)


def ask_bo(
    state: OptimizerState,
    num_arms: int = 1,
) -> tuple[OptimizerState, AskBatch]:
    """Pure single-region transition `(state, num_arms) -> (next_state, batch)`."""
    arms = int(num_arms)
    if arms <= 0:
        raise ValueError(f"num_arms must be > 0, got {arms}")
    step_seed = _seed._foldseed(state.seed, state.epoch + 1)
    before = set(state._opt.pending_ids() or ())
    next_opt, raw = state._opt.ask(arms, seed=step_seed)
    points = _readonly(raw)
    after = next_opt.pending_ids() or ()
    new_raw = tuple(int(i) for i in after if i not in before)
    if len(new_raw) == points.shape[0]:
        logical_ids = new_raw
    else:
        base_id = (state.epoch + 1) << 32
        logical_ids = tuple(base_id + i for i in range(points.shape[0]))
    next_state = _state._snapshot(state, next_opt)
    batch = AskBatch(
        ids=tuple(AskId(i) for i in logical_ids),
        points=points,
        spec=state.spec,
        weights=next_state.metric_weights,
    )
    return next_state, batch


def tell_bo(
    state: OptimizerState,
    x: object,
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
    return_mu: bool = True,
) -> tuple[OptimizerState, np.ndarray]:
    """Pure single-region transition `(state, x, y) -> (next_state, fitted_mu)`."""
    return _sub._submitpure(state, x, y, y_var, mode="tell", return_mu=return_mu)
