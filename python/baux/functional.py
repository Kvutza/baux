"""Pure functional transitions (`init`, `ask`, `tell`, `step`, `scan`, `pmap`)."""

from __future__ import annotations

import sys as _sys
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Literal, cast, overload

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from .baux_rust import Key as RustKey
    from .experimental.train import (
        Batch,
        Metrics,
        Model,
        ScaleInput,
        SeedInput,
    )
    from .experimental.train import Optimizer as FbtOptimizer
    from .experimental.train import State as FbtState

from . import _portfolio as _port
from . import _scan, _seed
from . import _submit as _sub
from . import pytree as _pytree
from . import state as _state
from ._lazy import module_attr
from ._portfolio import PortfolioSpec, PortfolioState
from ._seed import DeviceLike, SeedLike, _readonly
from .bo import AskBatch, AskId
from .config.encode import supports
from .config.optimizer import OptimizerConfig
from .state import OptimizerState
from .transforms import Transform

Affine, Categorical, Stiefel, categorical = (
    _pytree.Affine,
    _pytree.Categorical,
    _pytree.Stiefel,
    _pytree.categorical,
)
digest, freeze, thaw = _state.digest, _state.freeze, _state.thaw
key, split, fold, pmap = _scan.key, _scan.split, _scan.fold, _scan.pmap
cancel, complete, import_observations, restart_region = (
    _sub.cancel,
    _sub.complete,
    _sub.import_observations,
    _sub.restart_region,
)

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "ENNState": (".enn.enn_state", "ENNState"),
    "Key": ("._rust", "Key"),
    "append": (".enn.enn_state", "append"),
    "calibrate": (".enn.enn_geom", "calibrate"),
    "enn_init": (".enn.enn_state", "enn_init"),
    "ensure_sync": (".enn.enn_state", "ensure_sync"),
    "fit": (".enn.enn_state", "fit"),
    "persist_index": (".enn.enn_state", "persist_index"),
    "posterior": (".enn.enn_state", "posterior"),
    "sample": (".enn.enn_state", "sample"),
    "stein": (".enn.enn_geom", "stein"),
    "with_geometry": (".enn.enn_geom", "with_geometry"),
}


def __getattr__(name: str) -> object:
    return module_attr(name, globals())


def _initfbt(
    domain: Model,
    raw_cfg: object,
    *,
    key: SeedLike | None,
    seed: SeedLike | None,
    device: DeviceLike | None,
    seq_len: int | None,
    steps: int,
) -> FbtState:
    from .experimental import train as _train

    if raw_cfg is not None and not isinstance(raw_cfg, _train.Optimizer):
        raise TypeError(f"expected experimental.Optimizer, got {type(raw_cfg)!r}")
    return _train.init(
        domain,
        raw_cfg,
        key=cast("SeedInput", key),
        seed=seed if isinstance(seed, (int, Generator)) else None,
        seq_len=seq_len,
        steps=steps,
        device="auto" if device is None else _seed._normdev(device),
    )


@overload
def init(
    domain: Model,
    config: FbtOptimizer | None = None,
    *,
    key: SeedInput = None,
    seed: int | Generator | None = None,
    device: str = "auto",
    seq_len: int | None = None,
    steps: int = 128,
) -> FbtState: ...
@overload
def init(
    domain: object,
    config: PortfolioSpec,
    *,
    key: SeedLike | None = None,
    seed: SeedLike | None = None,
    low: object = -1.0,
    high: object = 1.0,
    device: DeviceLike = "cpu",
) -> PortfolioState: ...
@overload
def init(
    domain: object,
    config: OptimizerConfig | Transform | None = None,
    *,
    pipe: OptimizerConfig | Transform | None = None,
    key: SeedLike | None = None,
    seed: SeedLike | None = None,
    low: object = -1.0,
    high: object = 1.0,
    device: DeviceLike = "cpu",
) -> OptimizerState: ...


def init(
    domain: object,
    config: OptimizerConfig | Transform | PortfolioSpec | FbtOptimizer | None = None,
    *,
    pipe: OptimizerConfig | Transform | PortfolioSpec | None = None,
    key: SeedLike | None = None,
    seed: SeedLike | None = None,
    low: object = -1.0,
    high: object = 1.0,
    device: DeviceLike | None = None,
    seq_len: int | None = None,
    steps: int = 128,
) -> OptimizerState | PortfolioState | FbtState:
    """Initialize an `OptimizerState`, `PortfolioState`, or `experimental.State`."""
    if config is not None and pipe is not None:
        raise ValueError("pass either `config` or `pipe`, not both")
    raw_cfg = pipe if config is None else config
    from .experimental import train as _train

    if isinstance(domain, (_train.Transformer, _train.Mhc, _train.Fbt)):
        return _initfbt(
            domain,
            raw_cfg,
            key=key,
            seed=seed,
            device=device,
            seq_len=seq_len,
            steps=steps,
        )
    bo_dev: DeviceLike = "cpu" if device is None else device
    if isinstance(raw_cfg, PortfolioSpec):
        return _port.portfolio_init(
            init,
            domain,
            raw_cfg,
            key=key,
            seed=seed,
            low=low,
            high=high,
            device=bo_dev,
        )
    if isinstance(raw_cfg, _train.Optimizer):
        raise TypeError(
            "experimental.Optimizer requires a Transformer or Fbt model in init()"
        )
    cfg = (
        OptimizerConfig()
        if raw_cfg is None
        else (raw_cfg() if isinstance(raw_cfg, Transform) else raw_cfg)
    )
    if not supports(cfg):
        raise ValueError(f"unsupported optimizer config: {cfg!r}")
    spec, bounds = _state._parsedomain(domain, low, high)
    cfg = _state._applytied(cfg, spec)
    base_seed = _seed._resolveseed(seed, key, _state._seedbytes(spec, bounds, cfg))
    return _state._buildstate(bounds, cfg, base_seed, _seed._normdev(bo_dev), spec)


@overload
def ask(
    state: PortfolioState, num_arms: int = 1
) -> tuple[PortfolioState, AskBatch]: ...
@overload
def ask(
    state: OptimizerState, num_arms: int = 1
) -> tuple[OptimizerState, AskBatch]: ...
@overload
def ask(
    state: OptimizerState | PortfolioState, num_arms: int = 1
) -> tuple[OptimizerState | PortfolioState, AskBatch]: ...


def ask(
    state: OptimizerState | PortfolioState,
    num_arms: int = 1,
) -> tuple[OptimizerState | PortfolioState, AskBatch]:
    """Pure transition `(state, num_arms) -> (next_state, batch)`."""
    if isinstance(state, PortfolioState):
        return _port.portfolio_ask(ask, state, num_arms)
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


@overload
def tell(
    state: PortfolioState,
    x: object,
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
    return_mu: bool = True,
) -> tuple[PortfolioState, np.ndarray]: ...
@overload
def tell(
    state: OptimizerState,
    x: object,
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
    return_mu: bool = True,
) -> tuple[OptimizerState, np.ndarray]: ...
@overload
def tell(
    state: OptimizerState | PortfolioState,
    x: object,
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
    return_mu: bool = True,
) -> tuple[OptimizerState | PortfolioState, np.ndarray]: ...


def tell(
    state: OptimizerState | PortfolioState,
    x: object,
    y: ArrayLike,
    *,
    y_var: ArrayLike | None = None,
    return_mu: bool = True,
) -> tuple[OptimizerState | PortfolioState, np.ndarray]:
    """Pure transition `(state, x, y) -> (next_state, fitted_mu)` without mutating."""
    if isinstance(state, PortfolioState):
        return _port.portfolio_tell(
            tell,
            import_observations,
            _sub._coercedpoints,
            state,
            x,
            y,
            y_var=y_var,
            return_mu=return_mu,
        )
    return _sub._submitpure(state, x, y, y_var, mode="tell", return_mu=return_mu)


def posterior_mu(state: OptimizerState | PortfolioState, x: object) -> np.ndarray:
    """Pure query of fitted posterior means at `x` in natural units."""
    if isinstance(state, PortfolioState):
        return _port.portfolio_mu(_sub._coercedpoints, state, x)
    x_arr = _sub._coercedpoints(state, x)
    if x_arr.ndim != 2 or x_arr.shape[1] != state.dim:
        raise ValueError(f"x must have shape (n, {state.dim}), got {x_arr.shape}")
    return _readonly(state._opt.posterior_mu(x_arr))


@overload
def step(
    state: FbtState,
    objective: ArrayLike,
    labels: ArrayLike,
    *,
    lr_scale: float | None = None,
) -> tuple[FbtState, Metrics]: ...
@overload
def step(
    state: PortfolioState,
    objective: Callable[[np.ndarray], ArrayLike],
    *,
    num_arms: int = 1,
    use_pytree: Literal[False] = False,
) -> tuple[PortfolioState, np.ndarray]: ...
@overload
def step(
    state: PortfolioState,
    objective: Callable[[object], ArrayLike],
    *,
    num_arms: int = 1,
    use_pytree: Literal[True],
) -> tuple[PortfolioState, np.ndarray]: ...
@overload
def step(
    state: OptimizerState,
    objective: Callable[[np.ndarray], ArrayLike],
    *,
    num_arms: int = 1,
    use_pytree: Literal[False] = False,
) -> tuple[OptimizerState, np.ndarray]: ...
@overload
def step(
    state: OptimizerState,
    objective: Callable[[object], ArrayLike],
    *,
    num_arms: int = 1,
    use_pytree: Literal[True],
) -> tuple[OptimizerState, np.ndarray]: ...


def step(
    state: OptimizerState | PortfolioState | FbtState,
    objective: Callable[[np.ndarray], ArrayLike]
    | Callable[[object], ArrayLike]
    | ArrayLike,
    labels: ArrayLike | None = None,
    *,
    num_arms: int = 1,
    use_pytree: bool = False,
    lr_scale: float | None = None,
) -> tuple[OptimizerState | PortfolioState, np.ndarray] | tuple[FbtState, Metrics]:
    """Execute one pure BO `(ask -> objective -> tell)` or neural training step."""
    from .experimental import train as _train

    if isinstance(state, _train.State):
        if labels is None:
            raise TypeError("step(state, tokens, labels) requires labels")
        if callable(objective):
            raise TypeError("step(state, tokens, labels) expects token arrays")
        return _train.step(state, objective, labels, lr_scale=lr_scale)
    if not callable(objective):
        raise TypeError(
            "step(optimizer_state, objective) requires a callable objective"
        )
    s1, batch = ask(state, num_arms)
    if use_pytree and state.spec is not None:
        tree_fn = cast("Callable[[object], ArrayLike]", objective)
        y = np.asarray(
            tree_fn(batch.stacked if num_arms > 1 else batch.params[0]), dtype=float
        )
    else:
        arr_fn = cast("Callable[[np.ndarray], ArrayLike]", objective)
        y = np.asarray(arr_fn(batch.points), dtype=float)
    s2, _ = tell(s1, batch, y, return_mu=False)
    return s2, _readonly(y)


@overload
def scan(
    state: FbtState,
    batches: Iterable[Batch],
    /,
    *,
    lr_scale: ScaleInput = None,
    prefetch: bool = False,
) -> tuple[FbtState, tuple[Metrics, ...]]: ...
@overload
def scan(
    state: FbtState,
    *,
    batches: Iterable[Batch],
    lr_scale: ScaleInput = None,
    prefetch: bool = False,
) -> tuple[FbtState, tuple[Metrics, ...]]: ...
@overload
def scan(
    state: PortfolioState,
    key: SeedLike | None,
    steps: int,
    eval_fn: Callable[..., ArrayLike],
    num_arms: int = 1,
) -> tuple[PortfolioState, RustKey, list[dict[str, object]]]: ...
@overload
def scan(
    state: OptimizerState,
    key: SeedLike | None,
    steps: int,
    eval_fn: Callable[..., ArrayLike],
    num_arms: int = 1,
) -> tuple[OptimizerState, RustKey, list[dict[str, object]]]: ...


def scan(
    state: OptimizerState | PortfolioState | FbtState,
    key: SeedLike | Iterable[Batch] | None = None,
    steps: int | None = None,
    eval_fn: Callable[..., ArrayLike] | None = None,
    num_arms: int = 1,
    *,
    batches: Iterable[Batch] | None = None,
    lr_scale: ScaleInput = None,
    prefetch: bool = False,
) -> (
    tuple[FbtState, tuple[Metrics, ...]]
    | tuple[OptimizerState | PortfolioState, RustKey, list[dict[str, object]]]
):
    """Fold BO rounds `(state, key, steps, eval_fn)` or neural `(state, batches)`."""
    from .experimental import train as _train

    if isinstance(state, _train.State):
        batch_src = key if batches is None else batches
        if not isinstance(batch_src, Iterable) or isinstance(batch_src, (str, bytes)):
            raise TypeError("scan(state, batches, ...) expects an iterable of batches")
        return _train.scan(
            state,
            cast("Iterable[Batch]", batch_src),
            lr_scale=lr_scale,
            prefetch=prefetch,
        )
    if steps is None or eval_fn is None:
        raise TypeError(
            "scan(state, key, steps, eval_fn[, num_arms]) requires steps and eval_fn"
        )
    return _scan.scan_loop(
        ask,
        tell,
        state,
        key,
        int(steps),
        eval_fn,
        num_arms=int(num_arms),
    )


if _pkg := _sys.modules.get(__package__ or "baux"):
    _pkg.__dict__["pmap"] = pmap

__all__ = [
    "Affine",
    "Categorical",
    "OptimizerState",
    "Stiefel",
    "ask",
    "cancel",
    "categorical",
    "complete",
    "digest",
    "fold",
    "freeze",
    "import_observations",
    "init",
    "key",
    "pmap",
    "posterior_mu",
    "restart_region",
    "scan",
    "split",
    "step",
    "tell",
    "thaw",
]
