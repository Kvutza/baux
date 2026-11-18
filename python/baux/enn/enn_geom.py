"""ENN geometry (`with_geometry`) and codomain (`stein`, `calibrate`) transforms."""

from __future__ import annotations

from dataclasses import replace
from functools import partial, singledispatch
from typing import cast, overload

import numpy as np

from .._codomain import Affine, AffineInput, Stiefel, StiefelInput
from ..config.optimizer import OptimizerConfig
from ..state import OptimizerState
from ..transforms import Transform
from .enn_state import ENNState, _affinetup, _stiefelarr, fit, posterior
from .posterior_flags import PosteriorFlags
from .surrogate_config import ENNSurrogate

_METRICS = ("euclidean", "conformal", "hyperbolic", "wasserstein")

type CodomainTarget = ENNState | OptimizerConfig | Transform | OptimizerState


def _replayopt(prev: OptimizerState, cfg: OptimizerConfig) -> OptimizerState:
    from ..functional import import_observations as _opt_import
    from ..functional import init as _opt_init
    from ..functional import tell as _opt_tell

    rebuilt = _opt_init(
        prev.spec if prev.spec is not None else prev.bounds,
        cfg,
        seed=prev.seed,
        device=prev.device,
    )
    if prev.num_observations == 0:
        return rebuilt
    x_obs, y_obs = prev.x_obs, prev.y_obs
    if x_obs.shape[0] == 0:
        return rebuilt
    fn = _opt_import if prev.identified else _opt_tell
    rebuilt, _ = fn(rebuilt, x_obs, y_obs, return_mu=False)
    return rebuilt


@singledispatch
def _geomdispatch(model: object, m: str, k: int) -> object:
    rust_inner = getattr(model, "_rust", None)
    rust_geom = getattr(rust_inner, "with_geometry", None)
    if callable(rust_geom):
        object.__setattr__(model, "_rust", rust_geom(m, k))
    else:
        method = getattr(model, "with_geometry", None)
        if callable(method):
            return method(m, k)
    object.__setattr__(model, "_geometry", (m, k))
    return model


@_geomdispatch.register
def _geomstate(model: ENNState, m: str, k: int) -> ENNState:
    rust_obj = model._rust.append_cow(metric=m, local_k=k)
    opts = dict(model.options)
    opts["geometry"] = m
    opts["local_k"] = k
    return replace(
        model,
        _rust=rust_obj,
        options=tuple(sorted(opts.items())),
        _metric=(m, k),
    )


def _geomcfg(model: OptimizerConfig, m: str, k: int) -> OptimizerConfig:
    if not isinstance(model.surrogate, ENNSurrogate):
        raise ValueError("with_geometry on OptimizerConfig requires ENNSurrogate")
    return replace(model, surrogate=replace(model.surrogate, geometry=m, local_k=k))


_geomdispatch.register(OptimizerConfig, _geomcfg)


@_geomdispatch.register
def _geomtrans(model: Transform, m: str, k: int) -> Transform:
    return model | Transform(
        f"with_geometry({m!r}, local_k={k})",
        partial(_geomcfg, m=m, k=k),
    )


@_geomdispatch.register
def _geomopt(model: OptimizerState, m: str, k: int) -> OptimizerState:
    return _replayopt(model, _geomcfg(model.config, m, k))


@overload
def with_geometry(model: ENNState, geometry: str, local_k: int = 4) -> ENNState: ...
@overload
def with_geometry(
    model: OptimizerConfig, geometry: str, local_k: int = 4
) -> OptimizerConfig: ...
@overload
def with_geometry(model: Transform, geometry: str, local_k: int = 4) -> Transform: ...
@overload
def with_geometry(
    model: OptimizerState, geometry: str, local_k: int = 4
) -> OptimizerState: ...
@overload
def with_geometry[T](model: T, geometry: str, local_k: int = 4) -> T: ...


def with_geometry(model: object, geometry: str, local_k: int = 4) -> object:
    """Return a model or `ENNState` configured with a Riemannian metric geometry."""
    m = str(geometry).strip().lower()
    k = int(local_k)
    if m not in _METRICS or k < 1:
        raise ValueError(f"invalid geometry={geometry!r} or local_k={local_k}")
    return _geomdispatch(model, m, k)


def _fitcodomain(
    state: ENNState,
    stiefel: StiefelInput | None,
    affine: AffineInput | None,
    stiefel_rank: int | None,
    calibrate_alpha: float | None,
) -> tuple[StiefelInput | None, AffineInput | None]:
    if stiefel is None and stiefel_rank is not None:
        stiefel = Stiefel.from_cov(state.y, rank=int(stiefel_rank))
    if affine is None and calibrate_alpha is not None:
        k_fit = min(10, max(1, len(state) - 1))
        p = fit(state, k=k_fit, num_candidates=20, num_samples=5)
        loo = posterior(state, state.x, p, flags=PosteriorFlags(exclude_nearest=True))
        aff = Affine.fit_wls(loo.mu, state.y, loo.se)
        if 0.0 < float(calibrate_alpha) < 1.0:
            c_q = aff.conformal_scale(
                loo.mu, state.y, loo.se, alpha=float(calibrate_alpha)
            )
            aff = Affine(aff.a, aff.b, c_q)
        affine = aff
    return stiefel, affine


@singledispatch
def _codomain(
    target: object,
    *,
    stiefel: StiefelInput | None = None,
    affine: AffineInput | None = None,
    stiefel_rank: int | None = None,
    calibrate_alpha: float | None = None,
) -> object:
    del stiefel, affine, stiefel_rank, calibrate_alpha
    raise TypeError(f"Unsupported target for codomain transform: {type(target)!r}")


@_codomain.register
def _costate(
    target: ENNState,
    *,
    stiefel: StiefelInput | None = None,
    affine: AffineInput | None = None,
    stiefel_rank: int | None = None,
    calibrate_alpha: float | None = None,
) -> ENNState:
    stiefel, affine = _fitcodomain(
        target, stiefel, affine, stiefel_rank, calibrate_alpha
    )
    st_arr, aff_tup = _stiefelarr(stiefel), _affinetup(affine)
    rust_obj = target._rust.append_cow(stiefel=st_arr, affine=aff_tup)
    opts = dict(target.options)
    if st_arr is not None:
        opts["stiefel"] = (st_arr.shape, st_arr.tobytes())
    if aff_tup is not None:
        opts["affine"] = aff_tup
    return replace(target, _rust=rust_obj, options=tuple(sorted(opts.items())))


def _cocfg(
    target: OptimizerConfig,
    *,
    stiefel: StiefelInput | None = None,
    affine: AffineInput | None = None,
    stiefel_rank: int | None = None,
    calibrate_alpha: float | None = None,
) -> OptimizerConfig:
    if not isinstance(target.surrogate, ENNSurrogate):
        raise ValueError("codomain transform on OptimizerConfig requires ENNSurrogate")
    sur = target.surrogate
    return replace(
        target,
        surrogate=replace(
            sur,
            stiefel=stiefel if stiefel is not None else sur.stiefel,
            affine=affine if affine is not None else sur.affine,
            stiefel_rank=stiefel_rank if stiefel_rank is not None else sur.stiefel_rank,
            calibrate_alpha=(
                calibrate_alpha if calibrate_alpha is not None else sur.calibrate_alpha
            ),
        ),
    )


_codomain.register(OptimizerConfig, _cocfg)


@_codomain.register
def _cotrans(
    target: Transform,
    *,
    stiefel: StiefelInput | None = None,
    affine: AffineInput | None = None,
    stiefel_rank: int | None = None,
    calibrate_alpha: float | None = None,
) -> Transform:
    label = (
        "stein()"
        if (stiefel is not None or stiefel_rank is not None)
        else "calibrate()"
    )
    return target | Transform(
        label,
        partial(
            _cocfg,
            stiefel=stiefel,
            affine=affine,
            stiefel_rank=stiefel_rank,
            calibrate_alpha=calibrate_alpha,
        ),
    )


@_codomain.register
def _coopt(
    target: OptimizerState,
    *,
    stiefel: StiefelInput | None = None,
    affine: AffineInput | None = None,
    stiefel_rank: int | None = None,
    calibrate_alpha: float | None = None,
) -> OptimizerState:
    cfg = _cocfg(
        target.config,
        stiefel=stiefel,
        affine=affine,
        stiefel_rank=stiefel_rank,
        calibrate_alpha=calibrate_alpha,
    )
    return _replayopt(target, cfg)


@overload
def stein(
    target: int | np.integer | Stiefel | np.ndarray | None = None,
    frame: None = None,
    *,
    rank: int | None = None,
) -> Transform: ...
@overload
def stein(
    target: ENNState,
    frame: StiefelInput | int | np.integer | None = None,
    *,
    rank: int | None = None,
) -> ENNState: ...
@overload
def stein(
    target: OptimizerConfig,
    frame: StiefelInput | int | np.integer | None = None,
    *,
    rank: int | None = None,
) -> OptimizerConfig: ...
@overload
def stein(
    target: Transform,
    frame: StiefelInput | int | np.integer | None = None,
    *,
    rank: int | None = None,
) -> Transform: ...
@overload
def stein(
    target: OptimizerState,
    frame: StiefelInput | int | np.integer | None = None,
    *,
    rank: int | None = None,
) -> OptimizerState: ...


def stein(
    target: CodomainTarget | int | np.integer | Stiefel | np.ndarray | None = None,
    frame: StiefelInput | int | np.integer | None = None,
    *,
    rank: int | None = None,
) -> CodomainTarget:
    """Apply Stiefel James-Stein contraction to a state, config, or Transform."""
    if target is None or isinstance(target, (int, np.integer)):
        r = (1 if rank is None else int(rank)) if target is None else int(target)
        return Transform(f"stein(rank={r})", partial(_cocfg, stiefel_rank=r))
    if frame is None and rank is None and isinstance(target, (Stiefel, np.ndarray)):
        return Transform("stein()", partial(_cocfg, stiefel=target))
    if frame is None and rank is None:
        return cast("CodomainTarget", _codomain(target, stiefel_rank=1))
    if rank is not None or isinstance(frame, (int, np.integer)):
        r = int(rank) if rank is not None else int(cast("int | np.integer", frame))
        return cast("CodomainTarget", _codomain(target, stiefel_rank=r))
    return cast("CodomainTarget", _codomain(target, stiefel=frame))


@overload
def calibrate(
    target: int | float | np.floating | AffineInput | None = None,
    affine: None = None,
    *,
    alpha: float | None = None,
) -> Transform: ...
@overload
def calibrate(
    target: ENNState,
    affine: AffineInput | int | float | np.floating | None = None,
    *,
    alpha: float | None = None,
) -> ENNState: ...
@overload
def calibrate(
    target: OptimizerConfig,
    affine: AffineInput | int | float | np.floating | None = None,
    *,
    alpha: float | None = None,
) -> OptimizerConfig: ...
@overload
def calibrate(
    target: Transform,
    affine: AffineInput | int | float | np.floating | None = None,
    *,
    alpha: float | None = None,
) -> Transform: ...
@overload
def calibrate(
    target: OptimizerState,
    affine: AffineInput | int | float | np.floating | None = None,
    *,
    alpha: float | None = None,
) -> OptimizerState: ...


def calibrate(
    target: CodomainTarget | int | float | np.floating | AffineInput | None = None,
    affine: AffineInput | int | float | np.floating | None = None,
    *,
    alpha: float | None = None,
) -> CodomainTarget:
    """Apply an Affine posterior location-scale map to a state, config, or Transform."""
    if target is None or isinstance(target, (int, float, np.floating)):
        a = (
            (0.0 if alpha is None else float(alpha))
            if target is None
            else float(target)
        )
        return Transform("calibrate()", partial(_cocfg, calibrate_alpha=a))
    if affine is None and alpha is None and isinstance(target, (Affine, tuple, list)):
        return Transform("calibrate()", partial(_cocfg, affine=target))
    if (
        alpha is not None
        or isinstance(affine, (int, float, np.floating))
        or affine is None
    ):
        val = (
            float(alpha)
            if alpha is not None
            else (
                0.0
                if affine is None
                else float(cast("int | float | np.floating", affine))
            )
        )
        return cast("CodomainTarget", _codomain(target, calibrate_alpha=val))
    return cast("CodomainTarget", _codomain(target, affine=affine))


__all__ = ["calibrate", "stein", "with_geometry"]
