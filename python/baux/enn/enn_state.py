"""Functional ENN transitions (`enn_init`, `append`, `posterior`, `sample`, `fit`)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Unpack

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from .. import _rust
from .._codomain import Affine, AffineInput, Stiefel, StiefelInput
from .._lazy import module_attr
from .._seed import SeedLike, _readonly, _resolveseed
from ..index import NeighborIndex, Storage
from . import enn_query as _eq
from .enn_normal import ENNNormal
from .enn_params import ENNParams
from .posterior_flags import (
    _INDEX_KINDS,
    _VALID_OPTS,
    DiagonalMetric,
    EnnInitKw,
    PosteriorFlags,
    metric_options,
)

type AffineVecs = tuple[list[float], list[float], list[float]]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "Log": (".._embeddings", "Log"),
    "Periodic": (".._embeddings", "Periodic"),
    "Simplex": (".._embeddings", "Simplex"),
    "Space": ("..pytree", "Space"),
    "calibrate": (".enn_geom", "calibrate"),
    "stein": (".enn_geom", "stein"),
    "with_geometry": (".enn_geom", "with_geometry"),
}


def __getattr__(name: str) -> object:
    return module_attr(name, globals())


def _stiefelarr(stiefel: StiefelInput | None) -> np.ndarray | None:
    if stiefel is None:
        return None
    return (
        stiefel.loadings
        if isinstance(stiefel, Stiefel)
        else np.asarray(stiefel, dtype=float)
    )


def _affinetup(affine: AffineInput | None) -> AffineVecs | None:
    if affine is None:
        return None
    a, b, c = (affine.a, affine.b, affine.c) if isinstance(affine, Affine) else affine
    return (
        np.asarray(a, dtype=float).ravel().tolist(),
        np.asarray(b, dtype=float).ravel().tolist(),
        np.asarray(c, dtype=float).ravel().tolist(),
    )


@dataclass(frozen=True)
class ENNState(_eq._ENNQueries):
    """Immutable value token representing an Epistemic Nearest Neighbors index."""

    _rust: _rust.ENN
    scale_x: bool = False
    options: tuple[tuple[str, object], ...] = ()
    _index_driver: NeighborIndex = NeighborIndex.FLAT
    _metric: tuple[str, int] = ("euclidean", 4)
    _has_yvar: bool | None = None

    @property
    def x(self) -> np.ndarray:
        """Read-only observed inputs array."""
        return _readonly(self._rust.x_obs())

    @property
    def y(self) -> np.ndarray:
        """Read-only observed targets array."""
        return _readonly(self._rust.y_obs())

    @property
    def y_var(self) -> np.ndarray | None:
        """Read-only observation variances array, if present."""
        v = self._rust.yvar_obs()
        return None if v is None else _readonly(v)

    def __len__(self) -> int:
        return len(self._rust)

    @property
    def num_dim(self) -> int:
        """Return input feature dimension."""
        return int(self._rust.num_dim)

    @property
    def num_outputs(self) -> int:
        """Return number of output metrics."""
        return int(self._rust.num_outputs)

    @property
    def rust_backend(self) -> _rust.ENN:
        """Rust surrogate implementation."""
        return self._rust

    @property
    def device(self) -> str:
        """Surrogate device name."""
        d = getattr(self._rust, "device", "cpu")
        return str(d() if callable(d) else d)

    @property
    def index_kind(self) -> str:
        """Kind of neighbor index backing this model."""
        k = getattr(self._rust, "index_kind", None)
        if k is not None:
            return str(k() if callable(k) else k)
        return _INDEX_KINDS.get(self._index_driver, "exact")

    @property
    def diagonal_metric(self) -> DiagonalMetric | None:
        """Diagonal metric parameters if metric learning is enabled."""
        dm = getattr(self._rust, "diagonal_metric", None)
        raw = dm() if callable(dm) else dm
        if isinstance(raw, DiagonalMetric):
            return raw
        if isinstance(raw, Mapping):
            return DiagonalMetric.from_dict(raw)
        return None

    @property
    def metric(self) -> DiagonalMetric | None:
        """Metric parameters if metric learning is enabled."""
        return self.diagonal_metric

    @property
    def y_bounds(self) -> np.ndarray:
        """Target value bounds per metric."""
        return np.asarray(self._rust.y_bounds, dtype=float)

    @property
    def index_stale(self) -> bool:
        """Whether the neighbor index has un-synchronized observations."""
        s = getattr(self._rust, "index_stale", None)
        return bool(s() if callable(s) else s) if s is not None else False

    def memory_bytes(self) -> int:
        """Memory footprint of the neighbor index and model in bytes."""
        mb = getattr(self._rust, "memory_bytes", None)
        if callable(mb):
            return int(mb())
        return int(self._rust.index_bytes())

    def release_pages(self) -> object:
        """Release unused memory pages back to the operating system."""
        rp = getattr(self._rust, "release_pages", None)
        return rp() if callable(rp) else None

    @property
    def key(self) -> _rust.Key:
        """Return content-addressed deterministic PRNG key for this state."""
        v = self.y_var
        buf = (
            repr((self.x.shape, self.y.shape, self.scale_x, self._metric)).encode(
                "utf-8"
            )
            + np.ascontiguousarray(self.x, dtype=float).tobytes()
            + np.ascontiguousarray(self.y, dtype=float).tobytes()
            + (b"" if v is None else np.ascontiguousarray(v, dtype=float).tobytes())
            + np.ascontiguousarray(self.y_bounds, dtype=float).tobytes()
            + repr(self.options).encode("utf-8")
        )
        return _rust.Key.from_bytes(buf)

    def ensure_sync(self) -> ENNState:
        """Synchronize pending observations with the neighbor index."""
        return ensure_sync(self)

    def persist_index(self) -> ENNState:
        """Persist the neighbor index to storage."""
        return persist_index(self)

    def schedule_flush(self) -> ENNState:
        """Schedule a flush of pending observations to backing storage."""
        return replace(self, _rust=self._rust.schedule_flush())

    def index_bytes(self) -> int:
        """Return memory footprint of the neighbor index in bytes."""
        return self.memory_bytes()


def _optpath(val: object) -> str | None:
    if val is None:
        return None
    if isinstance(val, (str, os.PathLike)):
        return os.fspath(val)
    raise TypeError(f"expected path-like value, got {type(val)!r}")


def _parsedriver(raw: object) -> NeighborIndex:
    if isinstance(raw, NeighborIndex):
        return raw
    if isinstance(raw, str) and raw.lower() in _eq._INDEX_ALIASES:
        return _eq._INDEX_ALIASES[raw.lower()]
    raise ValueError(f"Unknown index_driver: {raw}")


def _buildrust(
    x: np.ndarray,
    y: np.ndarray,
    yvar: np.ndarray | None,
    scale_x: bool,
    options: Mapping[str, object],
) -> tuple[NeighborIndex, _rust.ENN]:
    idx_arg = options.get("index")
    resolved, raw_index = _eq._resolveindex(
        _parsedriver(options.get("index_driver", NeighborIndex.FLAT)),
        idx_arg if isinstance(idx_arg, (NeighborIndex, str)) else None,
        options.get("device"),
    )
    work_dir = _optpath(options.get("work_dir"))
    enn_st = options.get("enn_storage")
    st_raw = options.get("storage")
    storage = _eq._resolvestorage(
        resolved,
        enn_st if isinstance(enn_st, str) else None,
        st_raw if isinstance(st_raw, (Storage, str)) else None,
        work_dir,
    )
    yb = options.get("y_bounds")
    extra_kw: dict[str, object] = {}
    if (metric := metric_options(options)) is not None:
        extra_kw["metric"] = metric
    if (cp := _optpath(options.get("config_path"))) is not None:
        extra_kw["config_path"] = cp
    model = _rust.ENN(
        train_x=x,
        train_y=y,
        train_yvar=yvar,
        scale_x=scale_x,
        index_driver=_eq._rustname(resolved),
        work_dir=work_dir,
        enn_storage=storage,
        y_bounds=None if yb is None else np.asarray(yb, dtype=float),
        index=raw_index,
        **extra_kw,
    )
    return resolved, model


def _parsegeom(options: Mapping[str, object]) -> tuple[str, int]:
    geom = str(options.get("geometry", "euclidean")).strip().lower()
    if geom not in ("euclidean", "conformal", "hyperbolic", "wasserstein"):
        raise ValueError(f"invalid geometry={options.get('geometry')!r}")
    lk_raw = options.get("local_k", 4)
    local_k = int(lk_raw) if isinstance(lk_raw, (int, np.integer)) else 4
    if local_k < 1:
        raise ValueError(f"invalid local_k={local_k}")
    return geom, local_k


def _applyextra(
    rust_model: _rust.ENN,
    st_arr: np.ndarray | None,
    aff_tup: AffineVecs | None,
    geom: str,
    local_k: int,
) -> _rust.ENN:
    use_geom = geom != "euclidean" or local_k != 4
    if st_arr is None and aff_tup is None and not use_geom:
        return rust_model
    return rust_model.append_cow(
        stiefel=st_arr,
        affine=aff_tup,
        metric=geom if use_geom else None,
        local_k=local_k if use_geom else None,
    )


def _as2d(arr: ArrayLike, row_vec: bool) -> np.ndarray:
    out = _readonly(arr)
    if out.ndim == 1:
        return _readonly(out.reshape(1, -1) if row_vec else out.reshape(-1, 1))
    return out


def _reinityvar(
    state: ENNState, x_in: np.ndarray, y_in: np.ndarray, yvar_in: np.ndarray
) -> ENNState:
    raw_opts: dict[str, object] = dict(state.options)
    st_saved = raw_opts.pop("stiefel", None)
    aff_saved = raw_opts.pop("affine", None)
    st_arg = (
        np.frombuffer(st_saved[1], dtype=float).reshape(st_saved[0]).copy()
        if isinstance(st_saved, tuple)
        and len(st_saved) == 2
        and isinstance(st_saved[1], bytes)
        else None
    )
    if state._metric != ("euclidean", 4):
        raw_opts["geometry"], raw_opts["local_k"] = state._metric
    if np.any(np.isfinite(state.y_bounds)):
        raw_opts["y_bounds"] = state.y_bounds
    aff_arg: AffineInput | None = (
        aff_saved if isinstance(aff_saved, (Affine, tuple, list)) else None
    )
    return _enninitmap(
        x_in,
        y_in,
        yvar_in,
        scale_x=state.scale_x,
        stiefel=st_arg,
        affine=aff_arg,
        options=raw_opts,
    )


def _enninitmap(
    train_x: ArrayLike,
    train_y: ArrayLike,
    train_yvar: ArrayLike | None,
    *,
    scale_x: bool,
    stiefel: StiefelInput | None,
    affine: AffineInput | None,
    options: Mapping[str, object],
) -> ENNState:
    unknown = set(options) - _VALID_OPTS
    if unknown:
        raise TypeError(f"Unexpected keyword argument: {sorted(unknown)[0]!r}")
    x, y, yvar = _eq._inputs(train_x, train_y, train_yvar)
    geom, local_k = _parsegeom(options)
    resolved, base_model = _buildrust(x, y, yvar, scale_x, options)
    st_arr, aff_tup = _stiefelarr(stiefel), _affinetup(affine)
    rust_model = _applyextra(base_model, st_arr, aff_tup, geom, local_k)
    opts_map: dict[str, object] = {
        k: v for k, v in options.items() if not isinstance(v, np.ndarray)
    }
    if st_arr is not None:
        opts_map["stiefel"] = (st_arr.shape, st_arr.tobytes())
    if aff_tup is not None:
        opts_map["affine"] = aff_tup
    has_yvar = True if yvar is not None else (False if x.shape[0] > 0 else None)
    return ENNState(
        _rust=rust_model,
        scale_x=scale_x,
        options=tuple(sorted(opts_map.items())),
        _index_driver=resolved,
        _metric=(geom, local_k),
        _has_yvar=has_yvar,
    )


def enn_init(
    train_x: ArrayLike,
    train_y: ArrayLike,
    train_yvar: ArrayLike | None = None,
    *,
    scale_x: bool = False,
    stiefel: StiefelInput | None = None,
    affine: AffineInput | None = None,
    **options: Unpack[EnnInitKw],
) -> ENNState:
    """Construct an immutable `ENNState` without mutating caller arrays."""
    return _enninitmap(
        train_x,
        train_y,
        train_yvar,
        scale_x=scale_x,
        stiefel=stiefel,
        affine=affine,
        options=options,
    )


def append(
    state: ENNState,
    x: ArrayLike,
    y: ArrayLike,
    y_var: ArrayLike | None = None,
) -> ENNState:
    """Return a new `ENNState` with appended rows via COW, leaving `state` intact."""
    x_in, y_in, yvar_in = _eq._inputs(
        _as2d(x, True), _as2d(y, False), None if y_var is None else _as2d(y_var, False)
    )
    if x_in.shape[1] != state.num_dim or y_in.shape[1] != state.num_outputs:
        raise ValueError(
            f"shape mismatch: expected (*, {state.num_dim}) "
            f"and (*, {state.num_outputs})"
        )
    if state._has_yvar is not None and state._has_yvar != (yvar_in is not None):
        raise ValueError("y_var presence must match existing ENNState")
    if x_in.shape[0] == 0:
        return replace(state, _rust=state._rust.fork())
    if len(state) == 0 and state._has_yvar is None and yvar_in is not None:
        return _reinityvar(state, x_in, y_in, yvar_in)
    return replace(
        state,
        _rust=state._rust.append_cow(x_in, y_in, yvar_in),
        _has_yvar=(yvar_in is not None),
    )


def posterior(
    state: ENNState,
    x: ArrayLike,
    params: ENNParams,
    *,
    flags: PosteriorFlags | None = None,
) -> ENNNormal:
    """Pure posterior query on an immutable `ENNState`."""
    return state.posterior(x, params, flags=flags)


def sample(
    state: ENNState,
    x: ArrayLike,
    params: ENNParams,
    *,
    key: _rust.Key | bytes | int | None = None,
    num_draws: int = 1,
    seeds: _eq.SeedSeq | None = None,
    flags: PosteriorFlags | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure posterior function draw on an immutable `ENNState`."""
    if seeds is None:
        if key is None:
            qx = _rust.Key.from_bytes(np.ascontiguousarray(x, dtype=float).tobytes())
            root = state.key.fold(qx.seed())
        else:
            root = key if isinstance(key, _rust.Key) else _rust.Key(key)
        fn_seeds: _eq.SeedSeq = [
            int(sk.seed()) & ((1 << 63) - 1) for sk in root.split_n(int(num_draws))
        ]
    else:
        fn_seeds = (
            [int(seeds)]
            if isinstance(seeds, (int, np.integer)) and not isinstance(seeds, bool)
            else seeds
        )
    return state.posterior_draw(x, params, function_seeds=fn_seeds, flags=flags)


def fit(
    state: ENNState,
    k: int = 10,
    *,
    num_candidates: int = 100,
    num_samples: int = 10,
    infer_aleatoric: bool = True,
    key: SeedLike | None = None,
    seed: int | Generator | None = None,
    warm: ENNParams | None = None,
) -> ENNParams:
    """Pure stateless hyperparameter fit returning `ENNParams` for an `ENNState`."""
    default_key: SeedLike | None = (
        state.key.fold(int(k)).fold(int(num_samples))
        if (seed is None and key is None)
        else key
    )
    fit_seed = _resolveseed(seed, default_key)
    rust_warm = (
        None
        if warm is None
        else _rust.ENNParams(
            warm.k_neighbors, warm.epistemic_scale, warm.aleatoric_scale
        )
    )
    res = _rust.fit_model(
        state._rust,
        int(k),
        int(num_candidates),
        int(num_samples),
        bool(infer_aleatoric),
        int(fit_seed),
        rust_warm,
    )
    return ENNParams(res.k_neighbors, res.epistemic_scale, res.aleatoric_scale)


def ensure_sync(state: ENNState) -> ENNState:
    """Sync pending observations with the neighbor index and return updated state."""
    if not isinstance(state, ENNState):
        raise TypeError(f"Expected ENNState, got {type(state)}")
    return replace(state, _rust=state._rust.ensure_sync())


def persist_index(state: ENNState) -> ENNState:
    """Persist the neighbor index to storage, returning an updated state."""
    if not isinstance(state, ENNState):
        raise TypeError(f"Expected ENNState, got {type(state)}")
    return replace(state, _rust=state._rust.persist_index())


__all__ = [
    "Affine",
    "ENNState",
    "EnnInitKw",
    "Stiefel",
    "append",
    "enn_init",
    "ensure_sync",
    "fit",
    "persist_index",
    "posterior",
    "sample",
]
