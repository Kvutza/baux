"""Query and sampling methods mixed into `ENNState`."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike

from .._seed import DeviceLike
from ..index import INDEX_NAMES, NeighborIndex, Storage
from .enn_normal import ENNNormal
from .neighbors import NeighborData
from .posterior_flags import ENNParams, PosteriorFlags

if TYPE_CHECKING:
    from ..bx import ENN as RustENN
    from ..bx import Posterior as RustPosterior

type SeedSeq = int | np.integer | Sequence[int | np.integer] | np.ndarray


@dataclass(frozen=True)
class DrawInternals:
    """Intermediate neighbor weights and moments for an ENN draw."""

    idx: np.ndarray
    w_normalized: np.ndarray
    l2: np.ndarray
    mu: np.ndarray
    se: np.ndarray
    se_epi: np.ndarray
    se_ale: np.ndarray


@dataclass(frozen=True)
class WeightedStats:
    """Normalized neighbor weights and predictive moments for ENN queries."""

    w_normalized: np.ndarray
    l2: np.ndarray
    mu: np.ndarray
    se: np.ndarray
    se_epi: np.ndarray
    se_ale: np.ndarray


class _DLPackInput(Protocol):
    def __dlpack_device__(self) -> tuple[int, int]: ...


_DEVICE_DRIVERS = {
    "cpu": NeighborIndex.FLAT,
    "metal": NeighborIndex.METAL,
    "cuda": NeighborIndex.CUDA,
    "webgpu": NeighborIndex.WEBGPU,
}
_INDEX_ALIASES = {
    "exact": NeighborIndex.FLAT,
    "flat": NeighborIndex.FLAT,
    "hnsw": NeighborIndex.USEARCH,
    "usearch": NeighborIndex.USEARCH,
    "tree": NeighborIndex.BPANN_DISK,
    "bpann": NeighborIndex.BPANN_DISK,
    "bpann_disk": NeighborIndex.BPANN_DISK,
    "metal": NeighborIndex.METAL,
    "cuda": NeighborIndex.CUDA,
    "webgpu": NeighborIndex.WEBGPU,
    "auto": NeighborIndex.AUTO,
}


def _inputs(
    train_x: ArrayLike, train_y: ArrayLike, train_yvar: ArrayLike | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    tx = np.asarray(train_x, dtype=float)
    ty = np.asarray(train_y, dtype=float)
    if ty.ndim == 1:
        ty = ty.reshape(-1, 1)
    if tx.ndim != 2 or ty.ndim != 2 or tx.shape[0] != ty.shape[0]:
        raise ValueError((tx.shape, ty.shape))
    if not np.isfinite(tx).all() or not np.isfinite(ty).all():
        raise ValueError("train_x and train_y must be finite")
    tyvar = None
    if train_yvar is not None:
        tyvar = np.asarray(train_yvar, dtype=float)
        if tyvar.ndim == 1:
            tyvar = tyvar.reshape(-1, 1)
        if tyvar.ndim != 2 or ty.shape != tyvar.shape:
            raise ValueError((ty.shape, tyvar.shape))
        if not np.isfinite(tyvar).all() or np.any(tyvar < 0.0):
            raise ValueError("train_yvar must be finite and non-negative")
    return tx, ty, tyvar


def _rustname(index_driver: NeighborIndex) -> str:
    if index_driver not in INDEX_NAMES:
        raise ValueError(f"Unsupported index driver: {index_driver}")
    name = INDEX_NAMES[index_driver]
    if name in ("cuda", "cuvs", "cuvs_cagra"):
        try:
            import importlib

            importlib.import_module("libcuvs").load_library()
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ):
            pass
    return name


def _resolvedriver(
    index_driver: NeighborIndex, device: DeviceLike | None
) -> NeighborIndex:
    if device is None or index_driver != NeighborIndex.FLAT:
        return index_driver
    kind = str(getattr(device, "kind", device)).lower()
    if kind not in _DEVICE_DRIVERS:
        raise ValueError(f"Unsupported device: {device!r}")
    return _DEVICE_DRIVERS[kind]


def _resolveindex(
    index_driver: NeighborIndex,
    index: NeighborIndex | str | None,
    device: DeviceLike | None,
) -> tuple[NeighborIndex, str | None]:
    if index is None:
        return _resolvedriver(index_driver, device), None
    if isinstance(index, NeighborIndex):
        return _resolvedriver(index, device), None
    key = str(index).lower()
    if key in _INDEX_ALIASES:
        return _resolvedriver(_INDEX_ALIASES[key], device), None
    return _resolvedriver(index_driver, device), str(index)


def _resolvestorage(
    index_driver: NeighborIndex,
    enn_storage: str | None,
    storage: Storage | str | None,
    work_dir: str | os.PathLike[str] | None,
) -> str | None:
    if storage is not None:
        enn_storage = str(getattr(storage, "value", storage))
    has_dir = work_dir is not None
    if index_driver == NeighborIndex.BPANN_DISK and enn_storage is None and has_dir:
        return "disk"
    return enn_storage


def _rustseeds(function_seeds: SeedSeq) -> list[int]:
    if isinstance(function_seeds, (int, np.integer)):
        return [int(function_seeds)]
    return [int(s) for s in np.asarray(function_seeds, dtype=np.int64).tolist()]


def _finaldraw(
    x: np.ndarray, draws: np.ndarray, idx: Sequence[Sequence[int]] | None
) -> tuple[np.ndarray, np.ndarray]:
    draws_arr = np.asarray(draws, dtype=float)
    if draws_arr.ndim != 3:
        raise ValueError(
            "function draws must be 3D (num_samples, batch, metrics), "
            f"got {draws_arr.shape}"
        )
    draws_arr = np.transpose(draws_arr, (1, 2, 0))
    idx_arr = np.array(idx, dtype=int) if idx else np.zeros((x.shape[0], 0), dtype=int)
    return draws_arr, idx_arr


def _as2d(arr: ArrayLike) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    return out.reshape(-1, 1) if out.ndim == 1 else out


def _singlequery(x: ArrayLike, num_dim: int) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_mat = x_arr.reshape(1, -1)
    elif x_arr.ndim == 2 and x_arr.shape[0] == 1:
        x_mat = x_arr
    else:
        raise ValueError(
            f"query array must be 1D or 2D with batch size 1, got shape {x_arr.shape}"
        )
    if x_mat.shape[1] != num_dim:
        raise ValueError(
            f"expected query with {num_dim} features, got {x_mat.shape[1]}"
        )
    return x_mat


class _ENNQueries:
    """Query, draw, neighbor, and device-posterior methods for `ENNState`."""

    if TYPE_CHECKING:

        @property
        def _rust(self) -> RustENN: ...
        @property
        def y(self) -> np.ndarray: ...
        @property
        def y_var(self) -> np.ndarray | None: ...
        @property
        def y_bounds(self) -> np.ndarray: ...
        @property
        def num_dim(self) -> int: ...
        @property
        def num_outputs(self) -> int: ...
        def __len__(self) -> int: ...

    def posterior(
        self,
        x: ArrayLike,
        params: ENNParams,
        *,
        flags: PosteriorFlags | None = None,
    ) -> ENNNormal:
        """Compute posterior normal moments at query points."""
        flags = PosteriorFlags() if flags is None else flags
        mu, se, se_epi, se_ale, idx = self._rust.posterior(
            np.asarray(x, dtype=float),
            k_neighbors=int(params.k_neighbors),
            epistemic_scale=float(params.epistemic_scale),
            aleatoric_scale=float(params.aleatoric_scale),
            exclude_nearest=bool(flags.exclude_nearest),
            observation_noise=bool(flags.observation_noise),
            tie_mode=int(bool(flags.tie_neighbors)),
        )
        idx_arr = np.asarray(idx, dtype=int) if idx is not None else None
        return ENNNormal(mu, se, se_epi, se_ale, idx=idx_arr, y_bounds=self.y_bounds)

    def posterior_draw(
        self,
        x: ArrayLike,
        params: ENNParams,
        *,
        function_seeds: SeedSeq,
        flags: PosteriorFlags | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw deterministic posterior function samples at query points."""
        flags = PosteriorFlags() if flags is None else flags
        draws, idx = self._rust.posterior_draw(
            np.asarray(x, dtype=float),
            k_neighbors=int(params.k_neighbors),
            epistemic_scale=float(params.epistemic_scale),
            aleatoric_scale=float(params.aleatoric_scale),
            function_seeds=_rustseeds(function_seeds),
            exclude_nearest=bool(flags.exclude_nearest),
            observation_noise=bool(flags.observation_noise),
            tie_mode=int(bool(flags.tie_neighbors)),
        )
        return _finaldraw(np.asarray(x, dtype=float), draws, idx)

    def conditional_posterior(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        x_query: ArrayLike,
        params: ENNParams,
        *,
        yvar_obs: ArrayLike | None = None,
        flags: PosteriorFlags | None = None,
    ) -> ENNNormal:
        """Compute posterior moments conditioned on hypothetical observations."""
        del yvar_obs
        flags = PosteriorFlags() if flags is None else flags
        x_whatif, y_whatif = np.asarray(x_obs, dtype=float), _as2d(y_obs)
        xq = np.asarray(x_query, dtype=float)
        mu, se, se_epi, se_ale, _ = self._rust.conditional_posterior(
            x_whatif,
            y_whatif,
            xq,
            k_neighbors=int(params.k_neighbors),
            epistemic_scale=float(params.epistemic_scale),
            aleatoric_scale=float(params.aleatoric_scale),
            exclude_nearest=bool(flags.exclude_nearest),
            observation_noise=bool(flags.observation_noise),
            tie_mode=int(bool(flags.tie_neighbors)),
        )
        return ENNNormal(mu, se, se_epi, se_ale, y_bounds=self.y_bounds)

    def conditional_draw(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        x_query: ArrayLike,
        params: ENNParams,
        *,
        function_seeds: SeedSeq,
        yvar_obs: ArrayLike | None = None,
        flags: PosteriorFlags | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw posterior function samples conditioned on hypothetical observations."""
        del yvar_obs
        flags = PosteriorFlags() if flags is None else flags
        x_whatif, y_whatif = np.asarray(x_obs, dtype=float), _as2d(y_obs)
        xq = np.asarray(x_query, dtype=float)
        if x_whatif.shape[0] == 0:
            return self.posterior_draw(
                xq, params, function_seeds=function_seeds, flags=flags
            )
        draws, idx = self._rust.conditional_draw(
            x_whatif,
            y_whatif,
            xq,
            k_neighbors=int(params.k_neighbors),
            epistemic_scale=float(params.epistemic_scale),
            aleatoric_scale=float(params.aleatoric_scale),
            function_seeds=_rustseeds(function_seeds),
            exclude_nearest=bool(flags.exclude_nearest),
            observation_noise=bool(flags.observation_noise),
            tie_mode=int(bool(flags.tie_neighbors)),
        )
        return _finaldraw(xq, draws, idx)

    def nearest_neighbors(
        self,
        x: ArrayLike,
        *,
        search_k: int,
        exclude_nearest: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query nearest neighbor squared distances and indices."""
        dist2s, idx = self._rust.nearest_neighbors(
            np.asarray(x, dtype=float), int(search_k), bool(exclude_nearest)
        )
        return np.asarray(dist2s, dtype=float), np.asarray(idx, dtype=int)

    def neighbors(
        self,
        x: ArrayLike,
        k: int = 1,
        *,
        exclude_nearest: bool = False,
    ) -> np.ndarray:
        """Get k nearest neighbor indices for a 1D query point."""
        x_mat = _singlequery(x, self.num_dim)
        if exclude_nearest and len(self) <= 1:
            raise ValueError(
                "exclude_nearest=True requires at least 2 observations, "
                f"got {len(self)}"
            )
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        return np.asarray(
            self._rust.neighbors(x_mat, int(k), bool(exclude_nearest))[0],
            dtype=int,
        )

    def posterior_neighbors(
        self,
        x: ArrayLike,
        *,
        search_k: int,
        flags: PosteriorFlags | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query posterior neighbor squared distances and indices."""
        flags = PosteriorFlags() if flags is None else flags
        dist2s, idx = self._rust.posterior_neighbors(
            np.asarray(x, dtype=float),
            int(search_k),
            bool(flags.exclude_nearest),
            bool(flags.tie_neighbors),
        )
        return np.asarray(dist2s, dtype=float), np.asarray(idx, dtype=int)

    def draw_internals(
        self,
        x: ArrayLike,
        params: ENNParams,
        *,
        function_seeds: SeedSeq,
        flags: PosteriorFlags | None = None,
    ) -> DrawInternals:
        """Compute intermediate neighbor weights and moments for an ENN draw."""
        del function_seeds
        flags = PosteriorFlags() if flags is None else flags
        normal = self.posterior(x, params, flags=flags)
        dist2s, idx = self.posterior_neighbors(
            x, search_k=int(params.k_neighbors), flags=flags
        )
        epi = float(params.epistemic_scale)
        ale = float(params.aleatoric_scale)
        d2 = np.asarray(dist2s, dtype=float)[:, :, np.newaxis]
        var_total = 1e-6 + epi * d2 + ale
        if self.y_var is not None and idx.size > 0:
            yv = np.asarray(self.y_var, dtype=float)[idx]
            y_std = np.std(np.asarray(self.y, dtype=float), axis=0)
            y_scale_sq = np.where(y_std > 1e-12, y_std**2, 1.0)
            var_total = var_total + yv / y_scale_sq[np.newaxis, np.newaxis, :]
        else:
            var_total = np.repeat(var_total, self.num_outputs, axis=2)
        raw_w = 1.0 / np.maximum(var_total, 1e-12)
        w_norm = raw_w / np.maximum(np.sum(raw_w, axis=1, keepdims=True), 1e-12)
        return DrawInternals(
            idx=idx,
            w_normalized=w_norm,
            l2=np.sqrt(np.sum(w_norm**2, axis=1)),
            mu=normal.mu,
            se=normal.se,
            se_epi=normal.se_epi,
            se_ale=normal.se_ale,
        )

    def neighbor_data(
        self,
        x: ArrayLike,
        *,
        search_k: int,
        exclude_nearest: bool = False,
    ) -> NeighborData:
        """Query squared distances, indices, and targets for k nearest neighbors."""
        dist2s, idx = self.nearest_neighbors(
            x, search_k=search_k, exclude_nearest=exclude_nearest
        )
        return NeighborData(
            dist2s=dist2s, idx=idx, y_neighbors=self.y[idx], k=int(search_k)
        )

    def device_posterior(
        self,
        x: _DLPackInput,
        params: ENNParams,
        *,
        flags: PosteriorFlags | None = None,
    ) -> RustPosterior:
        """Return a native posterior with DLPack mean, SE, and joint draw arrays."""
        if type(x).__module__.startswith(("jax.", "jaxlib.")):
            try:
                device, _ = x.__dlpack_device__()
            except BufferError as error:
                raise ValueError(
                    "JAX Metal arrays are not supported by device_posterior; "
                    "use Torch MPS or JAX CUDA"
                ) from error
        else:
            device, _ = x.__dlpack_device__()
        if int(device) == 8 and type(x).__module__.startswith("torch"):
            mod = sys.modules.get("torch")
            if mod is not None:
                mod.mps.synchronize()
        sync_fn = getattr(x, "block_until_ready", None)
        if callable(sync_fn):
            sync_fn()
        flags = PosteriorFlags() if flags is None else flags
        return self._rust.device_posterior(
            x,
            k_neighbors=int(params.k_neighbors),
            epistemic_scale=float(params.epistemic_scale),
            aleatoric_scale=float(params.aleatoric_scale),
            exclude_nearest=bool(flags.exclude_nearest),
            observation_noise=bool(flags.observation_noise),
            tie_mode=int(bool(flags.tie_neighbors)),
        )

    def batch_posterior(
        self,
        x: ArrayLike,
        paramss: Sequence[ENNParams],
        *,
        flags: PosteriorFlags | None = None,
    ) -> ENNNormal:
        """Compute posterior moments across a batch of hyperparameter sets."""
        flags = PosteriorFlags() if flags is None else flags
        if not paramss:
            raise ValueError("paramss must be non-empty")
        mu, se, se_epi, se_ale = self._rust.batch_posterior(
            np.asarray(x, dtype=float),
            k_values=[int(p.k_neighbors) for p in paramss],
            epistemic_scales=[float(p.epistemic_scale) for p in paramss],
            aleatoric_scales=[float(p.aleatoric_scale) for p in paramss],
            exclude_nearest=bool(flags.exclude_nearest),
            observation_noise=bool(flags.observation_noise),
            tie_mode=int(bool(flags.tie_neighbors)),
        )
        return ENNNormal(mu, se, se_epi, se_ale, y_bounds=self.y_bounds)

    def train_rows(
        self, indices: Sequence[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Fetch training inputs, targets, and noise variances for row indices."""
        idx = [int(i) for i in np.asarray(indices, dtype=int).ravel()]
        x, y, yvar = self._rust.train_rows(idx)
        return (
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            None if yvar is None else np.asarray(yvar, dtype=float),
        )
