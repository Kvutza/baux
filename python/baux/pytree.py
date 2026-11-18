"""PyTree parameter specifications, manifold embeddings, and codomain maps.

References: Stein (1956); James & Stein (1961); Efron & Morris (1973);
Higham (1986) (`Stiefel`); Aitken (1935); Vovk et al. (2005); Lei et al.
(2018) (`Affine`); Johnson & Lindenstrauss (1984); Achlioptas (2003);
Bhattacharyya (1943); Čencov (1982) (`Categorical`, `Periodic`, `Simplex`,
`Log`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, is_dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike

from ._embeddings import (
    Affine,
    Categorical,
    EmbedLeaf,
    Log,
    Periodic,
    Simplex,
    Stiefel,
    _iscontainer,
    _isnamedtuple,
    _readonly,
    _rebuild,
    _spacekey,
    _walkleaves,
    argmax_dot,
    categorical,
    code_hash,
    flat_mlp,
    mlp_forward,
)
from ._types import PathKey

if TYPE_CHECKING:
    from .baux_rust import Key as RustKey

_LEAFTYPES = (Categorical, Periodic, Simplex, Log)


@dataclass(frozen=True)
class LeafSpec:
    """Metadata and natural bounds for a single leaf in a parameter PyTree."""

    path: tuple[PathKey, ...]
    shape: tuple[int, ...]
    offset: int
    size: int
    low: np.ndarray
    high: np.ndarray
    categorical: Categorical | None = None
    embed: EmbedLeaf | Categorical | None = None


@dataclass(frozen=True, init=False)
class PyTreeSpec:
    """Immutable spec, manifold embeddings, and bounds for a parameter PyTree."""

    dim: int
    bounds: np.ndarray
    leaves: tuple[LeafSpec, ...]
    template: object = None

    def __init__(
        self,
        dim: object,
        bounds: object = None,
        leaves: Sequence[LeafSpec] | None = None,
        template: object = None,
        *,
        low: object = -1.0,
        high: object = 1.0,
    ) -> None:
        if leaves is None:
            built = pytree_bounds(dim, low=low if bounds is None else bounds, high=high)
            dim_i, b_val, leaf_seq, template = (
                built.dim,
                built.bounds,
                built.leaves,
                built.template,
            )
        else:
            if not isinstance(dim, (int, np.integer)) or isinstance(dim, bool):
                raise TypeError(f"dim must be int when leaves are given, got {dim!r}")
            if bounds is None:
                raise ValueError("bounds must be provided when leaves are given")
            dim_i, b_val, leaf_seq = int(dim), bounds, tuple(leaves)
        arr = _readonly(cast("ArrayLike", b_val))
        if arr.shape != (dim_i, 2):
            raise ValueError(f"bounds must have shape ({dim_i}, 2), got {arr.shape}")
        object.__setattr__(self, "dim", dim_i)
        object.__setattr__(self, "bounds", arr)
        object.__setattr__(self, "leaves", tuple(leaf_seq))
        object.__setattr__(self, "template", template)

    @property
    def tied_dims(self) -> tuple[tuple[int, ...], ...]:
        """Column-index groups for multi-column manifold leaves."""
        return tuple(
            tuple(range(s.offset, s.offset + s.size))
            for s in self.leaves
            if (s.categorical is not None or s.embed is not None) and s.size > 1
        )

    @property
    def key(self) -> RustKey:
        """Deterministic BLAKE3 key derived from the space structure and bounds."""
        return _spacekey(self.bounds, self.leaves)

    def ravel(self, tree: object) -> np.ndarray:
        """Flatten `tree` into a 1D vector or 2D batch matrix according to this spec."""
        return ravel(tree, self)

    def unflatten(self, flat: ArrayLike, weights: np.ndarray | None = None) -> object:
        """Reconstruct a single parameter PyTree from a 1D flat vector."""
        return unflatten(flat, self, weights=weights)

    def unflatten_batch(
        self, flat_batch: ArrayLike, weights: np.ndarray | None = None
    ) -> tuple[object, ...]:
        """Reconstruct a tuple of parameter PyTrees from a 2D batch matrix."""
        return unflatten_batch(flat_batch, self, weights=weights)

    def unflatten_stacked(
        self, flat_batch: ArrayLike, weights: np.ndarray | None = None
    ) -> object:
        """Reconstruct a PyTree with batch-stacked leaves from a 2D batch matrix."""
        return unflatten_stacked(flat_batch, self, weights=weights)

    flatten = ravel


Space = PyTreeSpec


def _stepbound(cur: object, key: PathKey) -> object:
    if isinstance(cur, Mapping):
        return cur[key]
    if isinstance(cur, (tuple, list)) and not _isnamedtuple(cur):
        if not isinstance(key, int):
            raise KeyError(key)
        return cur[key]
    return getattr(cur, str(key))


def _boundleaf(
    bound: object, path: tuple[PathKey, ...], shape: tuple[int, ...]
) -> np.ndarray:
    cur: object = bound
    for key in path:
        if not _iscontainer(cur, _LEAFTYPES):
            break
        cur = _stepbound(cur, key)
    return _readonly(np.broadcast_to(np.asarray(cur, dtype=float), shape))


def _makespec(
    path: tuple[PathKey, ...], leaf: object, offset: int, low: object, high: object
) -> LeafSpec:
    if isinstance(leaf, _LEAFTYPES):
        w, (lo_v, hi_v) = leaf.width, leaf.bounds
        cat = leaf if isinstance(leaf, Categorical) else None
        return LeafSpec(
            path,
            (w,),
            offset,
            w,
            _boundleaf(lo_v, (), (w,)),
            _boundleaf(hi_v, (), (w,)),
            cat,
            leaf,
        )
    if isinstance(leaf, tuple) and all(isinstance(v, int) for v in leaf):
        if any(v <= 0 for v in leaf):
            raise ValueError(f"leaf shape dimensions must be > 0, got {leaf}")
        shape = tuple(int(v) for v in leaf)
    else:
        shape = tuple(int(s) for s in np.asarray(leaf).shape)
    lo, hi = _boundleaf(low, path, shape), _boundleaf(high, path, shape)
    if np.any(lo > hi):
        raise ValueError(f"low > high at leaf path {path}")
    return LeafSpec(
        path, shape, offset, int(np.prod(shape, dtype=int)), lo, hi, None, None
    )


def pytree_bounds(tree: object, low: object = -1.0, high: object = 1.0) -> PyTreeSpec:
    """Build a `PyTreeSpec` from a template of arrays, shapes, or manifolds."""
    if isinstance(tree, PyTreeSpec):
        return tree
    entries = _walkleaves(tree, _LEAFTYPES)
    if not entries:
        raise ValueError("parameter PyTree must contain at least one leaf")
    specs: list[LeafSpec] = []
    offset = 0
    for path, leaf in entries:
        spec = _makespec(path, leaf, offset, low, high)
        specs.append(spec)
        offset += spec.size
    bounds = np.vstack(
        [np.column_stack([s.low.ravel(), s.high.ravel()]) for s in specs]
    )
    return PyTreeSpec(offset, bounds, tuple(specs), tree)


def mlp_spec(
    layers: Sequence[tuple[int, int]], *, low: float = -1.0, high: float = 1.0
) -> PyTreeSpec:
    """Build a `PyTreeSpec` for an MLP with `(out, in)` weight and `(out,)` bias."""
    if not layers:
        raise ValueError("layers must be non-empty")
    return pytree_bounds(
        [{"weight": (int(o), int(i)), "bias": (int(o),)} for o, i in layers],
        low=low,
        high=high,
    )


def _decodeleaf(
    arr: np.ndarray, leaf: LeafSpec, weights: np.ndarray | None = None
) -> object:
    sub = arr[leaf.offset : leaf.offset + leaf.size]
    if leaf.categorical is not None:
        w_sub = None
        if weights is not None:
            w_arr = np.asarray(weights, dtype=float).ravel()
            w_sub = (
                w_arr[leaf.offset : leaf.offset + leaf.size]
                if w_arr.size != leaf.size
                else w_arr
            )
        return leaf.categorical.snap(sub, weights=w_sub)
    if isinstance(leaf.embed, (Periodic, Simplex, Log)):
        return leaf.embed.decode(sub)
    return sub.reshape(leaf.shape)


def unflatten(
    flat: ArrayLike, spec: PyTreeSpec, weights: np.ndarray | None = None
) -> object:
    """Reconstruct a parameter PyTree from a 1D flat vector of length `spec.dim`."""
    arr = (
        flat
        if isinstance(flat, np.ndarray) and flat.ndim > 0
        else np.atleast_1d(np.asarray(flat, dtype=float))
    )
    if arr.ndim != 1 or int(arr.shape[0]) != spec.dim:
        raise ValueError(f"flat vector must have shape ({spec.dim},), got {arr.shape}")
    return _rebuild(
        spec.template,
        {leaf.path: _decodeleaf(arr, leaf, weights) for leaf in spec.leaves},
        _LEAFTYPES,
    )


def unflatten_stacked(
    flat_batch: ArrayLike, spec: PyTreeSpec, weights: np.ndarray | None = None
) -> object:
    """Reconstruct a PyTree whose leaves have leading batch axis `(n, *shape)`."""
    arr = (
        flat_batch
        if isinstance(flat_batch, np.ndarray)
        else np.asarray(flat_batch, dtype=float)
    )
    if arr.ndim != 2 or int(arr.shape[1]) != spec.dim:
        raise ValueError(f"flat_batch must have shape (n, {spec.dim}), got {arr.shape}")
    n = int(arr.shape[0])
    values: dict[tuple[PathKey, ...], object] = {}
    for leaf in spec.leaves:
        sub = arr[:, leaf.offset : leaf.offset + leaf.size]
        if leaf.categorical is not None:
            values[leaf.path] = tuple(
                _decodeleaf(arr[i], leaf, weights) for i in range(n)
            )
        elif isinstance(leaf.embed, (Periodic, Simplex, Log)):
            values[leaf.path] = leaf.embed.decode(sub)
        else:
            values[leaf.path] = sub.reshape((n, *leaf.shape))
    return _rebuild(spec.template, values, _LEAFTYPES)


def unflatten_batch(
    flat_batch: ArrayLike, spec: PyTreeSpec, weights: np.ndarray | None = None
) -> tuple[object, ...]:
    """Reconstruct a tuple of `n` PyTrees from a 2D `(n, spec.dim)` batch matrix."""
    arr = np.asarray(flat_batch, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != spec.dim:
        raise ValueError(f"flat_batch must have shape (n, {spec.dim}), got {arr.shape}")
    return tuple(unflatten(arr[i], spec, weights=weights) for i in range(arr.shape[0]))


def _encodecat(val: object, leaf: LeafSpec) -> np.ndarray:
    cat = leaf.categorical
    assert cat is not None
    if isinstance(val, np.ndarray) and val.ndim == 1:
        seq: Sequence[object] = val.tolist()
    elif isinstance(val, (tuple, list)) and val not in cat.categories:
        seq = val
    else:
        return cat.encode(val)
    if len(seq) == 0:
        return np.empty((0, leaf.size), dtype=float)
    return np.vstack([cat.encode(item) for item in seq])


def _encodeleaf(val: object, leaf: LeafSpec) -> np.ndarray:
    if leaf.categorical is not None:
        return _encodecat(val, leaf)
    if isinstance(leaf.embed, (Periodic, Simplex, Log)):
        return leaf.embed.encode(cast("ArrayLike", val))
    arr = np.asarray(val, dtype=float)
    if arr.shape == leaf.shape:
        return arr.ravel()
    if arr.ndim == len(leaf.shape) + 1 and arr.shape[1:] == leaf.shape:
        return arr.reshape(arr.shape[0], leaf.size)
    raise ValueError(
        f"leaf at {leaf.path} expected shape {leaf.shape}, got {arr.shape}"
    )


def _lookupstep(cur: object, key: PathKey) -> tuple[bool, object]:
    if isinstance(cur, Mapping):
        return (True, cur[key]) if key in cur else (False, None)
    if isinstance(cur, (list, tuple)):
        return (
            (True, cur[key])
            if isinstance(key, int) and 0 <= key < len(cur)
            else (False, None)
        )
    if is_dataclass(cur) and isinstance(key, str) and hasattr(cur, key):
        return True, getattr(cur, key)
    return False, None


def _lookuppath(tree: object, path: tuple[PathKey, ...]) -> tuple[bool, object]:
    cur: object = tree
    for key in path:
        ok, cur = _lookupstep(cur, key)
        if not ok:
            return False, None
    return True, cur


def _ravelone(tree: object, spec: PyTreeSpec | None) -> np.ndarray:
    if spec is None:
        entries = dict(_walkleaves(tree, _LEAFTYPES))
        parts = [np.asarray(v, dtype=float).ravel() for v in entries.values()]
        return np.concatenate(parts) if parts else np.empty((0,), dtype=float)
    parts = []
    for leaf in spec.leaves:
        ok, val = _lookuppath(tree, leaf.path)
        if not ok:
            raise KeyError(f"missing PyTree leaf at path {leaf.path}")
        parts.append(_encodeleaf(val, leaf))
    return np.concatenate(parts)


def _ravelroot(tree: np.ndarray, spec: PyTreeSpec) -> np.ndarray:
    leaf = spec.leaves[0]
    if leaf.categorical is not None or leaf.embed is not None:
        return _encodeleaf(tree, leaf)
    arr = np.asarray(tree, dtype=float)
    if arr.shape == leaf.shape:
        return arr.ravel()
    if arr.ndim == len(leaf.shape) + 1 and arr.shape[1:] == leaf.shape:
        return arr.reshape(arr.shape[0], leaf.size)
    if (arr.ndim == 1 and arr.shape[0] == spec.dim) or (
        arr.ndim == 2 and arr.shape[1] == spec.dim
    ):
        return arr
    return _encodeleaf(tree, leaf)


def _ravelstack(tree: object, spec: PyTreeSpec, n: int) -> np.ndarray:
    cols = []
    for leaf in spec.leaves:
        ok, val = _lookuppath(tree, leaf.path)
        if not ok:
            raise KeyError(f"missing PyTree leaf at path {leaf.path}")
        cols.append(_encodeleaf(val, leaf).reshape(n, leaf.size))
    return np.hstack(cols)


def ravel(tree: object, spec: PyTreeSpec | None = None) -> np.ndarray:
    """Flatten a PyTree into `(dim,)` or a stacked/sequence batch into `(n, dim)`."""
    if spec is None:
        return (
            np.asarray(tree, dtype=float)
            if isinstance(tree, np.ndarray)
            else _ravelone(tree, None)
        )
    if (
        isinstance(tree, np.ndarray)
        and len(spec.leaves) == 1
        and spec.leaves[0].path == ()
    ):
        return _ravelroot(tree, spec)
    first = spec.leaves[0]
    ok, val = _lookuppath(tree, first.path)
    if ok:
        if isinstance(tree, (list, tuple)) and first.path == () and len(tree) == 0:
            out = np.empty((0, spec.dim), dtype=float)
        else:
            enc = _encodeleaf(val, first)
            out = (
                _ravelone(tree, spec)
                if enc.ndim == 1
                else _ravelstack(tree, spec, enc.shape[0])
            )
        return out
    if isinstance(tree, (list, tuple)):
        return (
            np.vstack([_ravelone(item, spec) for item in tree])
            if tree
            else np.empty((0, spec.dim), dtype=float)
        )
    return _ravelone(tree, spec)


__all__ = [
    "Affine",
    "Categorical",
    "LeafSpec",
    "Log",
    "Periodic",
    "PyTreeSpec",
    "Simplex",
    "Space",
    "Stiefel",
    "argmax_dot",
    "categorical",
    "code_hash",
    "flat_mlp",
    "mlp_forward",
    "mlp_spec",
    "pytree_bounds",
    "ravel",
    "unflatten",
    "unflatten_batch",
    "unflatten_stacked",
]
