"""Riemannian domain embeddings (`Periodic`, `Simplex`, `Log`, `Categorical`).

References:
- Johnson & Lindenstrauss (1984); Achlioptas (2003) (`Categorical`).
- Bhattacharyya (1943), Bull. Calcutta Math. Soc. 35:99-109; Čencov (1982),
  Statistical Decision Rules and Optimal Inference (`Periodic`, `Simplex`, `Log`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ._codomain import Affine, Stiefel
from ._seed import SeedLike, _readonly
from ._types import PathKey

if TYPE_CHECKING:
    from .bx import Key as RustKey

_MASK64 = 0xFFFFFFFFFFFFFFFF


def code_hash(cat_idx: int, variable_idx: int = 0, seed: int = 0) -> int:
    """SplitMix64 category hash matching `categorical.rs`."""
    x = (
        (cat_idx & _MASK64)
        ^ (seed & _MASK64)
        ^ ((variable_idx * 0x9E3779B97F4A7C15) & _MASK64)
    ) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _catseed(
    categories: tuple[object, ...],
    seed: SeedLike | None = None,
    key: SeedLike | None = None,
) -> int:
    src: object = key if key is not None else seed
    if src is None:
        h = 0xCBF29CE484222325
        for b in repr(categories).encode("utf-8"):
            h = code_hash(b, 0, h)
        return h
    key_attr = getattr(src, "key", None)
    if key_attr is not None:
        src = key_attr
    seed_fn = getattr(src, "seed", None)
    if callable(seed_fn):
        return int(seed_fn()) & _MASK64
    if isinstance(src, (int, np.integer)) and not isinstance(src, bool):
        return int(src) & _MASK64
    raise TypeError(f"unsupported categorical seed type: {type(src)!r}")


def _spacekey(bounds: np.ndarray, leaves: tuple[object, ...]) -> RustKey:
    from . import _rust

    meta = tuple(
        (
            getattr(s, "path", ()),
            getattr(s, "shape", ()),
            getattr(s, "categorical", None),
            getattr(s, "embed", None),
        )
        for s in leaves
    )
    payload = np.ascontiguousarray(bounds, dtype=float).tobytes() + repr(meta).encode(
        "utf-8"
    )
    return _rust.Key.from_bytes(payload)


def _logwidth(card: int, dim_cap: int) -> int:
    return (
        1 if card <= 1 else min(int(np.ceil(2.0 * np.log2(card) + 7.0)), int(dim_cap))
    )


def argmax_dot[T](
    vec: ArrayLike,
    codebook: ArrayLike,
    categories: Sequence[T],
    weights: ArrayLike | None = None,
) -> T:
    """Snap a continuous code vector via (Riemannian-weighted) maximum inner product."""
    v = np.asarray(vec, dtype=float).ravel()
    cb = np.asarray(codebook, dtype=float)
    if weights is not None:
        v = v * np.asarray(weights, dtype=float).ravel()
    return categories[int(np.argmax(cb @ v))]


@dataclass(frozen=True)
class Categorical:
    """Isometric one-hot or Rademacher Johnson-Lindenstrauss categorical spec.

    References: Johnson & Lindenstrauss (1984); Achlioptas (2003).
    """

    categories: tuple[object, ...]
    encoding: str = "auto"
    seed: int = 0
    separation: float = 10.0
    dim_cap: int = 48
    key: SeedLike | None = None

    def __init__(
        self,
        categories: Sequence[object],
        encoding: str = "auto",
        seed: SeedLike | None = None,
        separation: float = 10.0,
        dim_cap: int = 48,
        key: SeedLike | None = None,
    ) -> None:
        if not categories or encoding not in ("auto", "onehot", "rademacher"):
            raise ValueError("invalid categories or encoding")
        if not (1 <= dim_cap <= 64 and np.isfinite(separation) and separation > 0.0):
            raise ValueError("invalid dim_cap or separation")
        cats = tuple(categories)
        object.__setattr__(self, "categories", cats)
        object.__setattr__(self, "encoding", encoding)
        object.__setattr__(self, "seed", _catseed(cats, seed, key))
        object.__setattr__(self, "separation", float(separation))
        object.__setattr__(self, "dim_cap", int(dim_cap))
        object.__setattr__(self, "key", key)

    @property
    def card(self) -> int:
        """Number of discrete categories."""
        return len(self.categories)

    @property
    def kind(self) -> str:
        """Resolved encoding scheme (`'onehot'` or `'rademacher'`)."""
        cap = _logwidth(max(len(self.categories), 2), self.dim_cap)
        return (
            ("onehot" if len(self.categories) <= cap else "rademacher")
            if self.encoding == "auto"
            else self.encoding
        )

    @property
    def width(self) -> int:
        """Embedding dimension in continuous optimization space."""
        return (
            len(self.categories)
            if self.kind == "onehot"
            else _logwidth(len(self.categories), self.dim_cap)
        )

    @property
    def bounds(self) -> tuple[float, float]:
        """Per-coordinate lower and upper bounds for the embedded representation."""
        s = float(self.separation) / float(np.sqrt(self.width))
        return (0.0, 1.0) if self.kind == "onehot" else (-s, s)

    def codebook(self, variable_idx: int = 0) -> np.ndarray:
        """Return the `(card, width)` isometric embedding codebook matrix."""
        if self.kind == "onehot":
            return np.eye(len(self.categories), dtype=float)
        w, s = self.width, float(self.separation) / float(np.sqrt(self.width))
        bits = [
            [
                s if ((code_hash(i, variable_idx, self.seed) >> j) & 1) else -s
                for j in range(w)
            ]
            for i in range(len(self.categories))
        ]
        return np.array(bits, dtype=float)

    def encode(self, value: object, variable_idx: int = 0) -> np.ndarray:
        """Encode a category value into its `width`-dimensional codeword vector."""
        m = [
            i
            for i, c in enumerate(self.categories)
            if type(c) is type(value) and c == value
        ]
        if not m and not isinstance(value, bool):
            m = [
                i
                for i, c in enumerate(self.categories)
                if not isinstance(c, bool) and c == value
            ]
        idx = m[0] if m else -1
        if not (0 <= idx < len(self.categories)):
            raise ValueError(f"unknown category {value!r}")
        return self.codebook(variable_idx)[idx].copy()

    def snap(
        self, vec: ArrayLike, variable_idx: int = 0, weights: ArrayLike | None = None
    ) -> object:
        """Decode a continuous vector to the nearest category by inner product."""
        return argmax_dot(
            np.asarray(vec, dtype=float),
            self.codebook(variable_idx),
            self.categories,
            weights=weights,
        )


def categorical(
    categories: Sequence[object],
    *,
    encoding: str = "auto",
    key: SeedLike | None = None,
    seed: SeedLike | None = None,
    separation: float = 10.0,
    dim_cap: int = 48,
) -> Categorical:
    """Construct an isometric `Categorical` leaf specification."""
    return Categorical(
        tuple(categories),
        encoding=encoding,
        seed=seed,
        separation=separation,
        dim_cap=dim_cap,
        key=key,
    )


@dataclass(frozen=True)
class Periodic:
    """Isometric S^1 circle embedding mapping theta in [low, high) to [0, 1]^2."""

    low: float = 0.0
    high: float = 2.0 * math.pi

    def __post_init__(self) -> None:
        lo, hi = float(self.low), float(self.high)
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            raise ValueError("Periodic requires finite low < high")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    @property
    def width(self) -> int:
        return 2

    @property
    def bounds(self) -> tuple[float, float]:
        return (0.0, 1.0)

    def encode(self, theta: ArrayLike) -> np.ndarray:
        arr = np.asarray(theta, dtype=float)
        period = self.high - self.low
        with np.errstate(over="ignore", invalid="ignore"):
            diff = arr - self.low
            rem = np.where(
                np.isfinite(diff),
                np.mod(diff, period),
                np.mod(np.mod(arr, period) - np.mod(self.low, period), period),
            )
        ang = 2.0 * np.pi * (rem / period)
        c0, c1 = 0.5 + np.cos(ang) / (2.0 * np.pi), 0.5 + np.sin(ang) / (2.0 * np.pi)
        return (
            np.array([float(c0), float(c1)])
            if arr.ndim == 0
            else np.column_stack([c0.ravel(), c1.ravel()])
        )

    def decode(self, u: ArrayLike) -> float | np.ndarray:
        arr = np.asarray(u, dtype=float)
        if arr.ndim == 1:
            ang = float(np.mod(np.arctan2(arr[1] - 0.5, arr[0] - 0.5), 2.0 * np.pi))
            return float(self.low + (ang / (2.0 * np.pi)) * (self.high - self.low))
        ang = np.mod(np.arctan2(arr[:, 1] - 0.5, arr[:, 0] - 0.5), 2.0 * np.pi)
        return self.low + (ang / (2.0 * np.pi)) * (self.high - self.low)

    flatten = encode
    unflatten = decode
    snap = decode


@dataclass(frozen=True)
class Simplex:
    """Fisher-Rao Hellinger square-root embedding psi_i(p) = sqrt(p_i) on Delta^{d-1}.

    References: Bhattacharyya (1943); Čencov (1982).
    """

    dim: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.dim, bool)
            or not isinstance(self.dim, (int, np.integer))
            or int(self.dim) < 1
        ):
            raise ValueError(f"Simplex.dim must be an integer >= 1, got {self.dim!r}")
        object.__setattr__(self, "dim", int(self.dim))

    @property
    def width(self) -> int:
        return self.dim

    @property
    def bounds(self) -> tuple[float, float]:
        return (0.0, 1.0)

    def encode(self, p: ArrayLike) -> np.ndarray:
        arr = np.asarray(p, dtype=float)
        if arr.shape[-1:] != (self.dim,):
            raise ValueError(f"Simplex expected last axis {self.dim}, got {arr.shape}")
        return np.sqrt(np.maximum(arr, 0.0))

    def decode(self, u: ArrayLike) -> np.ndarray:
        arr = np.asarray(u, dtype=float)
        uniform = np.full(arr.shape, 1.0 / self.dim, dtype=float)
        has_nan = np.any(np.isnan(arr), axis=-1, keepdims=True)
        pos_inf = np.isposinf(arr)
        has_inf = np.any(pos_inf, axis=-1, keepdims=True)
        pos = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
        scale = np.max(pos, axis=-1, keepdims=True)
        safe_scale = np.where(scale > 0.0, scale, 1.0)
        scaled = np.where(scale > 0.0, pos / safe_scale, 0.0)
        w = np.where(has_inf, pos_inf.astype(float), scaled**2)
        s = np.sum(w, axis=-1, keepdims=True)
        valid = (~has_nan) & (s > 0.0)
        out = np.where(valid, w / np.where(valid, s, 1.0), uniform)
        return out

    flatten = encode
    unflatten = decode
    snap = decode


@dataclass(frozen=True)
class Log:
    """Scale-invariant multiplicative Riemannian embedding on [low, high] subset R_+.

    Reference: Čencov (1982).
    """

    low: float
    high: float

    def __post_init__(self) -> None:
        lo, hi = float(self.low), float(self.high)
        if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
            raise ValueError("Log requires finite 0 < low < high")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    @property
    def width(self) -> int:
        return 1

    @property
    def bounds(self) -> tuple[float, float]:
        return (0.0, 1.0)

    def encode(self, x: ArrayLike) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("Log.encode requires finite strictly positive inputs")
        log_lo = float(np.log(self.low))
        log_hi = float(np.log(self.high))
        u = (np.log(arr) - log_lo) / (log_hi - log_lo)
        return np.array([float(u)], dtype=float) if arr.ndim == 0 else u.reshape(-1, 1)

    def decode(self, u: ArrayLike) -> float | np.ndarray:
        arr = np.asarray(u, dtype=float)
        log_lo = float(np.log(self.low))
        log_hi = float(np.log(self.high))
        if arr.ndim <= 1 and arr.size == 1:
            t = float(arr.reshape(-1)[0])
            return float(np.exp((1.0 - t) * log_lo + t * log_hi))
        t_arr = arr.reshape(-1)
        return np.exp((1.0 - t_arr) * log_lo + t_arr * log_hi)

    flatten = encode
    unflatten = decode
    snap = decode


type EmbedLeaf = Periodic | Simplex | Log


def _isnamedtuple(obj: object) -> bool:
    return isinstance(obj, tuple) and hasattr(type(obj), "_fields")


def _iscontainer(obj: object, leaf_types: tuple[type, ...]) -> bool:
    if isinstance(obj, leaf_types):
        return False
    if isinstance(obj, (dict, Mapping, list)) or _isnamedtuple(obj):
        return True
    if is_dataclass(obj) and not isinstance(obj, type):
        return True
    return isinstance(obj, tuple) and not all(isinstance(v, int) for v in obj)


def _walkleaves(
    node: object, leaf_types: tuple[type, ...], path: tuple[PathKey, ...] = ()
) -> list[tuple[tuple[PathKey, ...], object]]:
    if not _iscontainer(node, leaf_types):
        return [(path, node)]
    if isinstance(node, Mapping):
        pairs: list[tuple[PathKey, object]] = [(k, node[k]) for k in node]
    elif _isnamedtuple(node):
        nt_fields: tuple[str, ...] = getattr(type(node), "_fields", ())
        pairs = [(k, getattr(node, k)) for k in nt_fields]
    elif is_dataclass(node) and not isinstance(node, type):
        pairs = [(f.name, getattr(node, f.name)) for f in fields(node)]
    elif isinstance(node, (list, tuple)):
        pairs = list(enumerate(node))
    else:
        return [(path, node)]
    return [item for k, v in pairs for item in _walkleaves(v, leaf_types, (*path, k))]


def _rebuild(
    template: object,
    values: Mapping[tuple[PathKey, ...], object],
    leaf_types: tuple[type, ...],
    path: tuple[PathKey, ...] = (),
) -> object:
    if not _iscontainer(template, leaf_types):
        return values[path]
    if isinstance(template, Mapping):
        return {
            k: _rebuild(template[k], values, leaf_types, (*path, k)) for k in template
        }
    if _isnamedtuple(template):
        nt_fields: tuple[str, ...] = getattr(type(template), "_fields", ())
        return type(template)(
            *(
                _rebuild(getattr(template, k), values, leaf_types, (*path, k))
                for k in nt_fields
            )
        )
    if is_dataclass(template) and not isinstance(template, type):
        return type(template)(
            **{
                f.name: _rebuild(
                    getattr(template, f.name), values, leaf_types, (*path, f.name)
                )
                for f in fields(template)
            }
        )
    if isinstance(template, (list, tuple)):
        items = [
            _rebuild(v, values, leaf_types, (*path, i)) for i, v in enumerate(template)
        ]
        out: object = tuple(items) if isinstance(template, tuple) else items
    else:
        out = values[path]
    return out


def mlp_forward(
    params: Sequence[Mapping[str, np.ndarray]],
    obs: np.ndarray,
    *,
    act: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Pure forward pass over a sequence of `{'weight': W, 'bias': b}` layers."""
    h = obs
    for idx, layer in enumerate(params):
        h = layer["weight"] @ h + layer["bias"]
        if idx < len(params) - 1:
            h = act(h)
    return h


def flat_mlp(
    weights: np.ndarray | Sequence[tuple[np.ndarray, np.ndarray]],
    layers: Sequence[tuple[int, int]],
    obs: np.ndarray,
    *,
    act: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Pure functional forward pass unpacking a flat vector over `layers`."""
    if not isinstance(weights, (tuple, list)):
        vec = np.asarray(weights)
        offsets = np.cumsum([0] + [(fi + 1) * fo for fi, fo in layers[:-1]])
        layer_pairs: Sequence[tuple[np.ndarray, np.ndarray]] = tuple(
            (
                vec[s : s + fi * fo].reshape((fi, fo)),
                vec[s + fi * fo : s + (fi + 1) * fo],
            )
            for (fi, fo), s in zip(layers, offsets, strict=True)
        )
    else:
        layer_pairs = weights
    h = obs
    for idx, (w, b) in enumerate(layer_pairs):
        h = h @ w + b
        if idx < len(layer_pairs) - 1:
            h = act(h)
    return h


__all__ = [
    "Affine",
    "Categorical",
    "EmbedLeaf",
    "Log",
    "Periodic",
    "Simplex",
    "Stiefel",
    "_catseed",
    "_iscontainer",
    "_isnamedtuple",
    "_logwidth",
    "_readonly",
    "_rebuild",
    "_spacekey",
    "_walkleaves",
    "argmax_dot",
    "categorical",
    "code_hash",
    "flat_mlp",
    "mlp_forward",
]
