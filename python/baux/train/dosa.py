"""Callable certified lossless DoSA (`[MF26]`) exact Top-K indexing.

Scores are `S(r, j) = sum_h w[r, h] * relu(q[r, h] . k[j])` over each
row window `[starts[r], ends[r])`. The returned score multiset matches
brute-force exact Top-K exactly; see the Rust core in
`boops::lower::pisa::dosa` for the certified screening bound. The
production path is the unified-IR plan in `boops::lower::pisa::dosaplan`,
which computes in f32 (selection matches the f64 reference oracle; scores
agree to f32 rounding).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class DosaStats:
    """Exact-scoring and pruning telemetry from one `dosa_topk` call."""

    scored_full: int
    pruned: int
    fallback_rows: int
    skip_rate: float


def _ints(value: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must be a 1D integer array, got shape {raw.shape}")
    return np.ascontiguousarray(raw, dtype=np.int64)


def dosa_topk(
    q: ArrayLike,
    k: ArrayLike,
    weights: ArrayLike,
    starts: ArrayLike,
    ends: ArrayLike,
    top_k: int,
    *,
    budget: int = 0,
    capacity: int = 0,
    device: str = "cpu",
) -> tuple[list[list[int]], list[list[float]], DosaStats]:
    """Exact certified DoSA Top-K indices, scores, and stats.

    `q` is `[rows, heads, dim]`, `k` is `[keys, dim]`, and `weights` is
    `[rows, heads]` with mixed signs allowed. Each row returns at most
    `top_k` valid unique indices in `[starts[r], ends[r])`, ordered by
    descending exact score with lower IDs winning ties. `device` selects
    the unified-IR execution target (`"cpu"` or `"metal"`).
    """
    if device not in ("cpu", "metal"):
        raise ValueError(f"device must be 'cpu' or 'metal', got {device!r}")
    if type(top_k) is not int or top_k < 0:
        raise ValueError(f"top_k must be a non-negative int, got {top_k!r}")
    if type(budget) is not int or budget < 0:
        raise ValueError(f"budget must be a non-negative int, got {budget!r}")
    if type(capacity) is not int or capacity < 0:
        raise ValueError(f"capacity must be a non-negative int, got {capacity!r}")
    qa = np.ascontiguousarray(q, dtype=np.float64)
    ka = np.ascontiguousarray(k, dtype=np.float64)
    wa = np.ascontiguousarray(weights, dtype=np.float64)
    if qa.ndim != 3 or ka.ndim != 2 or wa.ndim != 2:
        raise ValueError(
            f"expected q 3D, k 2D, weights 2D, got {qa.shape}, {ka.shape}, {wa.shape}"
        )
    rows, heads, dim = qa.shape
    if ka.shape[1] != dim or wa.shape != (rows, heads):
        raise ValueError("q/k/weights shapes are inconsistent")
    sa = _ints(starts, "starts")
    ea = _ints(ends, "ends")
    if sa.shape != (rows,) or ea.shape != (rows,):
        raise ValueError("starts/ends must have one entry per query row")
    if np.any(sa < 0) or np.any(ea < sa) or np.any(ea > ka.shape[0]):
        raise ValueError("starts/ends windows must lie within the key range")
    from .. import bx

    fn = getattr(bx, "dosa_topk", None)
    if fn is None:
        raise RuntimeError("bx.dosa_topk is unavailable")
    idx, scr, stats = fn(qa, ka, wa, sa, ea, top_k, budget, capacity, device)
    indices: list[list[int]] = []
    scores: list[list[float]] = []
    for r in range(rows):
        row_idx: list[int] = []
        row_scr: list[float] = []
        for c in range(top_k):
            j = int(idx[r, c])
            if j >= 0:
                row_idx.append(j)
                row_scr.append(float(scr[r, c]))
        indices.append(row_idx)
        scores.append(row_scr)
    return (
        indices,
        scores,
        DosaStats(
            scored_full=int(stats["scored_full"]),
            pruned=int(stats["pruned"]),
            fallback_rows=int(stats["fallback_rows"]),
            skip_rate=float(stats["skip_rate"]),
        ),
    )
