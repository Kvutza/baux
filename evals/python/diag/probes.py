"""M1 target compressibility, M2 excitation spectrum, and M3 0-W^T pullback probes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.fft import dct


def fwht_rows(a_mat: np.ndarray) -> np.ndarray:
    """Apply orthonormal Walsh-Hadamard transform along matrix rows."""
    t, m = a_mat.shape
    p = 1
    while p < m:
        p <<= 1
    h_mat = np.zeros((t, p), dtype=np.float64)
    h_mat[:, :m] = a_mat
    step = 1
    while step < p:
        h_mat = h_mat.reshape(t, p // (2 * step), 2, step)
        u, v = h_mat[:, :, 0, :].copy(), h_mat[:, :, 1, :].copy()
        h_mat[:, :, 0, :] = u + v
        h_mat[:, :, 1, :] = u - v
        h_mat = h_mat.reshape(t, p)
        step <<= 1
    return h_mat / math.sqrt(float(p))


def chi_basis(a_rot: np.ndarray, xn2: np.ndarray, rn2: np.ndarray, gn2: float) -> float:
    """Compute exact `SketchFloor.code_var` compressibility `chi_Q(R, X)`."""
    l1 = np.sum(np.abs(a_rot), axis=1)
    return float(np.sum(xn2 * np.maximum(l1 * l1 - rn2, 0.0)) / gn2)


def sample_coord(
    x_m: np.ndarray,
    a_r: np.ndarray,
    h: int,
    rng: np.random.Generator,
    do_wht: bool = False,
) -> np.ndarray:
    """Draw unbiased `h`-sparse L1-importance coordinate sketch of `X^T R`."""
    t, m = a_r.shape
    l1 = np.sum(np.abs(a_r), axis=1, keepdims=True)
    cdf = np.cumsum(np.abs(a_r) / np.maximum(l1, 1e-30), axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((t, h))
    idx = np.clip(np.array([np.searchsorted(cdf[i], u[i]) for i in range(t)]), 0, m - 1)
    c_m = np.zeros_like(a_r)
    vals = np.sign(np.take_along_axis(a_r, idx, axis=1)) * (l1 / float(h))
    rows = np.arange(t)
    for j in range(h):
        c_m[rows, idx[:, j]] += vals[:, j]
    return x_m.T @ (fwht_rows(c_m)[:, : a_r.shape[1]] if do_wht else c_m)


def cos_mat(a: np.ndarray, b: np.ndarray) -> float:
    """Return Frobenius cosine similarity between two equal-shape arrays."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.sum(a * b) / max(na * nb, 1e-30))


def eff_rank(svals: np.ndarray) -> float:
    """Compute stable/participation effective rank `(sum s^2)^2 / sum s^4`."""
    s2 = svals * svals
    return float((np.sum(s2) ** 2) / max(float(np.sum(s2 * s2)), 1e-30))


def m1_chis(
    r_m: np.ndarray,
    r_wht: np.ndarray,
    norms: tuple[np.ndarray, np.ndarray, float],
    rng: np.random.Generator,
) -> dict[str, float]:
    """Compute basis compressibility factors across I, WHT, sWHT, DCT, SVD, tokens."""
    xn2, rn2, gn2 = norms
    d_out = r_m.shape[1]
    _, sr, vtr = np.linalg.svd(r_m, full_matrices=False)
    c_i, c_w = chi_basis(r_m, xn2, rn2, gn2), chi_basis(r_wht, xn2, rn2, gn2)
    c_sw = chi_basis(
        fwht_rows(r_m * rng.choice([-1.0, 1.0], size=(1, d_out))), xn2, rn2, gn2
    )
    c_d = chi_basis(dct(r_m, type=2, norm="ortho", axis=1), xn2, rn2, gn2)
    c_s = chi_basis(r_m @ vtr.T, xn2, rn2, gn2)
    chi_tok = float(((np.sum(np.sqrt(xn2 * rn2)) ** 2) - gn2) / gn2)
    return dict(
        chi_I=c_i,
        chi_wht=c_w,
        chi_swht=c_sw,
        chi_dct=c_d,
        chi_svd=c_s,
        chi_I_over_d=c_i / d_out,
        chi_wht_over_d=c_w / d_out,
        chi_svd_over_d=c_s / d_out,
        chi_tok=chi_tok,
        chi_tok_over_T=chi_tok / r_m.shape[0],
        eff_rank_R=eff_rank(sr),
    )


def m1_layer(
    rec: dict[str, np.ndarray], rng: np.random.Generator
) -> dict[str, Any] | None:
    """Run M1 compressibility and empirical sparse-sketch cosines for one layer."""
    x_m, r_m = rec["X"].astype(np.float64), rec["dY"].astype(np.float64)
    g_m = x_m.T @ r_m
    gn2 = float(np.sum(g_m * g_m))
    if gn2 <= 1e-30:
        return None
    r_wht = fwht_rows(r_m)
    norms = (np.sum(x_m * x_m, axis=1), np.sum(r_m * r_m, axis=1), gn2)
    res: dict[str, Any] = dict(
        shape=[x_m.shape[0], x_m.shape[1], r_m.shape[1]],
        eff_rank_G=eff_rank(np.linalg.svd(g_m, compute_uv=False)),
        **m1_chis(r_m, r_wht, norms, rng),
    )
    for h in (1, 8, 32):
        res[f"I_h{h}"] = cos_mat(g_m, sample_coord(x_m, r_m, h, rng, False))
        res[f"WHT_h{h}"] = cos_mat(
            g_m, sample_coord(x_m, r_wht, h, rng, True)[:, : r_m.shape[1]]
        )
    return res


def run_m1(
    recs: dict[str, dict[str, np.ndarray]], rng: np.random.Generator
) -> dict[str, dict[str, Any]]:
    """Run M1 target compressibility diagnostics across all recorded layers."""
    out: dict[str, dict[str, Any]] = {}
    for name, rec in sorted(recs.items()):
        row = m1_layer(rec, rng)
        if row is not None:
            out[name] = row
    return out


def m2_mc(
    x0: np.ndarray,
    xw: np.ndarray,
    rng: np.random.Generator,
    r_blk: int,
    n_mc: int,
    ridge: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate `E[2 P - P^2]` by Monte Carlo for raw and S-whitened blocks."""
    t, d = x0.shape
    eraw, ewh = np.zeros((d, d)), np.zeros((d, d))
    ir = np.eye(r_blk)
    for _ in range(n_mc):
        rows = rng.choice(t, size=r_blk, replace=False)
        b, bw = x0[rows], xw[rows]
        p = b.T @ np.linalg.solve(b @ b.T + (ridge * r_blk) * ir, b)
        pw = bw.T @ np.linalg.solve(bw @ bw.T + (0.05 * r_blk) * ir, bw)
        eraw += 2.0 * p - p @ p
        ewh += 2.0 * pw - pw @ pw
    return eraw / float(n_mc), ewh / float(n_mc)


def spec_decay(x0: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, float]]:
    """Compute covariance spectrum, r90/r99 ranks, and power-law slope beta."""
    ev, u0 = np.linalg.eigh((x0.T @ x0) / float(x0.shape[0]))
    ord_i = np.argsort(ev)[::-1]
    ev, u0 = np.maximum(ev[ord_i], 0.0), u0[:, ord_i]
    cum = np.cumsum(ev) / max(float(np.sum(ev)), 1e-30)
    r90, r99 = int(np.searchsorted(cum, 0.90)) + 1, int(np.searchsorted(cum, 0.99)) + 1
    hi = max(8, min(x0.shape[1] // 2, r99))
    beta = float(
        -np.polyfit(
            np.log(np.arange(2, hi + 1)), np.log(np.maximum(ev[1:hi], 1e-15)), 1
        )[0]
    )
    return ev, u0, (r90, r99, beta)


def m2_layer(
    rec0: dict[str, np.ndarray],
    rec1: dict[str, np.ndarray] | None,
    rng: np.random.Generator,
    cfg: tuple[int, int, float],
) -> dict[str, Any] | None:
    """Measure M2 spectral decay, subspace persistence, and Kaczmarz excitation."""
    r_blk, n_mc, ridge = cfg
    x0 = rec0["X"].astype(np.float64)
    g0 = x0.T @ rec0["dY"].astype(np.float64)
    if float(np.sum(g0 * g0)) <= 1e-30:
        return None
    ev, u0, (r90, r99, beta) = spec_decay(x0)
    ov32 = (
        sub_overlap(u0, rec1["X"].astype(np.float64))
        if rec1 is not None
        else float("nan")
    )
    sinvh = (u0 / np.sqrt(np.maximum(ev + ridge, 1e-12))) @ u0.T
    eraw, ewh = m2_mc(x0, x0 @ sinvh, rng, r_blk, n_mc, ridge)
    return m2_pack(
        ev, u0[:, :r90], g0, sinvh, (eraw, ewh), (r_blk, r90, r99, ridge, beta, ov32)
    )


def sub_overlap(u0: np.ndarray, x1: np.ndarray) -> float:
    """Compute top-32 principal subspace overlap between two validation windows."""
    ev1, u1 = np.linalg.eigh((x1.T @ x1) / float(x1.shape[0]))
    u1 = u1[:, np.argsort(ev1)[::-1]]
    ko = min(32, u0.shape[0])
    mov = u0[:, :ko].T @ u1[:, :ko]
    return float(np.sum(mov * mov) / ko)


def exc_rates(
    u90: np.ndarray,
    g0: np.ndarray,
    sinvh: np.ndarray,
    emats: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Summarize isotropic, top-90%, and task-weighted excitation eigenvalues."""
    eraw, ewh = emats
    gmin_r, gmin_w = (
        float(np.linalg.eigvalsh(eraw)[0]),
        float(np.linalg.eigvalsh(ewh)[0]),
    )
    g90_r = float(np.linalg.eigvalsh(u90.T @ eraw @ u90)[0])
    g90_w = float(np.linalg.eigvalsh(u90.T @ ewh @ u90)[0])
    gt_r = float(np.sum(g0 * (eraw @ g0)) / float(np.sum(g0 * g0)))
    gw = sinvh @ g0
    gt_w = float(np.sum(gw * (ewh @ gw)) / max(float(np.sum(gw * gw)), 1e-30))
    return dict(
        tr_raw=float(np.trace(eraw)),
        tr_wh=float(np.trace(ewh)),
        gmin_raw=gmin_r,
        gmin_wh=gmin_w,
        g90_raw=g90_r,
        g90_wh=g90_w,
        gtask_raw=gt_r,
        gtask_wh_S=gt_w,
        speedup_min=gmin_w / max(gmin_r, 1e-12),
        speedup_90=g90_w / max(g90_r, 1e-12),
        speedup_task=gt_w / max(gt_r, 1e-12),
    )


def m2_pack(
    ev: np.ndarray,
    u90: np.ndarray,
    g0: np.ndarray,
    sinvh: np.ndarray,
    emats: tuple[np.ndarray, np.ndarray],
    meta: tuple[int, int, int, float, float, float],
) -> dict[str, Any]:
    """Assemble M2 spectral and excitation metrics dictionary."""
    r_blk, r90, r99, ridge, beta, ov32 = meta
    d = len(ev)
    return dict(
        d=d,
        r_cap=r_blk / float(d),
        beta=beta,
        alpha_eff=float((np.sum(ev) ** 2) / max(float(np.sum(ev**2)), 1e-30)),
        r90=r90,
        r99=r99,
        kappa_reg=float((ev[0] + ridge) / max(ev[-1] + ridge, 1e-12)),
        overlap_32=ov32,
        **exc_rates(u90, g0, sinvh, emats),
    )


def run_m2(
    rec0: dict[str, dict[str, np.ndarray]],
    rec1: dict[str, dict[str, np.ndarray]],
    rng: np.random.Generator,
    r_blk: int = 32,
    n_mc: int = 256,
    ridge: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Run M2 activation spectral decay and excitation checks across dense layers."""
    out: dict[str, dict[str, Any]] = {}
    for name, rec in sorted(rec0.items()):
        if "moe_" in name:
            continue
        row = m2_layer(rec, rec1.get(name), rng, (r_blk, n_mc, ridge))
        if row is not None:
            out[name] = row
    return out
