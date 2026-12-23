"""M3 strict 0-W^T / 0-FD pullback probes and Conditional Stein SwiGLU check."""

from __future__ import annotations

from typing import Any

import numpy as np

from diag.io import silu_fn
from diag.probes import cos_mat


def kacz_track(
    x_m: np.ndarray, y_m: np.ndarray, rng: np.random.Generator, ridge: float, r_blk: int
) -> tuple[np.ndarray, np.ndarray]:
    """Track linear operator via 32 raw vs S-whitened block Kaczmarz steps."""
    t, d_in = x_m.shape
    sinv = np.linalg.inv((x_m.T @ x_m) / float(t) + ridge * np.eye(d_in))
    w_raw = np.zeros((d_in, y_m.shape[1]))
    w_wh = np.zeros((d_in, y_m.shape[1]))
    for _ in range(32):
        rows = rng.choice(t, size=r_blk, replace=False)
        xb, yb = x_m[rows], y_m[rows]
        k = xb @ xb.T
        lam = max(ridge * float(np.trace(k)) / float(r_blk), 1e-6)
        w_raw += xb.T @ np.linalg.solve(k + lam * np.eye(r_blk), yb - xb @ w_raw)
        xs = xb @ sinv
        kw = xs @ xb.T
        lamw = max(0.05 * float(np.trace(kw)) / float(r_blk), 1e-6)
        w_wh += xs.T @ np.linalg.solve(kw + lamw * np.eye(r_blk), yb - xb @ w_wh)
    return w_raw, w_wh


def stein_swiglu(y_m: np.ndarray, dy_m: np.ndarray, d_sact: np.ndarray) -> float:
    """Measure zero-FD Conditional Stein cosine on SwiGLU gate pullback."""
    ff = y_m.shape[1] // 2
    g, u = y_m[:, :ff], y_m[:, ff:]
    sg = silu_fn(g)
    slope = np.empty_like(g)
    for mask in (g > 0.0, g <= 0.0):
        cnt = np.maximum(np.sum(mask, axis=0, keepdims=True), 1.0)
        mg = np.sum(np.where(mask, g, 0.0), axis=0, keepdims=True) / cnt
        ms = np.sum(np.where(mask, sg, 0.0), axis=0, keepdims=True) / cnt
        dg = np.where(mask, g - mg, 0.0)
        ds = np.where(mask, sg - ms, 0.0)
        chat = np.broadcast_to(
            np.sum(dg * ds, axis=0, keepdims=True)
            / np.maximum(np.sum(dg * dg, axis=0, keepdims=True), 1e-12),
            g.shape,
        )
        slope = np.where(mask, chat, slope)
    est = np.concatenate([d_sact * u * slope, d_sact * sg], axis=-1)
    return cos_mat(dy_m, est)


def nat_pull(
    x_m: np.ndarray,
    y_m: np.ndarray,
    dy_m: np.ndarray,
    rng: np.random.Generator,
    cfg: tuple[float, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute zero-state block and full-batch `Nat` pullback estimates."""
    ridge, r_blk = cfg
    t, d_out = y_m.shape
    dx_nat = np.zeros((t, x_m.shape[1]))
    for _ in range(4):
        rows = rng.choice(t, size=r_blk, replace=False)
        xb, yb = x_m[rows], y_m[rows]
        gy = yb @ yb.T
        clam = max(ridge * float(np.trace(gy)) / float(r_blk), 1e-6)
        dx_nat += (dy_m @ np.linalg.solve(gy + clam * np.eye(r_blk), yb).T) @ xb
    yy = y_m.T @ y_m
    lamy = max(ridge * float(np.trace(yy)) / float(d_out), 1e-6)
    dx_nf = dy_m @ np.linalg.solve(yy + lamy * np.eye(d_out), y_m.T @ x_m)
    return dx_nat / 4.0, dx_nf


def m3_layer(
    rec: dict[str, np.ndarray],
    dn_dx: np.ndarray | None,
    rng: np.random.Generator,
    ridge: float,
    r_blk: int,
) -> dict[str, float]:
    """Compute realizability defect and strict 0-W^T pullback cosines for one layer."""
    x_m = rec["X"].astype(np.float64)
    y_m = rec["Y"].astype(np.float64)
    dy_m = rec["dY"].astype(np.float64)
    dx_t = rec["dX"].astype(np.float64)
    ux, sx, _ = np.linalg.svd(x_m, full_matrices=False)
    uk = ux[:, sx > 1e-6 * sx[0]]
    defect = float(
        np.linalg.norm(dy_m - uk @ (uk.T @ dy_m)) / max(np.linalg.norm(dy_m), 1e-30)
    )
    dx_nat, dx_nf = nat_pull(x_m, y_m, dy_m, rng, (ridge, r_blk))
    w_raw, w_wh = kacz_track(x_m, y_m, rng, ridge, r_blk)
    scos = stein_swiglu(y_m, dy_m, dn_dx) if dn_dx is not None else float("nan")
    return dict(
        realize_defect=defect,
        cos_nat_blk=cos_mat(dx_t, dx_nat),
        cos_nat_full=cos_mat(dx_t, dx_nf),
        cos_kraw_32=cos_mat(dx_t, dy_m @ w_raw.T),
        cos_kwh_32=cos_mat(dx_t, dy_m @ w_wh.T),
        stein_swiglu_cos=scos,
    )


def run_m3(
    w_map: dict[str, np.ndarray],
    recs: dict[str, dict[str, np.ndarray]],
    aux: dict[str, Any],
    rng: np.random.Generator,
    ridge: float = 0.05,
    r_blk: int = 32,
) -> dict[str, dict[str, Any]]:
    """Run M3 strict 0-W^T / 0-FD pullback audit across dense layers and readout."""
    out: dict[str, dict[str, Any]] = {}
    for name, rec in sorted(recs.items()):
        if "moe_" in name:
            continue
        dn_dx = (
            recs[name.replace(".shared_gu", ".shared_dn")]["dX"].astype(np.float64)
            if name.endswith(".shared_gu")
            else None
        )
        out[name] = m3_layer(rec, dn_dx, rng, ridge, r_blk)
    h_fin = aux["h_fin"].astype(np.float64)
    emb = w_map["embedding_readout"].astype(np.float64)
    esub = emb[rng.choice(emb.shape[0], size=1024, replace=False)]
    zsub = h_fin @ esub.T
    zz = zsub.T @ zsub
    lamz = max(ridge * float(np.trace(zz)) / 1024.0, 1e-6)
    ehat = np.linalg.solve(zz + lamz * np.eye(1024), zsub.T @ h_fin)
    out["_readout_0WT_sub1024"] = dict(cos_E_sub_recovery=cos_mat(esub, ehat))
    return out
