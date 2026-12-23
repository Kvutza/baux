"""Exact 4-stream Sinkhorn mHC-4 site forward and backward passes."""

from __future__ import annotations

from typing import Any

import numpy as np

from diag.io import RMS_EPS, rms_bwd, rms_fwd, sig_fn

SINK_STEPS = 8


def ctrl_vec(ctrl: np.ndarray) -> np.ndarray:
    """Expand 3-group mHC site control scales to 24 predictor channels."""
    return np.concatenate(
        [
            np.full(4, ctrl[0], dtype=np.float32),
            np.full(16, ctrl[1], dtype=np.float32),
            np.full(4, ctrl[2], dtype=np.float32),
        ]
    )


def sinkhorn_fwd(
    rm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 8-step Sinkhorn normalization on 4x4 residual mixing logits."""
    t = rm.shape[0]
    m0 = np.exp(np.maximum(rm - np.max(rm, axis=-1, keepdims=True), -80.0)).reshape(
        t, 4, 4
    )
    m = m0.copy()
    hr = np.empty((SINK_STEPS, t, 4, 4), dtype=np.float32)
    hc = np.empty((SINK_STEPS, t, 4, 4), dtype=np.float32)
    for k in range(SINK_STEPS):
        mr = m / np.maximum(np.sum(m, axis=2, keepdims=True), 1.0e-20)
        hr[k] = mr
        m = mr / np.maximum(np.sum(mr, axis=1, keepdims=True), 1.0e-20)
        hc[k] = m
    return m0, hr, hc, m


def sinkhorn_bwd(
    m0: np.ndarray, hr: np.ndarray, hc: np.ndarray, dm: np.ndarray
) -> np.ndarray:
    """Backpropagate through 8 Sinkhorn row/column normalization steps."""
    cur = dm.copy()
    for k in range(SINK_STEPS - 1, -1, -1):
        xr = m0 if k == 0 else hc[k - 1]
        yr, yc = hr[k], hc[k]
        csum = np.maximum(np.sum(yr, axis=1, keepdims=True), 1.0e-20)
        dm_r = (cur - np.sum(yc * cur, axis=1, keepdims=True)) / csum
        rsum = np.maximum(np.sum(xr, axis=2, keepdims=True), 1.0e-20)
        cur = (dm_r - np.sum(yr * dm_r, axis=2, keepdims=True)) / rsum
    return cur


def site_fwd(
    st_in: np.ndarray,
    w_pred: np.ndarray,
    bias: np.ndarray,
    ctrl: np.ndarray,
    norm: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute mHC-4 site pre-mixing, RMSNorm, and Sinkhorn state."""
    scale = 1.0 / np.sqrt(np.mean(st_in * st_in, axis=-1, keepdims=True) + RMS_EPS)
    dots = st_in @ w_pred
    raw = bias[None, :] + dots * (scale * ctrl_vec(ctrl)[None, :])
    pre_sig = sig_fn(raw[:, :4])
    hpre = pre_sig / np.maximum(np.sum(pre_sig, axis=-1, keepdims=True), 1.0e-20)
    post_sig = sig_fn(raw[:, 20:24])
    m0, hr, hc, m = sinkhorn_fwd(raw[:, 4:20])
    hres = (
        float(np.clip(ctrl[3], 0.0, 1.0)) * m
        + (1.0 - float(np.clip(ctrl[3], 0.0, 1.0)))
        * np.eye(4, dtype=np.float32)[None, :, :]
    )
    mixed = np.einsum(
        "ts,tsd->td", hpre, st_in.reshape(st_in.shape[0], 4, st_in.shape[1] // 4)
    )
    xn, rstd = rms_fwd(mixed, norm)
    sv = dict(
        st_in=st_in,
        scale=scale,
        dots=dots,
        pre_sig=pre_sig,
        hpre=hpre,
        post_sig=post_sig,
        hpost=2.0 * post_sig,
        m0=m0,
        hr=hr,
        hc=hc,
        hres=hres,
        mixed=mixed,
        rstd=rstd,
        w_pred=w_pred,
        ctrl=ctrl,
        norm=norm,
    )
    return xn, sv


def site_upd(sv: dict[str, Any], branch: np.ndarray) -> np.ndarray:
    """Combine doubly-stochastic residual mix with post-weighted branch output."""
    t, d = branch.shape
    st4 = sv["st_in"].reshape(t, 4, d)
    out4 = (
        np.einsum("tij,tjd->tid", sv["hres"], st4)
        + sv["hpost"][:, :, None] * branch[:, None, :]
    )
    return out4.reshape(t, 4 * d)


def site_updbwd(
    sv: dict[str, Any], branch: np.ndarray, dout: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Differentiate `site_upd` into stream, branch, post-gate, and Hres grads."""
    t, d = branch.shape
    d4 = dout.reshape(t, 4, d)
    st4 = sv["st_in"].reshape(t, 4, d)
    dst_res = np.einsum("tij,tid->tjd", sv["hres"], d4).reshape(t, 4 * d)
    dbr = np.einsum("ti,tid->td", sv["hpost"], d4)
    dhpo = np.einsum("tid,td->ti", d4, branch)
    dhr = np.einsum("tid,tjd->tij", d4, st4)
    return dst_res, dbr, dhpo, dhr


def site_mixbwd(
    sv: dict[str, Any],
    dxn: np.ndarray,
    dst_res: np.ndarray,
    dhpo: np.ndarray,
    dhr: np.ndarray,
) -> np.ndarray:
    """Backpropagate through mHC-4 site predictor, Sinkhorn, and pre-mix."""
    t, d = dxn.shape
    dmix = rms_bwd(sv["mixed"], sv["norm"], sv["rstd"], dxn)
    st4 = sv["st_in"].reshape(t, 4, d)
    dst_pre = (sv["hpre"][:, :, None] * dmix[:, None, :]).reshape(t, 4 * d)
    dhpre = np.einsum("td,tsd->ts", dmix, st4)
    dm = sinkhorn_bwd(
        sv["m0"], sv["hr"], sv["hc"], float(np.clip(sv["ctrl"][3], 0.0, 1.0)) * dhr
    )
    g0 = (dhpre - np.sum(dhpre * sv["hpre"], axis=-1, keepdims=True)) * (
        sv["hpre"] * (1.0 - sv["pre_sig"])
    )
    g2 = 2.0 * dhpo * sv["post_sig"] * (1.0 - sv["post_sig"])
    draw = np.concatenate([g0, (dm * sv["m0"]).reshape(t, 16), g2], axis=-1)
    grp = ctrl_vec(sv["ctrl"])[None, :]
    sc = sv["scale"]
    dsc = np.sum(draw * sv["dots"] * grp, axis=-1, keepdims=True)
    return (
        dst_res
        + dst_pre
        + (draw * (sc * grp)) @ sv["w_pred"].T
        - (dsc * (sc**3) / float(4 * d)) * sv["st_in"]
    )
