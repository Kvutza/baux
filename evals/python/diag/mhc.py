"""Exact selective-FBT mHC4 forward/backward pass in FP32 NumPy."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from diag.io import (
    pisa_blocks,
    rms_bwd,
    rms_fwd,
    rot_apply,
    sig_fn,
    silu_fn,
    silu_grad,
    yarn_rope,
)
from diag.site import site_fwd, site_mixbwd, site_upd, site_updbwd

VISITS = (0, 1, 2, 1, 2, 3, 4)
QH, KVH, HD, EXPS, TOPK, BS, SELK = 8, 1, 64, 64, 3, 64, 8


def attn_fwd(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    blocks: list[list[int]],
    scale: float,
) -> tuple[np.ndarray, list[tuple[int, int, np.ndarray, np.ndarray]]]:
    """Run causal PISA block-sparse multi-query attention forward."""
    qh, t, _hd = q.shape
    grat = qh // k.shape[0]
    out = np.zeros_like(q)
    cache = []
    for qb, kbs in enumerate(blocks):
        q0, q1 = qb * BS, min(t, (qb + 1) * BS)
        kv_i = np.concatenate([np.arange(kb * BS, min(t, (kb + 1) * BS)) for kb in kbs])
        mask = kv_i[None, :] <= np.arange(q0, q1)[:, None]
        sc = (
            np.einsum(
                "hqd,hkd->hqk", q[:, q0:q1, :], np.repeat(k[:, kv_i, :], grat, axis=0)
            )
            * scale
        )
        sc = np.where(mask[None, :, :], sc, -1.0e30)
        ex = np.where(
            mask[None, :, :], np.exp(sc - np.max(sc, axis=-1, keepdims=True)), 0.0
        )
        p = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1.0e-20)
        out[:, q0:q1, :] = np.einsum(
            "hqk,hkd->hqd", p, np.repeat(v[:, kv_i, :], grat, axis=0)
        )
        cache.append((q0, q1, kv_i, p))
    return out, cache


def attn_bwd(
    qkv: tuple[np.ndarray, np.ndarray, np.ndarray],
    out: np.ndarray,
    dout: np.ndarray,
    cache: list[tuple[int, int, np.ndarray, np.ndarray]],
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backpropagate through causal PISA block-sparse attention."""
    q, k, v = qkv
    qh, _t, hd = q.shape
    kvh = k.shape[0]
    grat = qh // kvh
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    for q0, q1, kv_i, p in cache:
        dob = dout[:, q0:q1, :]
        dvb = np.einsum("hqk,hqd->hkd", p, dob)
        dp = np.einsum("hqd,hkd->hqk", dob, np.repeat(v[:, kv_i, :], grat, axis=0))
        ds = p * (dp - np.sum(dob * out[:, q0:q1, :], axis=-1, keepdims=True)) * scale
        dq[:, q0:q1, :] = np.einsum(
            "hqk,hkd->hqd", ds, np.repeat(k[:, kv_i, :], grat, axis=0)
        )
        dkb = np.einsum("hqk,hqd->hkd", ds, q[:, q0:q1, :])
        dk[:, kv_i, :] += dkb.reshape(kvh, grat, len(kv_i), hd).sum(1)
        dv[:, kv_i, :] += dvb.reshape(kvh, grat, len(kv_i), hd).sum(1)
    return dq, dk, dv


def route_top(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select top-k experts per token with sigmoid-normalized routing weights."""
    tidx = np.argpartition(-scores, TOPK - 1, axis=-1)[:, :TOPK]
    tval = np.take_along_axis(scores, tidx, axis=-1)
    ord_i = np.argsort(-tval, axis=-1)
    tidx = np.take_along_axis(tidx, ord_i, axis=-1)
    rsig = sig_fn(np.take_along_axis(tval, ord_i, axis=-1))
    rwts = rsig / np.maximum(np.sum(rsig, axis=-1, keepdims=True), 1.0e-20)
    return tidx, rsig, rwts


def routed_fwd(
    xn_m: np.ndarray,
    w_map: dict[str, np.ndarray],
    li: int,
    ff: int,
    route: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, list[Any]]:
    """Run routed SwiGLU experts forward and cache active token slices."""
    tidx, rwts = route
    t, d = xn_m.shape
    w_gu = w_map[f"l{li}.gate_up"].reshape(EXPS, d, 2 * ff)
    w_dn = w_map[f"l{li}.down"].reshape(EXPS, ff, d)
    y_rt = np.zeros((t, d), dtype=np.float32)
    ecache: list[Any] = []
    for e in range(EXPS):
        re, se = np.where(tidx == e)
        if len(re) == 0:
            ecache.append(None)
            continue
        gue = xn_m[re] @ w_gu[e]
        ae = silu_fn(gue[:, :ff]) * gue[:, ff:]
        ye = ae @ w_dn[e]
        np.add.at(y_rt, re, ye * rwts[re, se][:, None])
        ecache.append((re, se, xn_m[re], gue, ae, ye, rwts[re, se]))
    return y_rt, ecache


def moe_fwd(
    xn_m: np.ndarray, w_map: dict[str, np.ndarray], li: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run shared plus top-k routed SwiGLU MoE branch forward."""
    w_sdn = w_map[f"l{li}.shared_dn"]
    ff = w_sdn.shape[0]
    s_gu = xn_m @ w_map[f"l{li}.shared_gu"]
    s_act = silu_fn(s_gu[:, :ff]) * s_gu[:, ff:]
    y_sh = s_act @ w_sdn
    scores = xn_m @ w_map[f"l{li}.router"]
    tidx, rsig, rwts = route_top(scores)
    y_rt, ecache = routed_fwd(xn_m, w_map, li, ff, (tidx, rwts))
    return y_sh + y_rt, dict(
        ff=ff,
        s_gu=s_gu,
        s_act=s_act,
        y_sh=y_sh,
        scores=scores,
        tidx=tidx,
        rsig=rsig,
        rwts=rwts,
        ecache=ecache,
    )


def head_eval(
    h_fin: np.ndarray, emb: np.ndarray, lbls: np.ndarray, need_bwd: bool
) -> tuple[float, np.ndarray]:
    """Compute exact full-vocab cross-entropy NLL and optional head gradient."""
    t, d = h_fin.shape
    nll_s = 0.0
    dh_fin = np.empty((t, d), dtype=np.float32)
    for c0 in range(0, t, 512):
        c1 = min(t, c0 + 512)
        lg = h_fin[c0:c1] @ emb.T
        mx = np.max(lg, axis=-1, keepdims=True)
        ex = np.exp(lg - mx)
        z = np.sum(ex, axis=-1, keepdims=True)
        lc = lbls[c0:c1]
        nll_s += float(np.sum(mx[:, 0] + np.log(z[:, 0]) - lg[np.arange(c1 - c0), lc]))
        if need_bwd:
            pr = ex / z
            pr[np.arange(c1 - c0), lc] -= 1.0
            dh_fin[c0:c1] = (pr * (1.0 / float(t))) @ emb
    return nll_s / float(t), dh_fin


def expert_bwd(
    ec: tuple[Any, ...], dy_m: np.ndarray, w_ge: np.ndarray, w_de: np.ndarray, ff: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backpropagate through one routed SwiGLU expert."""
    re, _se, _xe, gue, _ae, _ye, we = ec
    dyew = dy_m[re] * we[:, None]
    dae = dyew @ w_de.T
    dgue = np.concatenate(
        [dae * gue[:, ff:] * silu_grad(gue[:, :ff]), dae * silu_fn(gue[:, :ff])],
        axis=-1,
    )
    return dyew, dgue, dgue @ w_ge.T


def routed_bwd(
    sv: dict[str, Any], w_map: dict[str, np.ndarray], dy_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Backpropagate through all active routed experts and return busiest expert."""
    li, ff = sv["li"], sv["ff"]
    t, d = dy_m.shape
    w_gu = w_map[f"l{li}.gate_up"].reshape(EXPS, d, 2 * ff)
    w_dn = w_map[f"l{li}.down"].reshape(EXPS, ff, d)
    dx_rt = np.zeros((t, d), dtype=np.float32)
    rt_dw = np.zeros((t, TOPK), dtype=np.float32)
    best_e, best_n = None, 0
    for e, ec in enumerate(sv["ecache"]):
        if ec is None:
            continue
        rt_dw[ec[0], ec[1]] = np.sum(dy_m[ec[0]] * ec[5], axis=-1)
        dyew, dgue, dxe = expert_bwd(ec, dy_m, w_gu[e], w_dn[e], ff)
        np.add.at(dx_rt, ec[0], dxe)
        if len(ec[0]) > best_n:
            best_n = len(ec[0])
            best_e = (e, ec[2], ec[3], ec[4], ec[5], dyew, dgue, w_gu[e], w_dn[e])
    return dx_rt, rt_dw, best_e


def qkv_step(
    xn_a: np.ndarray, w_qkv: np.ndarray, ctx: dict[str, Any]
) -> dict[str, Any]:
    """Run QKV projection, RoPE, and PISA block-sparse attention."""
    t = xn_a.shape[0]
    y_qkv = xn_a @ w_qkv
    q = rot_apply(
        y_qkv[:, : QH * HD].reshape(t, QH, HD).transpose(1, 0, 2),
        ctx["rcos"][None],
        ctx["rsin"][None],
        inv=False,
    )
    k = rot_apply(
        y_qkv[:, QH * HD : (QH + KVH) * HD].reshape(t, KVH, HD).transpose(1, 0, 2),
        ctx["rcos"][None],
        ctx["rsin"][None],
        inv=False,
    )
    v0 = y_qkv[:, (QH + KVH) * HD :].reshape(t, KVH, HD).transpose(1, 0, 2)
    aout, pc = attn_fwd(q, k, v0, ctx["blocks"], ctx["ascale"])
    return dict(
        y_qkv=y_qkv,
        q=q,
        k=k,
        v=v0,
        aout=aout,
        pc=pc,
        x_at=aout.transpose(1, 0, 2).reshape(t, xn_a.shape[1]),
    )


def visit_fwd(
    st: np.ndarray,
    w_map: dict[str, np.ndarray],
    vi: int,
    li: int,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute one selective-FBT layer visit forward."""
    xn_a, sv_a = site_fwd(
        st,
        w_map[f"l{li}.att_pred"],
        w_map[f"l{li}.att_bias"],
        w_map[f"l{li}.att_ctrl"],
        w_map[f"l{li}.att_norm"],
    )
    asv = qkv_step(xn_a, w_map[f"l{li}.qkv"], ctx)
    y_out = asv["x_at"] @ w_map[f"l{li}.out"]
    xn_m, sv_m = site_fwd(
        site_upd(sv_a, y_out),
        w_map[f"l{li}.moe_pred"],
        w_map[f"l{li}.moe_bias"],
        w_map[f"l{li}.moe_ctrl"],
        w_map[f"l{li}.moe_norm"],
    )
    y_moe, msv = moe_fwd(xn_m, w_map, li)
    return site_upd(sv_m, y_moe), dict(
        vi=vi,
        li=li,
        sv_a=sv_a,
        xn_a=xn_a,
        y_out=y_out,
        sv_m=sv_m,
        xn_m=xn_m,
        y_moe=y_moe,
        **asv,
        **msv,
    )


def moe_bwdstep(
    sv: dict[str, Any], w_map: dict[str, np.ndarray], dst: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray], Any]:
    """Backpropagate through MoE site, shared expert, router, and routed experts."""
    li, ff = sv["li"], sv["ff"]
    dst_rm, dy_m, dhpo_m, dhr_m = site_updbwd(sv["sv_m"], sv["y_moe"], dst)
    d_sact = dy_m @ w_map[f"l{li}.shared_dn"].T
    d_sgu = np.concatenate(
        [
            d_sact * sv["s_gu"][:, ff:] * silu_grad(sv["s_gu"][:, :ff]),
            d_sact * silu_fn(sv["s_gu"][:, :ff]),
        ],
        axis=-1,
    )
    dx_sh = d_sgu @ w_map[f"l{li}.shared_gu"].T
    dx_rt, rt_dw, best_e = routed_bwd(sv, w_map, dy_m)
    d_scr = np.zeros((dy_m.shape[0], EXPS), dtype=np.float32)
    np.put_along_axis(
        d_scr,
        sv["tidx"],
        (rt_dw - np.sum(sv["rwts"] * rt_dw, axis=-1, keepdims=True))
        * sv["rwts"]
        * (1.0 - sv["rsig"]),
        axis=-1,
    )
    dx_rtr = d_scr @ w_map[f"l{li}.router"].T
    dst_mid = site_mixbwd(sv["sv_m"], dx_sh + dx_rt + dx_rtr, dst_rm, dhpo_m, dhr_m)
    return (
        dst_mid,
        dict(
            d_sgu=d_sgu,
            dx_sh=dx_sh,
            dy_m=dy_m,
            d_sact=d_sact,
            d_scr=d_scr,
            dx_rtr=dx_rtr,
        ),
        best_e,
    )


def attn_bwdstep(
    sv: dict[str, Any],
    w_map: dict[str, np.ndarray],
    dst_mid: np.ndarray,
    ctx: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Backpropagate through attention site, output projection, PISA, and QKV."""
    li = sv["li"]
    t = sv["xn_a"].shape[0]
    dst_ra, dy_o, dhpo_a, dhr_a = site_updbwd(sv["sv_a"], sv["y_out"], dst_mid)
    dx_at = dy_o @ w_map[f"l{li}.out"].T
    dq, dk, dv = attn_bwd(
        (sv["q"], sv["k"], sv["v"]),
        sv["aout"],
        dx_at.reshape(t, QH, HD).transpose(1, 0, 2),
        sv["pc"],
        ctx["ascale"],
    )
    dy_qkv = np.concatenate(
        [
            rot_apply(dq, ctx["rcos"][None], ctx["rsin"][None], inv=True)
            .transpose(1, 0, 2)
            .reshape(t, QH * HD),
            rot_apply(dk, ctx["rcos"][None], ctx["rsin"][None], inv=True)
            .transpose(1, 0, 2)
            .reshape(t, KVH * HD),
            dv.transpose(1, 0, 2).reshape(t, KVH * HD),
        ],
        axis=-1,
    )
    dxn_a = dy_qkv @ w_map[f"l{li}.qkv"].T
    dst = site_mixbwd(sv["sv_a"], dxn_a, dst_ra, dhpo_a, dhr_a)
    return dst, dict(dy_qkv=dy_qkv, dxn_a=dxn_a, dy_o=dy_o, dx_at=dx_at)


def store_recs(
    recs: dict[str, dict[str, np.ndarray]],
    sv: dict[str, Any],
    w_map: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    best_e: Any,
) -> None:
    """Record exact `(X, Y, dY, W, dX)` tensors for each linear op in a visit."""
    tag, li = f"v{sv['vi']}_l{sv['li']}", sv["li"]
    recs[f"{tag}.qkv"] = dict(
        X=sv["xn_a"],
        Y=sv["y_qkv"],
        dY=grads["dy_qkv"],
        W=w_map[f"l{li}.qkv"],
        dX=grads["dxn_a"],
    )
    recs[f"{tag}.out"] = dict(
        X=sv["x_at"],
        Y=sv["y_out"],
        dY=grads["dy_o"],
        W=w_map[f"l{li}.out"],
        dX=grads["dx_at"],
    )
    recs[f"{tag}.shared_gu"] = dict(
        X=sv["xn_m"],
        Y=sv["s_gu"],
        dY=grads["d_sgu"],
        W=w_map[f"l{li}.shared_gu"],
        dX=grads["dx_sh"],
    )
    recs[f"{tag}.shared_dn"] = dict(
        X=sv["s_act"],
        Y=sv["y_sh"],
        dY=grads["dy_m"],
        W=w_map[f"l{li}.shared_dn"],
        dX=grads["d_sact"],
    )
    recs[f"{tag}.router"] = dict(
        X=sv["xn_m"],
        Y=sv["scores"],
        dY=grads["d_scr"],
        W=w_map[f"l{li}.router"],
        dX=grads["dx_rtr"],
    )
    if best_e is not None:
        recs[f"{tag}.moe_dn_e{best_e[0]}"] = dict(
            X=best_e[3],
            Y=best_e[4],
            dY=best_e[5],
            W=best_e[8],
            dX=best_e[5] @ best_e[8].T,
        )
        recs[f"{tag}.moe_gu_e{best_e[0]}"] = dict(
            X=best_e[1],
            Y=best_e[2],
            dY=best_e[6],
            W=best_e[7],
            dX=best_e[6] @ best_e[7].T,
        )


def visit_bwd(
    sv: dict[str, Any],
    w_map: dict[str, np.ndarray],
    dst: np.ndarray,
    ctx: dict[str, Any],
    recs: dict[str, dict[str, np.ndarray]],
) -> np.ndarray:
    """Backpropagate one selective-FBT visit and record layer linear tensors."""
    dst_mid, mgr, best_e = moe_bwdstep(sv, w_map, dst)
    dst_out, agr = attn_bwdstep(sv, w_map, dst_mid, ctx)
    store_recs(recs, sv, w_map, {**mgr, **agr}, best_e)
    return dst_out


def mhc_eval(
    w_map: dict[str, np.ndarray],
    toks: np.ndarray,
    lbls: np.ndarray,
    need_bwd: bool = True,
) -> tuple[float, dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Evaluate exact mHC4 forward NLL and optional per-visit backward tensors."""
    t = len(toks)
    emb = w_map["embedding_readout"]
    rcos, rsin = yarn_rope(t, HD)
    ctx = dict(
        rcos=rcos,
        rsin=rsin,
        blocks=pisa_blocks(t, BS, SELK),
        ascale=1.0 / math.sqrt(float(HD)),
    )
    st = np.tile(emb[toks], (1, 4))
    saved = []
    for vi, li in enumerate(VISITS):
        st, sv = visit_fwd(st, w_map, vi, li, ctx)
        saved.append(sv)
    cur_x = st.reshape(t, 4, emb.shape[1]).mean(axis=1)
    h_fin, f_rstd = rms_fwd(cur_x, w_map["final_norm"])
    nll, dh_fin = head_eval(h_fin, emb, lbls, need_bwd)
    if not need_bwd:
        return nll, {}, {}
    dst = np.tile(0.25 * rms_bwd(cur_x, w_map["final_norm"], f_rstd, dh_fin), (1, 4))
    recs: dict[str, dict[str, np.ndarray]] = {}
    for sv in reversed(saved):
        dst = visit_bwd(sv, w_map, dst, ctx, recs)
    return nll, recs, dict(h_fin=h_fin, dh_fin=dh_fin)
