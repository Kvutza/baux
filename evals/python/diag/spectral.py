"""M4 NatSpec/Newton-Muon/Muon/PolyPolar comparison and post-polar sketch checks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from diag.mhc import mhc_eval
from diag.probes import cos_mat, fwht_rows, sample_coord


def polar_op(g_m: np.ndarray) -> np.ndarray:
    """Return exact orthogonal polar factor `U V^T` of `g_m`."""
    u, _, vt = np.linalg.svd(g_m, full_matrices=False)
    return u @ vt


def natspec_op(g_m: np.ndarray, s_m: np.ndarray, sdamp: float) -> np.ndarray:
    """Compute exact `GL(n)`-invariant forward-whitened KL-spectral update."""
    gl = g_m.T
    gs = gl @ np.linalg.inv(s_m)
    c_m = 0.5 * (gs @ gl.T + (gs @ gl.T).T)
    ev, q = np.linalg.eigh(c_m)
    linvh = (q / np.sqrt(np.maximum(ev, 0.0) + sdamp * sdamp)) @ q.T
    return (linvh @ gs).T


def natspec_sub(
    g_m: np.ndarray, x_m: np.ndarray, r_s: int = 32, k_l: int = 16, ridge: float = 0.05
) -> np.ndarray:
    """Compute sub-cubic spiked Woodbury `NatSpec` approximation with `trust_fix`."""
    gl = g_m.T
    ev, u = np.linalg.eigh((x_m.T @ x_m) / float(x_m.shape[0]))
    uk = u[:, np.argsort(ev)[::-1][:r_s]]
    lk = np.maximum(ev[np.argsort(ev)[::-1][:r_s]], 0.0)
    gs = (gl / ridge) - ((gl @ uk) * (lk / (ridge * (ridge + lk)))[None, :]) @ uk.T
    q, _ = np.linalg.qr(
        gs
        @ (gl.T @ (gl @ np.random.default_rng(7).standard_normal((x_m.shape[1], k_l)))),
        mode="reduced",
    )
    b = q.T @ (gs @ (gl.T @ q))
    evb, ub = np.linalg.eigh(0.5 * (b + b.T))
    evb = np.maximum(evb, 0.0)
    s2 = max(0.0625 * float(np.mean(evb)), 1e-12)
    ul = gs / math.sqrt(s2) + q @ (
        ((ub * (1.0 / np.sqrt(evb + s2) - 1.0 / math.sqrt(s2))) @ ub.T) @ (q.T @ gs)
    )
    etr = ridge * float(np.sum(ul * ul)) + float(
        np.sum((ul @ (uk * np.sqrt(lk)[None, :])) ** 2)
    )
    return (ul * math.sqrt(float(gl.shape[0]) / max(etr, 1e-30))).T


def polypolar_op(g_m: np.ndarray, k: int = 16, alpha: float = 0.25) -> np.ndarray:
    """Compute spiked-block relativistic polar update `PolyPolar`."""
    u, s, vt = np.linalg.svd(g_m, full_matrices=False)
    k = min(k, len(s))
    rms = math.sqrt(float(np.mean(s * s)))
    sk = float(s[k - 1]) if k > 0 else rms
    sblk = max(alpha * math.sqrt(rms * sk), 1e-12)
    fs = np.empty_like(s)
    fs[:k] = s[:k] / np.sqrt(s[:k] ** 2 + (alpha * rms) ** 2)
    fs[k:] = s[k:] / math.sqrt(sblk * sblk + (sk * sk if k < len(s) else 0.0))
    return (u * fs[None, :]) @ vt


def agg_grads(
    recs: dict[str, dict[str, np.ndarray]],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, list[tuple[np.ndarray, np.ndarray]]],
]:
    """Aggregate exact gradients, input covariances, and `(X, R)` pairs per param."""
    agg_g: dict[str, np.ndarray] = {}
    agg_s: dict[str, np.ndarray] = {}
    agg_c: dict[str, int] = {}
    agg_xr: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for name, rec in sorted(recs.items()):
        if "moe_" in name:
            continue
        _, pname = name.split("_", 1)
        x_m, r_m = rec["X"].astype(np.float64), rec["dY"].astype(np.float64)
        g_m, s_m = x_m.T @ r_m, (x_m.T @ x_m) / float(x_m.shape[0])
        if pname not in agg_g:
            agg_g[pname], agg_s[pname], agg_c[pname], agg_xr[pname] = (
                g_m.copy(),
                s_m.copy(),
                1,
                [(x_m, r_m)],
            )
        else:
            agg_g[pname] += g_m
            agg_s[pname] += s_m
            agg_c[pname] += 1
            agg_xr[pname].append((x_m, r_m))
    return agg_g, {p: agg_s[p] / float(agg_c[p]) for p in agg_g}, agg_xr


def out_energy(
    dirs: dict[str, np.ndarray], s_map: dict[str, np.ndarray], ridge: float
) -> float:
    """Compute total global output perturbation energy `sum tr(U^T S_reg U)`."""
    return sum(
        float(np.sum(u * ((s_map[p] + ridge * np.eye(u.shape[0])) @ u)))
        for p, u in dirs.items()
    )


def eval_curve(
    w_map: dict[str, np.ndarray],
    dirs: dict[str, np.ndarray],
    val: tuple[np.ndarray, np.ndarray, float],
    nfac: float,
    lrs: tuple[float, ...],
) -> dict[str, Any]:
    """Evaluate simultaneous all-layer held-out 1-step validation NLL across LRs."""
    vtoks, vlbls, base_nll = val
    curve: dict[str, float] = {}
    best_d, best_lr = -1e9, 0.0
    for lr in lrs:
        w_try = dict(w_map)
        for p, u_m in dirs.items():
            w_try[p] = (w_map[p].astype(np.float64) - (lr * nfac) * u_m).astype(
                np.float32
            )
        n_try, _, _ = mhc_eval(w_try, vtoks, vlbls, need_bwd=False)
        d_nll = base_nll - n_try
        curve[str(lr)] = round(d_nll, 6)
        if d_nll > best_d:
            best_d, best_lr = d_nll, lr
    return dict(best_drop=best_d, best_lr=best_lr, curve=curve)


def m4_ops(
    g_m: np.ndarray, s_m: np.ndarray, x_all: np.ndarray, ridge: float
) -> dict[str, np.ndarray]:
    """Build the 5 M4 update directions for a single dense parameter matrix."""
    sinv = np.linalg.inv(s_m)
    sd = 0.25 * math.sqrt(
        max(float(np.trace(g_m.T @ sinv @ g_m)) / float(g_m.shape[1]), 1e-12)
    )
    return dict(
        muon=polar_op(g_m),
        natspec_exact=natspec_op(g_m, s_m, sd),
        natspec_subcubic=natspec_sub(g_m, x_all, r_s=32, k_l=16, ridge=ridge),
        newton_muon=polar_op(sinv @ g_m),
        polypolar=polypolar_op(g_m, k=16, alpha=0.25),
    )


def layer_stats(
    g_m: np.ndarray, s_r: np.ndarray, ops: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Compute offline direction-efficiency and output-energy blowup ratios."""
    ms = {}
    for m, u_m in ops.items():
        oe = float(np.sum(u_m * (s_r @ u_m)))
        inn = float(np.sum(g_m * u_m))
        ms[m] = dict(
            out_e_row=oe / float(g_m.shape[1]),
            eff_out=inn / max(math.sqrt(oe), 1e-30),
            eff_frob=inn / max(float(np.linalg.norm(u_m)), 1e-30),
        )
    return dict(
        **ms,
        ratio_ns_muon=ms["natspec_exact"]["eff_out"]
        / max(ms["muon"]["eff_out"], 1e-30),
        ratio_sub_muon=ms["natspec_subcubic"]["eff_out"]
        / max(ms["muon"]["eff_out"], 1e-30),
        ratio_nm_blowup=ms["newton_muon"]["out_e_row"]
        / max(ms["natspec_exact"]["out_e_row"], 1e-30),
    )


def run_m4(
    w_map: dict[str, np.ndarray],
    recs: dict[str, dict[str, np.ndarray]],
    vtoks: np.ndarray,
    vlbls: np.ndarray,
    ridge: float = 0.05,
) -> dict[str, Any]:
    """Run M4 offline efficiency and real held-out 1-step NLL comparisons."""
    agg_g, s_map, agg_xr = agg_grads(recs)
    methods = ("muon", "natspec_exact", "natspec_subcubic", "newton_muon", "polypolar")
    dirs: dict[str, dict[str, np.ndarray]] = {m: {} for m in methods}
    per_l: dict[str, Any] = {}
    for p, g_m in sorted(agg_g.items()):
        s_r = s_map[p] + ridge * np.eye(g_m.shape[0])
        ops = m4_ops(g_m, s_r, np.concatenate([t[0] for t in agg_xr[p]], axis=0), ridge)
        for m, u_m in ops.items():
            dirs[m][p] = u_m
        per_l[p] = layer_stats(g_m, s_r, ops)
    base_nll, _, _ = mhc_eval(w_map, vtoks, vlbls, need_bwd=False)
    mu_e = out_energy(dirs["muon"], s_map, ridge)
    lrs = (5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2)
    drops = {
        m: eval_curve(
            w_map,
            dirs[m],
            (vtoks, vlbls, base_nll),
            math.sqrt(mu_e / max(out_energy(dirs[m], s_map, ridge), 1e-30)),
            lrs,
        )
        for m in methods
    }
    return dict(base_val_nll=base_nll, per_layer=per_l, real_1step_val_drops=drops)


def sketch_layer(
    g_true: np.ndarray,
    x_all: np.ndarray,
    r_all: np.ndarray,
    rng: np.random.Generator,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Measure Frobenius and post-polar cosines for coordinate and token sketches."""
    p_true = polar_op(g_true)
    row: dict[str, float] = {}
    sdirs: dict[str, np.ndarray] = {}
    r_wht = fwht_rows(r_all)
    for tag, a_r, do_w, h in [
        ("I_h8", r_all, False, 8),
        ("I_h32", r_all, False, 32),
        ("WHT_h8", r_wht, True, 8),
        ("WHT_h32", r_wht, True, 32),
    ]:
        gh = sample_coord(x_all, a_r, h, rng, do_w)[:, : r_all.shape[1]]
        ph = polar_op(gh)
        row[f"{tag}_frob"], row[f"{tag}_polar"] = (
            cos_mat(g_true, gh),
            cos_mat(p_true, ph),
        )
        if tag != "WHT_h8":
            sdirs[f"coord_{tag}"] = ph
    w_tok = np.linalg.norm(x_all, axis=1) * np.linalg.norm(r_all, axis=1)
    p_tok = w_tok / max(float(np.sum(w_tok)), 1e-30)
    for kt in (128, 512):
        ch = rng.choice(x_all.shape[0], size=kt, replace=True, p=p_tok)
        gh = (
            x_all[ch] / (float(kt) * np.maximum(p_tok[ch], 1e-30))[:, None]
        ).T @ r_all[ch]
        ph = polar_op(gh)
        row[f"tok_k{kt}_frob"], row[f"tok_k{kt}_polar"] = (
            cos_mat(g_true, gh),
            cos_mat(p_true, ph),
        )
        sdirs[f"tok_imp_k{kt}"] = ph
    return row, sdirs


def polar_ops(
    g_m: np.ndarray, s_base: np.ndarray, ridge: float
) -> dict[str, np.ndarray]:
    """Compute Muon, Newton-Muon, and ridge-0.05/0.50 NatSpec directions."""
    eye = np.eye(g_m.shape[0])
    s_r, s5 = s_base + ridge * eye, s_base + 0.5 * eye
    sinv, s5inv = np.linalg.inv(s_r), np.linalg.inv(s5)
    d0 = 0.25 * math.sqrt(
        max(float(np.trace(g_m.T @ sinv @ g_m)) / float(g_m.shape[1]), 1e-12)
    )
    d5 = 0.25 * math.sqrt(
        max(float(np.trace(g_m.T @ s5inv @ g_m)) / float(g_m.shape[1]), 1e-12)
    )
    return dict(
        muon=polar_op(g_m),
        newton_muon=polar_op(sinv @ g_m),
        natspec_exact=natspec_op(g_m, s_r, d0),
        natspec_r05=natspec_op(g_m, s5, d5),
    )


def run_polar(
    w_map: dict[str, np.ndarray],
    recs: dict[str, dict[str, np.ndarray]],
    vtoks: np.ndarray,
    vlbls: np.ndarray,
    rng: np.random.Generator,
    ridge: float = 0.05,
) -> dict[str, Any]:
    """Run post-polar M1 sketch check and extended-LR M4 peak validation sweep."""
    agg_g, s_map, agg_xr = agg_grads(recs)
    sketch_cos: dict[str, dict[str, float]] = {}
    sdirs: dict[str, dict[str, np.ndarray]] = {
        k: {}
        for k in (
            "coord_I_h8",
            "coord_I_h32",
            "coord_WHT_h32",
            "tok_imp_k128",
            "tok_imp_k512",
        )
    }
    dirs: dict[str, dict[str, np.ndarray]] = {
        k: {} for k in ("muon", "natspec_exact", "natspec_r05", "newton_muon")
    }
    for p, g_m in sorted(agg_g.items()):
        row, sd_p = sketch_layer(
            g_m,
            np.concatenate([t[0] for t in agg_xr[p]], axis=0),
            np.concatenate([t[1] for t in agg_xr[p]], axis=0),
            rng,
        )
        sketch_cos[p] = row
        for k, val in sd_p.items():
            sdirs[k][p] = val
        for k, val in polar_ops(g_m, s_map[p], ridge).items():
            dirs[k][p] = val
    base_nll, _, _ = mhc_eval(w_map, vtoks, vlbls, need_bwd=False)
    mu_e = out_energy(dirs["muon"], s_map, ridge)
    grid = {
        "muon": (dirs["muon"], (0.004, 0.008, 0.012, 0.016)),
        "natspec_exact": (dirs["natspec_exact"], (0.016, 0.032, 0.064, 0.128, 0.256)),
        "natspec_r05": (dirs["natspec_r05"], (0.008, 0.016, 0.032, 0.064, 0.128)),
        "newton_muon": (dirs["newton_muon"], (0.016, 0.032, 0.064, 0.128, 0.256)),
        **{k: (sdirs[k], (0.004, 0.008, 0.012)) for k in sdirs},
    }
    drops = {
        m: eval_curve(
            w_map,
            md,
            (vtoks, vlbls, base_nll),
            math.sqrt(mu_e / max(out_energy(md, s_map, ridge), 1e-30)),
            lrs,
        )
        for m, (md, lrs) in grid.items()
    }
    return dict(base_val_nll=base_nll, sketch_cos=sketch_cos, drops=drops)
