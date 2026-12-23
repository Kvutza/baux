"""Streaming, calibration, fork, and steady-state CPU probes for `eval_cpu`."""

from __future__ import annotations

import os
import resource
import sys
import tempfile
import time
from typing import Any

import baux
import numpy as np
from baux.enn.posterior_flags import PosteriorFlags

DRAW_FLAGS = PosteriorFlags(observation_noise=True)
LOO_FLAGS = PosteriorFlags(exclude_nearest=True, observation_noise=True)
RANGES_12D = 10.0 ** np.linspace(-2.0, 2.0, 12)


def loglik(y: np.ndarray, mu: np.ndarray, se: np.ndarray) -> float:
    """Mean Gaussian predictive log-likelihood (larger is better)."""
    yv = np.asarray(y, dtype=float).ravel()
    mv = np.asarray(mu, dtype=float).ravel()
    sv = np.maximum(np.asarray(se, dtype=float).ravel(), 1e-12)
    var = sv * sv
    return float(-0.5 * np.mean(((yv - mv) ** 2) / var + np.log(2.0 * np.pi * var)))


def rmse(y: np.ndarray, mu: np.ndarray) -> float:
    """Root-mean-square error between targets and predicted means."""
    diff = np.asarray(mu, dtype=float).ravel() - np.asarray(y, dtype=float).ravel()
    return float(np.sqrt(np.mean(diff**2)))


def rss_mib() -> float:
    """Process peak resident set size in MiB."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return float(ru) / scale


def make_sparse(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """12D irrelevant-inputs stream (`y = sin(6 pi x0) + sin(6 pi x1) + 0.1 eps`)."""
    x = rng.random((n, 12))
    y = (
        np.sin(6.0 * np.pi * x[:, 0])
        + np.sin(6.0 * np.pi * x[:, 1])
        + 0.1 * rng.standard_normal(n)
    )
    return x, y.reshape(-1, 1)


def make_ranges(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """12D unequal-ranges stream (`s_i = 10^linspace(-2, 2, 12)`, `10^4x` spread)."""
    u = rng.random((n, 12))
    y = (u - 0.5).sum(axis=1) + 0.1 * rng.standard_normal(n)
    return u * RANGES_12D, y.reshape(-1, 1)


def build_enn(name: str, x: np.ndarray, y: np.ndarray, work_dir: str) -> baux.ENNState:
    """Construct a functional `ENNState` for the named index/metric arm."""
    if name == "flat":
        return baux.enn_init(x, y, index="flat")
    if name == "flat_scale_x":
        return baux.enn_init(x, y, index="flat", scale_x=True)
    mdir = os.path.join(work_dir, name)
    os.makedirs(mdir, exist_ok=True)
    ml = "auto" if name == "bpann_disk_auto" else "none"
    return baux.enn_init(
        x,
        y,
        index="bpann_disk",
        work_dir=mdir,
        storage="disk",
        metric_learning=ml,
    )


def _ingestspan(
    state: baux.ENNState | None,
    name: str,
    xy: tuple[np.ndarray, np.ndarray],
    span: tuple[int, int, int],
    wdir: str,
) -> baux.ENNState:
    x_all, y_all = xy
    lo, hi, batch_sz = span
    for start in range(lo, hi, batch_sz):
        end = min(hi, start + batch_sz)
        if state is None:
            state = build_enn(name, x_all[start:end], y_all[start:end], wdir)
        else:
            state = baux.append(state, x_all[start:end], y_all[start:end])
    assert state is not None
    return baux.ensure_sync(state)


def _streamrow(
    state: baux.ENNState,
    xy_test: tuple[np.ndarray, np.ndarray, float],
    params: Any,
    span: tuple[int, int],
    times: tuple[float, float, float, float],
) -> dict[str, Any]:
    x_test, y_test, y_std = xy_test
    lo, hi = span
    t0, t1, t2, t3 = times
    post = baux.posterior(state, x_test, params, flags=DRAW_FLAGS)
    t3 = time.perf_counter()
    metric = state.metric
    return {
        "n": hi,
        "loglik": loglik(y_test, post.mu, post.se),
        "nrmse": rmse(y_test, post.mu) / y_std,
        "add_us_per_row": (t1 - t0) * 1e6 / float(hi - lo),
        "fit_ms": (t2 - t1) * 1e3,
        "query_ms_per_pt": (t3 - t2) * 1e3 / float(len(x_test)),
        "bytes_per_row": state.memory_bytes() / float(hi),
        "learned_metric": bool(metric.uses_learned_metric)
        if metric is not None
        else False,
    }


def _streamarm(
    name: str, fn: Any, cfg: tuple[tuple[int, ...], int, int, int, int], seed: int
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    xy = fn(max(cfg[0]), rng)
    x_test, y_test = fn(cfg[2], rng)
    xy_test = (x_test, y_test, float(np.std(y_test)))
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="baux_eval_cpu_") as wdir:
        state: baux.ENNState | None = None
        lo = 0
        for hi in cfg[0]:
            t0 = time.perf_counter()
            state = _ingestspan(state, name, xy, (lo, hi, cfg[1]), wdir)
            t1 = time.perf_counter()
            params = baux.fit(
                state,
                k=10,
                num_candidates=cfg[3],
                num_samples=cfg[4],
                seed=seed + 1,
            )
            t2 = time.perf_counter()
            rows.append(_streamrow(state, xy_test, params, (lo, hi), (t0, t1, t2, t2)))
            lo = hi
    return rows


def eval_stream(*, quick: bool = False, seed: int = 0) -> dict[str, Any]:
    """12D streaming prediction, COW append, fit, and query scaling."""
    cfg = (
        ((200, 1000), 100, 200, 30, 20)
        if quick
        else ((1000, 10000, 100000), 500, 1000, 100, 100)
    )
    arms = ("flat", "flat_scale_x", "bpann_disk", "bpann_disk_auto")
    streams = (("irrelevant_12d", make_sparse), ("different_ranges_12d", make_ranges))
    return {
        tag: {name: _streamarm(name, fn, cfg, seed) for name in arms}
        for tag, fn in streams
    }


def _spheredata(
    quick: bool, seed: int
) -> tuple[
    np.random.Generator,
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    n_train = 1000 if quick else 10000
    n_test = 200 if quick else 1000
    rng = np.random.default_rng(seed)
    center = rng.uniform(-0.3, 0.3, size=(1, 100))
    x_tr = rng.uniform(-1.0, 1.0, size=(n_train, 100))
    y_raw = -np.sum((x_tr - center) ** 2, axis=1, keepdims=True)
    y_mean, y_sd = float(np.mean(y_raw)), float(np.std(y_raw))
    x_te = rng.uniform(-1.0, 1.0, size=(n_test, 100))
    y_te = (-np.sum((x_te - center) ** 2, axis=1, keepdims=True) - y_mean) / y_sd
    return rng, (x_tr, (y_raw - y_mean) / y_sd), (x_te, y_te)


def _calibratesphere(
    st: baux.ENNState,
    train: tuple[np.ndarray, np.ndarray],
    params: Any,
    rng: np.random.Generator,
) -> tuple[baux.ENNState, float]:
    x_tr, y_tr = train
    t1 = time.perf_counter()
    idx = rng.choice(len(x_tr), size=min(200, len(x_tr)), replace=False)
    loo = baux.posterior(st, x_tr[idx], params, flags=LOO_FLAGS)
    st_cal = baux.calibrate(st, baux.Affine.fit_wls(loo.mu, y_tr[idx], loo.se))
    return st_cal, (time.perf_counter() - t1) * 1e3


def eval_sphere(*, quick: bool = False, seed: int = 0) -> dict[str, float]:
    """100D shifted sphere + fixed-sample LOO WLS affine calibration."""
    rng, train, (x_te, y_te) = _spheredata(quick, seed)
    te_sd = float(np.std(y_te))

    t0 = time.perf_counter()
    st = baux.enn_init(train[0], train[1], index="flat")
    params = baux.fit(
        st, k=10, num_candidates=30, num_samples=30 if quick else 100, seed=seed + 1
    )
    fit_ms = (time.perf_counter() - t0) * 1e3
    raw = baux.posterior(st, x_te, params, flags=DRAW_FLAGS)
    st_cal, cal_ms = _calibratesphere(st, train, params, rng)
    cal = baux.posterior(st_cal, x_te, params, flags=DRAW_FLAGS)

    return {
        "raw_nrmse": rmse(y_te, raw.mu) / te_sd,
        "wls_nrmse": rmse(y_te, cal.mu) / te_sd,
        "raw_loglik": loglik(y_te, raw.mu, raw.se),
        "wls_loglik": loglik(y_te, cal.mu, cal.se),
        "fit_ms": fit_ms,
        "calibrate_ms": cal_ms,
    }


def _warm50d(quick: bool, seed: int) -> tuple[Any, float]:
    n_warm = 1000 if quick else 10000
    bounds = np.tile([-1.0, 1.0], (50, 1))
    pipe = baux.chain(
        baux.raasp(20, num_candidates=512 if quick else 2000),
        baux.enn(k=10, num_samples=20),
        baux.ucb(1.0),
    )
    st = baux.init(bounds, pipe, seed=seed, device="cpu")
    rng = np.random.default_rng(seed)
    xw = rng.uniform(-1.0, 1.0, size=(n_warm, 50))
    yw = -np.sum(xw * xw, axis=1)
    t0 = time.perf_counter()
    st, _ = baux.tell(st, xw, yw, return_mu=False)
    return st, (time.perf_counter() - t0) * 1e3


def eval_fork(*, quick: bool = False, seed: int = 0) -> dict[str, float]:
    """FBIP `ImLog` O(1) branching (`fork` + `pmap`) on a warm 50D state."""
    n_forks = 64 if quick else 256
    branches = 4 if quick else 16
    st, tell_warm_ms = _warm50d(quick, seed)

    rss0 = rss_mib()
    t1 = time.perf_counter()
    forks = [st.fork(k) for k in baux.split(st.key, n_forks)]
    fork_us = (time.perf_counter() - t1) * 1e6 / float(n_forks)
    rss1 = rss_mib()
    assert len(forks) == n_forks

    t2 = time.perf_counter()
    digests = baux.pmap(
        st,
        st.key,
        branches,
        lambda i, s, _k: baux.step(
            s, lambda x: -np.sum((x - 0.05 * float(i)) ** 2, axis=1), num_arms=8
        )[0].digest(),
    )
    return {
        "warm_tell_ms": tell_warm_ms,
        "fork_us": fork_us,
        "fork_rss_delta_mib": max(0.0, rss1 - rss0),
        "pmap_ms": (time.perf_counter() - t2) * 1e3,
        "unique_branch_ratio": len(set(digests)) / float(branches),
    }


def _steadyrun(
    case: tuple[str, int, int, int, bool],
    n_warm: int,
    rounds: int,
    nsamp: int,
    seed: int,
) -> dict[str, Any]:
    _, dim, cands, arms, scx = case
    bounds = np.tile([-5.0, 5.0], (dim, 1))
    rng = np.random.default_rng(seed + dim + n_warm)
    pipe = baux.chain(
        baux.lhd(10),
        baux.raasp(20, num_candidates=cands),
        baux.enn(k=10, num_samples=nsamp, scale_x=scx),
        baux.ucb(1.0),
    )
    st = baux.init(bounds, pipe, seed=seed, device="cpu")
    xw = rng.uniform(-5.0, 5.0, size=(n_warm, dim))
    st, _ = baux.tell(
        st, xw, -np.sum((xw - 0.25) ** 2, axis=1) / float(dim), return_mu=False
    )
    forked = st.fork(baux.key(seed + 99))
    xf = rng.uniform(-5.0, 5.0, size=(8, dim))
    forked, _ = baux.tell(
        forked, xf, -np.sum(xf * xf, axis=1) / float(dim), return_mu=False
    )
    shares = st.shares_slabs(forked)
    ask_ms, tell_ms = _steadytimes(st, dim, arms, rounds)
    return {
        "n_warm": n_warm,
        "median_ask_ms": float(np.median(ask_ms)),
        "mean_ask_ms": float(np.mean(ask_ms)),
        "median_tell_ms": float(np.median(tell_ms)),
        "shares_slabs": bool(shares),
    }


def _steadytimes(
    st: Any, dim: int, arms: int, rounds: int
) -> tuple[list[float], list[float]]:
    ask_ms, tell_ms = [], []
    for _ in range(rounds):
        t0 = time.perf_counter()
        st, batch = baux.ask(st, num_arms=arms)
        ask_ms.append((time.perf_counter() - t0) * 1e3)
        yb = -np.sum((batch.points - 0.25) ** 2, axis=1) / float(dim)
        t1 = time.perf_counter()
        st, _ = baux.tell(st, batch, yb, return_mu=False)
        tell_ms.append((time.perf_counter() - t1) * 1e3)
    return ask_ms, tell_ms


def eval_steady(*, quick: bool = False, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Pre-warmed steady-state (`num_init=10`) CPU ask/tell latency and slab sharing."""
    n_list = (600,) if quick else (2000, 20000)
    rounds = 3 if quick else 8
    nsamp = 20 if quick else 100
    cases = (
        ("12d_50a", 12, 512 if quick else 2400, 50, False),
        ("12d_50a_scalex", 12, 512 if quick else 2400, 50, True),
        ("99d_100a", 99, 512 if quick else 5000, 100, False),
    )
    out: dict[str, dict[str, Any]] = {}
    for case in cases:
        for n_warm in n_list:
            out[f"{case[0]}_n{n_warm}"] = _steadyrun(case, n_warm, rounds, nsamp, seed)
    return out
