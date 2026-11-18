"""Functional CPU performance & statistical benchmarks against published upstream ENN baselines."""

from __future__ import annotations

import argparse
import json
import math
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

UPSTREAM_PUBLISHED = {
    "tlunar_50arm_ask_ms": {
        "turbo-enn-fit-ucb": 14.0,
        "turbo-enn-p": 11.0,
        "turbo-enn-disk": 12.0,
        "turbo-enn-auto": 20.0,
        "turbo-zero": 4.0,
    },
    "stream_12d_1m": {
        "flat_add_us": 0.3,
        "bpann_add_us": 1.4,
        "bpann_auto_add_us": 2.0,
        "bpann_auto_irrel_query_ms": 0.012,
        "bpann_auto_irrel_nrmse": 0.1041,
        "bpann_auto_ranges_nrmse": 0.1972,
    },
    "sphere_100d_10k": {
        "raw_nrmse": 1.0055,
        "affine_holdout_nrmse": 0.8568,
    },
}


def loglik(y: np.ndarray, mu: np.ndarray, se: np.ndarray) -> float:
    """Mean Gaussian predictive log-likelihood (larger is better)."""
    yv = np.asarray(y, dtype=float).ravel()
    mv = np.asarray(mu, dtype=float).ravel()
    sv = np.maximum(np.asarray(se, dtype=float).ravel(), 1e-12)
    var = sv * sv
    return float(-0.5 * np.mean(((yv - mv) ** 2) / var + np.log(2.0 * np.pi * var)))


def rmse(y: np.ndarray, mu: np.ndarray) -> float:
    """Root-mean-square error between targets and predicted means."""
    return float(
        np.sqrt(
            np.mean(
                (
                    np.asarray(mu, dtype=float).ravel()
                    - np.asarray(y, dtype=float).ravel()
                )
                ** 2
            )
        )
    )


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


def eval_stream(*, quick: bool = False, seed: int = 0) -> dict[str, Any]:
    """12D streaming prediction, COW append, fit, and query scaling."""
    n_grid = (200, 1000) if quick else (1000, 10000, 100000)
    batch_sz = 100 if quick else 500
    n_test = 200 if quick else 1000
    fit_cands = 30 if quick else 100
    fit_samps = 20 if quick else 100
    out: dict[str, Any] = {}
    for tag, fn in (
        ("irrelevant_12d", make_sparse),
        ("different_ranges_12d", make_ranges),
    ):
        stream_res: dict[str, list[dict[str, Any]]] = {}
        for name in ("flat", "flat_scale_x", "bpann_disk", "bpann_disk_auto"):
            rng = np.random.default_rng(seed)
            x_all, y_all = fn(max(n_grid), rng)
            x_test, y_test = fn(n_test, rng)
            y_std = float(np.std(y_test))
            rows: list[dict[str, Any]] = []
            with tempfile.TemporaryDirectory(prefix="baux_eval_cpu_") as wdir:
                state: baux.ENNState | None = None
                lo = 0
                for hi in n_grid:
                    t0 = time.perf_counter()
                    for s in range(lo, hi, batch_sz):
                        e = min(hi, s + batch_sz)
                        if state is None:
                            state = build_enn(name, x_all[s:e], y_all[s:e], wdir)
                        else:
                            state = baux.append(state, x_all[s:e], y_all[s:e])
                    assert state is not None
                    state = baux.ensure_sync(state)
                    t1 = time.perf_counter()
                    params = baux.fit(
                        state,
                        k=10,
                        num_candidates=fit_cands,
                        num_samples=fit_samps,
                        seed=seed + 1,
                    )
                    t2 = time.perf_counter()
                    post = baux.posterior(state, x_test, params, flags=DRAW_FLAGS)
                    t3 = time.perf_counter()
                    m = state.metric
                    rows.append(
                        {
                            "n": hi,
                            "loglik": loglik(y_test, post.mu, post.se),
                            "nrmse": rmse(y_test, post.mu) / y_std,
                            "add_us_per_row": (t1 - t0) * 1e6 / float(hi - lo),
                            "fit_ms": (t2 - t1) * 1e3,
                            "query_ms_per_pt": (t3 - t2) * 1e3 / float(n_test),
                            "bytes_per_row": state.memory_bytes() / float(hi),
                            "learned_metric": bool(m.uses_learned_metric)
                            if m is not None
                            else False,
                        }
                    )
                    lo = hi
            stream_res[name] = rows
        out[tag] = stream_res
    return out


def eval_sphere(*, quick: bool = False, seed: int = 0) -> dict[str, float]:
    """100D shifted sphere + fixed-sample LOO WLS affine calibration."""
    n_train = 1000 if quick else 10000
    n_test = 200 if quick else 1000
    rng = np.random.default_rng(seed)
    center = rng.uniform(-0.3, 0.3, size=(1, 100))
    x_tr = rng.uniform(-1.0, 1.0, size=(n_train, 100))
    y_raw = -np.sum((x_tr - center) ** 2, axis=1, keepdims=True)
    y_mean, y_sd = float(np.mean(y_raw)), float(np.std(y_raw))
    y_tr = (y_raw - y_mean) / y_sd
    x_te = rng.uniform(-1.0, 1.0, size=(n_test, 100))
    y_te = (-np.sum((x_te - center) ** 2, axis=1, keepdims=True) - y_mean) / y_sd
    te_sd = float(np.std(y_te))

    t0 = time.perf_counter()
    st = baux.enn_init(x_tr, y_tr, index="flat")
    params = baux.fit(
        st, k=10, num_candidates=30, num_samples=30 if quick else 100, seed=seed + 1
    )
    fit_ms = (time.perf_counter() - t0) * 1e3
    raw = baux.posterior(st, x_te, params, flags=DRAW_FLAGS)

    t1 = time.perf_counter()
    cal_idx = rng.choice(n_train, size=min(200, n_train), replace=False)
    loo = baux.posterior(st, x_tr[cal_idx], params, flags=LOO_FLAGS)
    aff = baux.Affine.fit_wls(loo.mu, y_tr[cal_idx], loo.se)
    st_cal = baux.calibrate(st, aff)
    cal_ms = (time.perf_counter() - t1) * 1e3
    cal = baux.posterior(st_cal, x_te, params, flags=DRAW_FLAGS)

    return {
        "raw_nrmse": rmse(y_te, raw.mu) / te_sd,
        "wls_nrmse": rmse(y_te, cal.mu) / te_sd,
        "raw_loglik": loglik(y_te, raw.mu, raw.se),
        "wls_loglik": loglik(y_te, cal.mu, cal.se),
        "fit_ms": fit_ms,
        "calibrate_ms": cal_ms,
    }


def eval_tlunar(*, quick: bool = False, seed: int = 0) -> dict[str, dict[str, float]]:
    """12D x 50-arm x 30-round functional TuRBO proposal & tell latency (`tlunar` shape)."""
    rounds = 6 if quick else 30
    cands = 600 if quick else 2400
    samps = 20 if quick else 100
    bounds = np.tile([-1.0, 1.0], (12, 1))
    out: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory(prefix="baux_tlunar_cpu_") as wdir:
        arms = (
            (
                "turbo-enn-fit-ucb",
                baux.chain(
                    baux.raasp(20, num_candidates=cands),
                    baux.enn(k=10, num_samples=samps),
                    baux.ucb(1.0),
                ),
            ),
            (
                "turbo-enn-p",
                baux.chain(
                    baux.raasp(20, num_candidates=cands),
                    baux.enn(k=10, num_samples=None),
                    baux.pareto(),
                ),
            ),
            (
                "turbo-enn-disk",
                baux.chain(
                    baux.raasp(20, num_candidates=cands),
                    baux.enn(
                        k=10,
                        num_samples=None,
                        index="bpann_disk",
                        storage="disk",
                        work_dir=os.path.join(wdir, "disk"),
                    ),
                    baux.pareto(),
                ),
            ),
            (
                "turbo-enn-auto",
                baux.chain(
                    baux.raasp(20, num_candidates=cands),
                    baux.enn(
                        k=10,
                        num_samples=None,
                        index="bpann_disk",
                        storage="disk",
                        work_dir=os.path.join(wdir, "auto"),
                        metric_learning="auto",
                    ),
                    baux.pareto(),
                ),
            ),
            (
                "turbo-zero",
                baux.chain(baux.raasp(20, num_candidates=cands), baux.zero()),
            ),
        )
        for name, pipe in arms:
            st = baux.init(bounds, pipe, seed=seed, device="cpu")
            ask_ms, tell_ms = [], []
            best = -math.inf
            for _ in range(rounds):
                t0 = time.perf_counter()
                st, batch = baux.ask(st, num_arms=50)
                ask_ms.append((time.perf_counter() - t0) * 1e3)
                y = -np.sum((batch.points - 0.25) ** 2, axis=1)
                best = max(best, float(np.max(y)))
                t1 = time.perf_counter()
                st, _ = baux.tell(st, batch, y, return_mu=False)
                tell_ms.append((time.perf_counter() - t1) * 1e3)
            out[name] = {
                "mean_ask_ms": float(np.mean(ask_ms)),
                "median_ask_ms": float(np.median(ask_ms)),
                "mean_tell_ms": float(np.mean(tell_ms)),
                "upstream_ask_ms": UPSTREAM_PUBLISHED["tlunar_50arm_ask_ms"][name],
                "best_y": best,
            }
    return out


def eval_ackley(*, quick: bool = False, seed: int = 0) -> dict[str, dict[str, float]]:
    """99D x 100-arm noisy Ackley across large `DelayedPool` candidate budgets."""
    rounds = 5 if quick else 30
    pools = (
        (
            ("uniform_1k", baux.uniform_pert(1000)),
            ("raasp_4k", baux.raasp(20, num_candidates=4096)),
        )
        if quick
        else (
            ("uniform_1k", baux.uniform_pert(1000)),
            ("raasp_5k", baux.raasp(20, num_candidates=5000)),
            ("raasp_16k", baux.raasp(20, num_candidates=16384)),
        )
    )
    bounds = np.tile([-32.768, 32.768], (99, 1))
    out: dict[str, dict[str, float]] = {}
    for label, cand_tf in pools:
        rng = np.random.default_rng(seed)
        pipe = baux.chain(
            cand_tf, baux.enn(k=10, num_samples=20 if quick else 100), baux.ucb(1.0)
        )
        st = baux.init(bounds, pipe, seed=seed, device="cpu")
        ask_ms, tell_ms = [], []
        y0, best = None, -math.inf
        for r in range(rounds):
            t0 = time.perf_counter()
            st, batch = baux.ask(st, num_arms=100)
            ask_ms.append((time.perf_counter() - t0) * 1e3)
            x = batch.points
            d = x.shape[1]
            s1 = np.sum(x * x, axis=1) / d
            s2 = np.sum(np.cos(2.0 * np.pi * x), axis=1) / d
            val = -20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + math.e
            y = -val + 0.1 * rng.standard_normal(x.shape[0])
            if r == 0:
                y0 = float(np.max(y))
            best = max(best, float(np.max(y)))
            t1 = time.perf_counter()
            st, _ = baux.tell(st, batch, y, y_var=np.full(100, 0.01), return_mu=False)
            tell_ms.append((time.perf_counter() - t1) * 1e3)
        out[label] = {
            "mean_ask_ms": float(np.mean(ask_ms)),
            "mean_tell_ms": float(np.mean(tell_ms)),
            "init_best": float(y0 if y0 is not None else best),
            "final_best": best,
            "peak_rss_mib": rss_mib(),
        }
    return out


def eval_fork(*, quick: bool = False, seed: int = 0) -> dict[str, float]:
    """FBIP `ImLog` O(1) branching (`fork` + `pmap`) on a warm 50D state."""
    n_warm = 1000 if quick else 10000
    n_forks = 64 if quick else 256
    branches = 4 if quick else 16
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
    tell_warm_ms = (time.perf_counter() - t0) * 1e3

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
    pmap_ms = (time.perf_counter() - t2) * 1e3
    return {
        "warm_tell_ms": tell_warm_ms,
        "fork_us": fork_us,
        "fork_rss_delta_mib": max(0.0, rss1 - rss0),
        "pmap_ms": pmap_ms,
        "unique_branch_ratio": len(set(digests)) / float(branches),
    }


def run_cpu(*, quick: bool = False, seed: int = 0) -> dict[str, Any]:
    """Run all 5 functional CPU evaluation suites."""
    return {
        "tlunar_50arm": eval_tlunar(quick=quick, seed=seed),
        "ackley_99d": eval_ackley(quick=quick, seed=seed),
        "fork_50d": eval_fork(quick=quick, seed=seed),
        "sphere_100d": eval_sphere(quick=quick, seed=seed),
        "stream_12d": eval_stream(quick=quick, seed=seed),
    }


def format_report(results: dict[str, Any]) -> str:
    """Format a compact human-readable comparison table."""
    lines = ["=== BAUX Functional CPU vs. Upstream Published Baselines ===", ""]
    lines.append("1) 12D x 50-arm x 30-round TuRBO Proposal Latency (tlunar:fn)")
    for name, row in results["tlunar_50arm"].items():
        speedup = row["upstream_ask_ms"] / max(row["mean_ask_ms"], 1e-9)
        lines.append(
            f"  {name:18s} | ask={row['mean_ask_ms']:6.2f} ms (upstream {row['upstream_ask_ms']:5.1f} ms, {speedup:5.1f}x) "
            f"| tell={row['mean_tell_ms']:5.2f} ms | best={row['best_y']:+.4f}"
        )
    lines.append("\n2) 99D x 100-arm Noisy Ackley (DelayedPool)")
    for name, row in results["ackley_99d"].items():
        lines.append(
            f"  {name:18s} | ask={row['mean_ask_ms']:6.2f} ms | tell={row['mean_tell_ms']:5.2f} ms "
            f"| best: {row['init_best']:+.2f} -> {row['final_best']:+.2f} | rss={row['peak_rss_mib']:.1f} MiB"
        )
    fk = results["fork_50d"]
    lines.append(
        f"\n3) FBIP ImLog Warm State + Fork/pmap (50D): warm_tell={fk['warm_tell_ms']:.2f} ms "
        f"| fork={fk['fork_us']:.2f} us (+{fk['fork_rss_delta_mib']:.2f} MiB) "
        f"| pmap={fk['pmap_ms']:.2f} ms (unique={fk['unique_branch_ratio']:.2f})"
    )
    sp = results["sphere_100d"]
    lines.append(
        f"\n4) 100D Shifted Sphere + WLS Affine: raw_nRMSE={sp['raw_nrmse']:.4f} -> wls_nRMSE={sp['wls_nrmse']:.4f} "
        f"| loglik={sp['raw_loglik']:+.4f} -> {sp['wls_loglik']:+.4f} (fit={sp['fit_ms']:.1f} ms, cal={sp['calibrate_ms']:.1f} ms)"
    )
    lines.append("\n5) 12D Streaming Prediction & Scaling")
    for tag, models in results["stream_12d"].items():
        lines.append(f"  [{tag}]")
        for mname, checkpoints in models.items():
            last = checkpoints[-1]
            lines.append(
                f"    {mname:16s} N={last['n']:6d} | loglik={last['loglik']:+.4f} nRMSE={last['nrmse']:.4f} "
                f"| add={last['add_us_per_row']:6.2f} us/row fit={last['fit_ms']:6.2f} ms "
                f"query={last['query_ms_per_pt']:.4f} ms/pt mem={last['bytes_per_row']:5.1f} B/row "
                f"learned={int(last['learned_metric'])}"
            )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for functional CPU evaluations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run fast CI/smoke sizes")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args()
    res = run_cpu(quick=args.quick, seed=args.seed)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_report(res))


if __name__ == "__main__":
    main()
