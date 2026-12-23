"""CPU performance and statistical benchmarks against upstream ENN baselines."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from typing import Any

import baux
import click
import numpy as np

from evals.python.cpu_probes import (
    DRAW_FLAGS,
    LOO_FLAGS,
    RANGES_12D,
    build_enn,
    eval_fork,
    eval_sphere,
    eval_steady,
    eval_stream,
    loglik,
    make_ranges,
    make_sparse,
    rmse,
    rss_mib,
)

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


def _tlunararms(cands: int, samps: int, wdir: str) -> list[tuple[str, Any]]:
    raasp = baux.raasp(20, num_candidates=cands)
    return [
        (
            "turbo-enn-fit-ucb",
            baux.chain(raasp, baux.enn(k=10, num_samples=samps), baux.ucb(1.0)),
        ),
        (
            "turbo-enn-p",
            baux.chain(raasp, baux.enn(k=10, num_samples=None), baux.pareto()),
        ),
        (
            "turbo-enn-disk",
            baux.chain(
                raasp,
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
                raasp,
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
        ("turbo-zero", baux.chain(raasp, baux.zero())),
    ]


def _tlunararm(
    name: str, pipe: Any, bounds: np.ndarray, rounds: int, seed: int
) -> dict[str, float]:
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
    return {
        "mean_ask_ms": float(np.mean(ask_ms)),
        "median_ask_ms": float(np.median(ask_ms)),
        "mean_tell_ms": float(np.mean(tell_ms)),
        "upstream_ask_ms": UPSTREAM_PUBLISHED["tlunar_50arm_ask_ms"][name],
        "best_y": best,
    }


def eval_tlunar(*, quick: bool = False, seed: int = 0) -> dict[str, dict[str, float]]:
    """12D x 50-arm x 30-round TuRBO proposal and tell latency (`tlunar` shape)."""
    rounds = 6 if quick else 30
    cands = 600 if quick else 2400
    samps = 20 if quick else 100
    bounds = np.tile([-1.0, 1.0], (12, 1))
    with tempfile.TemporaryDirectory(prefix="baux_tlunar_cpu_") as wdir:
        return {
            name: _tlunararm(name, pipe, bounds, rounds, seed)
            for name, pipe in _tlunararms(cands, samps, wdir)
        }


def _noisyackley(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    d = x.shape[1]
    s1 = np.sum(x * x, axis=1) / d
    s2 = np.sum(np.cos(2.0 * np.pi * x), axis=1) / d
    val = -20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + math.e
    return -val + 0.1 * rng.standard_normal(x.shape[0])


def _ackleypool(
    cand_tf: Any, bounds: np.ndarray, rounds: int, quick: bool, seed: int
) -> dict[str, float]:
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
        y = _noisyackley(batch.points, rng)
        if r == 0:
            y0 = float(np.max(y))
        best = max(best, float(np.max(y)))
        t1 = time.perf_counter()
        st, _ = baux.tell(st, batch, y, y_var=np.full(100, 0.01), return_mu=False)
        tell_ms.append((time.perf_counter() - t1) * 1e3)
    return {
        "mean_ask_ms": float(np.mean(ask_ms)),
        "mean_tell_ms": float(np.mean(tell_ms)),
        "init_best": float(y0 if y0 is not None else best),
        "final_best": best,
        "peak_rss_mib": rss_mib(),
    }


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
    return {label: _ackleypool(tf, bounds, rounds, quick, seed) for label, tf in pools}


def ackley_obj(x: np.ndarray) -> np.ndarray:
    """Maximized shifted Ackley objective (`y* = 0.0` at `x = 0.35`)."""
    z = x - 0.35
    d = float(z.shape[1])
    s1 = np.sum(z * z, axis=1) / d
    s2 = np.sum(np.cos(2.0 * np.pi * z), axis=1) / d
    val = -20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + math.e
    return -val


def rastrigin_obj(x: np.ndarray) -> np.ndarray:
    """Maximized shifted Rastrigin objective (`y* = 0.0` at `x = -0.25`)."""
    z = x + 0.25
    val = 10.0 * float(z.shape[1]) + np.sum(
        z * z - 10.0 * np.cos(2.0 * np.pi * z), axis=1
    )
    return -val


def aniso_obj(x: np.ndarray) -> np.ndarray:
    """16D unequal-domain multimodal objective (`10^4x` coordinate range spread)."""
    scales = 10.0 ** np.linspace(-2.0, 2.0, x.shape[1])
    u = x / scales - 0.2
    valley = np.sum(
        u[:, :4] ** 2 + 0.5 * (1.0 - np.cos(2.0 * np.pi * u[:, :4])), axis=1
    )
    nuis = 0.02 * np.sum(u[:, 4:] ** 2, axis=1)
    return -(valley + nuis)


def _regretpipes(
    dim: int, cfg: tuple[int, int, int, int, int]
) -> tuple[tuple[str, Any], ...]:
    n_init, cands, nsamp, nfant, nbatch = cfg
    k = min(8, n_init - 1)
    raasp = baux.raasp(min(12, dim), num_candidates=cands)
    ucb_pipe = baux.chain(
        baux.lhd(n_init), raasp, baux.enn(k=k, num_samples=nsamp), baux.ucb(1.0)
    )
    look_tf = baux.lookahead(1.0, num_fantasies=nfant, num_batches=nbatch)
    look_pipe = baux.chain(
        baux.lhd(n_init), raasp, baux.enn(k=k, num_samples=nsamp), look_tf
    )
    port_pipe = baux.portfolio(
        ucb_pipe,
        baux.chain(
            baux.lhd(n_init),
            raasp,
            baux.enn(k=k, num_samples=nsamp, scale_x=True),
            look_tf,
        ),
        baux.chain(
            baux.lhd(n_init),
            baux.sobol(cands, num_pert=min(8, dim)),
            baux.enn(k=k, num_samples=nsamp, geometry="conformal"),
            baux.ucb(0.5),
        ),
        exploration=0.8,
        share_data=True,
    )
    return (("ucb", ucb_pipe), ("lookahead", look_pipe), ("portfolio", port_pipe))


def _regretarm(
    bounds: np.ndarray, fn: Any, spec: Any, run_cfg: tuple[int, int, int, int, int]
) -> dict[str, Any]:
    n_seeds, steps, n_init, q, seed = run_cfg
    regrets, step_ms = [], []
    for s in range(n_seeds):
        st: Any = baux.init(bounds, spec, seed=seed + 100 * s, device="cpu")
        st, batch0 = baux.ask(st, num_arms=n_init)
        y0 = fn(batch0.points)
        st, _ = baux.tell(st, batch0, y0, return_mu=False)
        for _ in range(steps):
            t0 = time.perf_counter()
            st, _ = baux.step(st, fn, num_arms=q)
            step_ms.append((time.perf_counter() - t0) * 1e3)
        best = float(st.best_y) if st.best_y is not None else float(np.max(y0))
        regrets.append(max(0.0, -best))
    q25, q75 = np.percentile(regrets, [25.0, 75.0])
    return {
        "budget": n_init + steps * q,
        "seeds": n_seeds,
        "mean_regret": float(np.mean(regrets)),
        "median_regret": float(np.median(regrets)),
        "iqr_regret": float(q75 - q25),
        "mean_step_ms": float(np.mean(step_ms)),
    }


def eval_regret(*, quick: bool = False, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Multi-seed fixed-budget regret comparing `ucb`, `lookahead`, and `portfolio`."""
    pipe_cfg = (8, 192, 16, 4, 5) if quick else (8, 512, 32, 6, 8)
    run_cfg = (3 if quick else 12, 10 if quick else 28, 8, 4, seed)
    scales_16 = 10.0 ** np.linspace(-2.0, 2.0, 16)
    tasks: tuple[tuple[str, np.ndarray, Any], ...] = (
        ("ackley_8d", np.tile([-4.0, 4.0], (8, 1)), ackley_obj),
        ("rastrigin_6d", np.tile([-3.0, 3.0], (6, 1)), rastrigin_obj),
        ("aniso_16d", np.column_stack([-2.0 * scales_16, 2.0 * scales_16]), aniso_obj),
    )
    return {
        tname: {
            mname: _regretarm(bounds, fn, spec, run_cfg)
            for mname, spec in _regretpipes(int(bounds.shape[0]), pipe_cfg)
        }
        for tname, bounds, fn in tasks
    }


def run_cpu(*, quick: bool = False, seed: int = 0) -> dict[str, Any]:
    """Run all functional CPU evaluation suites."""
    return {
        "tlunar_50arm": eval_tlunar(quick=quick, seed=seed),
        "ackley_99d": eval_ackley(quick=quick, seed=seed),
        "fork_50d": eval_fork(quick=quick, seed=seed),
        "steady_cpu": eval_steady(quick=quick, seed=seed),
        "regret_bo": eval_regret(quick=quick, seed=seed),
        "sphere_100d": eval_sphere(quick=quick, seed=seed),
        "stream_12d": eval_stream(quick=quick, seed=seed),
    }


def _fmtperf(results: dict[str, Any]) -> list[str]:
    lines = [
        "=== BAUX Functional CPU vs. Upstream Published Baselines ===",
        "",
        "1) 12D x 50-arm x 30-round TuRBO Proposal Latency (tlunar:fn)",
    ]
    for name, row in results["tlunar_50arm"].items():
        speedup = row["upstream_ask_ms"] / max(row["mean_ask_ms"], 1e-9)
        lines.append(
            f"  {name:18s} | ask={row['mean_ask_ms']:6.2f} ms "
            f"(upstream {row['upstream_ask_ms']:5.1f} ms, {speedup:5.1f}x) "
            f"| tell={row['mean_tell_ms']:5.2f} ms | best={row['best_y']:+.4f}"
        )
    lines.append("\n2) 99D x 100-arm Noisy Ackley (DelayedPool)")
    for name, row in results["ackley_99d"].items():
        lines.append(
            f"  {name:18s} | ask={row['mean_ask_ms']:6.2f} ms "
            f"| tell={row['mean_tell_ms']:5.2f} ms "
            f"| best: {row['init_best']:+.2f} -> {row['final_best']:+.2f} "
            f"| rss={row['peak_rss_mib']:.1f} MiB"
        )
    fk = results["fork_50d"]
    lines.append(
        "\n3) FBIP ImLog Warm State + Fork/pmap (50D): "
        f"warm_tell={fk['warm_tell_ms']:.2f} ms "
        f"| fork={fk['fork_us']:.2f} us (+{fk['fork_rss_delta_mib']:.2f} MiB) "
        f"| pmap={fk['pmap_ms']:.2f} ms (unique={fk['unique_branch_ratio']:.2f})"
    )
    lines.append(
        "\n4) Pre-Warmed Steady-State CPU Latency & Slab Sharing (num_init=10)"
    )
    for name, row in results["steady_cpu"].items():
        lines.append(
            f"  {name:24s} | ask_med={row['median_ask_ms']:6.2f} ms "
            f"(mean={row['mean_ask_ms']:6.2f} ms) "
            f"| tell_med={row['median_tell_ms']:5.2f} ms "
            f"| shares_slabs={int(row['shares_slabs'])}"
        )
    return lines


def format_report(results: dict[str, Any]) -> str:
    """Format a compact human-readable comparison table."""
    lines = _fmtperf(results)
    lines.append(
        "\n5) Multi-Seed Fixed-Budget Simple Regret (ucb vs. lookahead vs. portfolio)"
    )
    for tname, mrows in results["regret_bo"].items():
        lines.append(f"  [{tname}]")
        for mname, r in mrows.items():
            lines.append(
                f"    {mname:12s} | T={r['budget']:3d} seeds={r['seeds']:2d} "
                f"| med_regret={r['median_regret']:8.4f} "
                f"(mean={r['mean_regret']:8.4f}, iqr={r['iqr_regret']:7.4f}) "
                f"| step={r['mean_step_ms']:5.2f} ms"
            )
    sp = results["sphere_100d"]
    lines.append(
        "\n6) 100D Shifted Sphere + WLS Affine: "
        f"raw_nRMSE={sp['raw_nrmse']:.4f} -> wls_nRMSE={sp['wls_nrmse']:.4f} "
        f"| loglik={sp['raw_loglik']:+.4f} -> {sp['wls_loglik']:+.4f} "
        f"(fit={sp['fit_ms']:.1f} ms, cal={sp['calibrate_ms']:.1f} ms)"
    )
    lines.append("\n7) 12D Streaming Prediction & Scaling")
    for tag, models in results["stream_12d"].items():
        lines.append(f"  [{tag}]")
        for mname, checkpoints in models.items():
            last = checkpoints[-1]
            lines.append(
                f"    {mname:16s} N={last['n']:6d} "
                f"| loglik={last['loglik']:+.4f} nRMSE={last['nrmse']:.4f} "
                f"| add={last['add_us_per_row']:6.2f} us/row "
                f"fit={last['fit_ms']:6.2f} ms "
                f"query={last['query_ms_per_pt']:.4f} ms/pt "
                f"mem={last['bytes_per_row']:5.1f} B/row "
                f"learned={int(last['learned_metric'])}"
            )
    return "\n".join(lines)


def _runcli(**opts: object) -> None:
    """CLI entrypoint for functional CPU evaluations."""
    seed_raw = opts["seed"]
    seed = int(seed_raw) if isinstance(seed_raw, int) else 0
    res = run_cpu(quick=bool(opts["quick"]), seed=seed)
    if opts["as_json"]:
        click.echo(json.dumps(res, indent=2))
    else:
        click.echo(format_report(res))


main = click.Command(
    name="main",
    help=__doc__,
    params=[
        click.Option(["--quick"], is_flag=True, help="Run fast CI/smoke sizes"),
        click.Option(["--seed"], type=int, default=0, help="Base RNG seed"),
        click.Option(["--json", "as_json"], is_flag=True, help="Emit JSON report"),
    ],
    callback=_runcli,
)


__all__ = [
    "DRAW_FLAGS",
    "LOO_FLAGS",
    "RANGES_12D",
    "UPSTREAM_PUBLISHED",
    "ackley_obj",
    "aniso_obj",
    "build_enn",
    "eval_ackley",
    "eval_fork",
    "eval_regret",
    "eval_sphere",
    "eval_steady",
    "eval_stream",
    "eval_tlunar",
    "format_report",
    "loglik",
    "main",
    "make_ranges",
    "make_sparse",
    "rastrigin_obj",
    "rmse",
    "rss_mib",
    "run_cpu",
]

if __name__ == "__main__":
    main()
