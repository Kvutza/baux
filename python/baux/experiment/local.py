"""In-process cached study execution for Python callable tasks (`baux.task.fn`)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from .. import functional as func
from .._trust import TurboTrustRegion
from ..config.optimizer import OptimizerConfig
from ..enn.surrogate_config import ENNSurrogate
from ..state import OptimizerState, freeze, thaw
from . import local_cache as cache
from .models import _StudyBase
from .recipe import Arm, TaskSpec
from .reports import PlanRow
from .results import PairedReport, RunResult
from .stats import format_plan, format_rung, paired_report
from .tasks import PythonTask

if TYPE_CHECKING:
    import sqlite3


@dataclass(frozen=True)
class LocalOpts:
    """Execution flags for in-process Python study runs."""

    plan_only: bool = False
    plot: bool = False
    quiet: bool = False
    record_hook: Callable[[Path, bool], tuple[str, ...]] | None = None


def _pytask(task: TaskSpec) -> PythonTask:
    if not isinstance(task.payload, PythonTask):
        raise TypeError(f"expected PythonTask, got {type(task.payload)!r}")
    return task.payload


def _effectivecfg(arm: Arm) -> OptimizerConfig:
    cfg = arm.opt.config
    mf = arm.opt.manifold
    if mf is None:
        return cfg
    sur = cfg.surrogate
    if isinstance(sur, ENNSurrogate):
        cur_ml = str(getattr(sur.metric_learning, "value", sur.metric_learning)).lower()
        ml: Literal["auto"] | object = (
            "auto" if (cur_ml == "none" and mf.metric_learning) else sur.metric_learning
        )
        sur = replace(
            sur,
            scale_x=sur.scale_x or mf.scale_x,
            metric_learning="auto" if ml == "auto" else sur.metric_learning,
            stiefel_rank=mf.stiefel_rank or sur.stiefel_rank,
            calibrate_alpha=mf.calibrate_alpha or sur.calibrate_alpha,
        )
        cfg = replace(cfg, surrogate=sur)
    tr = cfg.trust_region
    if mf.noise_aware and isinstance(tr, TurboTrustRegion):
        cfg = replace(cfg, trust_region=replace(tr, noise_aware=True))
    return cfg


def _rungs(configured: tuple[int, ...], target: int) -> list[int]:
    vals = [r for r in configured if 0 < r < target]
    vals.append(target)
    return sorted(set(vals))


def _evalraw(pt: PythonTask, points: np.ndarray) -> np.ndarray:
    raw_arr = np.asarray(pt.fn(points), dtype=np.float64)
    n_pts = int(points.shape[0])
    if raw_arr.ndim == 2 and raw_arr.shape == (n_pts, 1):
        raw = raw_arr.ravel()
    elif raw_arr.ndim == 1 and raw_arr.shape == (n_pts,):
        raw = raw_arr
    elif n_pts == 1 and raw_arr.ndim == 0:
        raw = raw_arr.reshape(1)
    else:
        raise ValueError(
            f"task {pt.name!r} objective returned shape {raw_arr.shape}, "
            f"expected ({n_pts},)"
        )
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"task {pt.name!r} objective returned non-finite values")
    return raw


def _resumestate(
    pt: PythonTask,
    arm: Arm,
    seed: int,
    device: str,
    cached: tuple[cache.SeedMeta, bytes | None] | None,
) -> tuple[OptimizerState, cache.SeedMeta]:
    dev = "cpu" if device == "auto" else device
    st = func.init(pt.bounds, _effectivecfg(arm), seed=seed, device=dev)
    can_resume = (
        cached is not None
        and cached[1] is not None
        and len(cached[0].losses) > 0
        and isinstance(st, OptimizerState)
    )
    if can_resume:
        assert cached is not None and cached[1] is not None
        prev = cached[0]
        return thaw(st, cached[1]), cache.SeedMeta(
            prev.seed, prev.init_loss, prev.accepts, prev.elapsed_s, list(prev.losses)
        )
    return st, cache.SeedMeta(seed, 0.0, 0, 0.0, [])


def _tryfreeze(st: OptimizerState) -> bytes | None:
    try:
        return freeze(st)
    except (RuntimeError, ValueError, TypeError):
        return None


def _runsteps(
    pt: PythonTask, st: OptimizerState, meta: cache.SeedMeta, target: int
) -> tuple[OptimizerState, cache.SeedMeta]:
    losses = meta.losses
    best_loss = losses[-1] if losses else float("inf")
    init_loss, accepts = meta.init_loss, meta.accepts
    t0 = time.perf_counter()
    for _ in range(len(losses), target):
        st, batch = func.ask(st, num_arms=pt.num_arms)
        raw = _evalraw(pt, batch.points)
        y_opt = raw if pt.maximize else -raw
        step_loss = float(np.min(-y_opt))
        if not losses:
            init_loss = step_loss
        if step_loss < best_loss:
            best_loss = step_loss
            accepts += 1
        st, _ = func.tell(st, batch, y_opt, return_mu=False)
        losses.append(best_loss)
    elapsed = meta.elapsed_s + (time.perf_counter() - t0)
    return st, cache.SeedMeta(meta.seed, init_loss, accepts, elapsed, losses)


def _advance(
    conn: sqlite3.Connection | None,
    task: TaskSpec,
    arm: Arm,
    rep: int,
    target: int,
    spec: _StudyBase,
) -> cache.SeedMeta:
    pt = _pytask(task)
    key = cache.traj_key(pt, arm, _effectivecfg(arm), rep, spec.device, spec.seed)
    cached = cache.load_traj(conn, key)
    if cached is not None and len(cached[0].losses) >= target:
        m = cached[0]
        return cache.SeedMeta(
            m.seed, m.init_loss, m.accepts, m.elapsed_s, m.losses[:target]
        )

    seed = cache.rep_seed(pt.name, rep, spec.seed)
    st, init_meta = _resumestate(pt, arm, seed, spec.device, cached)
    st, meta = _runsteps(pt, st, init_meta, target)
    cache.save_traj(
        conn, cache.TrajKey(key, pt.name, arm.name, rep), meta, _tryfreeze(st)
    )
    return meta


def _planrow(
    conn: sqlite3.Connection | None,
    spec: _StudyBase,
    t: TaskSpec,
    a: Arm,
    prefix: str,
) -> PlanRow:
    pt = _pytask(t)
    eff_cfg = _effectivecfg(a)
    cut = res = cold = 0
    for rep in range(spec.reps):
        hit = cache.load_traj(
            conn, cache.traj_key(pt, a, eff_cfg, rep, spec.device, spec.seed)
        )
        if hit is not None and len(hit[0].losses) >= spec.rounds:
            cut += 1
        elif hit is not None and len(hit[0].losses) > 0 and hit[1] is not None:
            res += 1
        else:
            cold += 1
    return PlanRow(f"{prefix}{a.name}", spec.reps, cut, res, cold)


def _runplan(
    conn: sqlite3.Connection | None,
    spec: _StudyBase,
    frozen: dict[str, object],
    quiet: bool,
) -> RunResult:
    multi_env = len({t.name for t in spec.tasks}) > 1
    rows = [
        _planrow(conn, spec, t, a, f"{t.name}__" if multi_env else "")
        for t in spec.tasks
        for a in spec.arms
    ]
    if not quiet:
        print(format_plan(rows))
    return RunResult(kind="plan", plan=tuple(rows), frozen=frozen)


def _runtask(
    conn: sqlite3.Connection | None,
    spec: _StudyBase,
    task: TaskSpec,
    rungs: list[int],
    prefix: str,
    quiet: bool,
) -> tuple[PairedReport | None, list[tuple[str, Arm, dict[int, cache.SeedMeta]]]]:
    active = {f"{prefix}{a.name}" for a in spec.arms}
    last_report: PairedReport | None = None
    last_metas: list[tuple[str, Arm, dict[int, cache.SeedMeta]]] = []
    for rung in rungs:
        arm_curves: list[tuple[str, str, bool, dict[int, list[float]]]] = []
        rung_metas: list[tuple[str, Arm, dict[int, cache.SeedMeta]]] = []
        for a in spec.arms:
            cid = f"{prefix}{a.name}"
            metas = {
                rep: _advance(conn, task, a, rep, rung, spec)
                for rep in range(spec.reps)
            }
            arm_curves.append(
                (cid, a.name, a.baseline, {r: m.losses for r, m in metas.items()})
            )
            rung_metas.append((cid, a, metas))
        last_report = paired_report(task.name, rung, arm_curves)
        if not quiet:
            print(format_rung(last_report, active))
        last_metas = rung_metas
    return last_report, last_metas


def _execstudy(
    conn: sqlite3.Connection | None,
    spec: _StudyBase,
    root: Path,
    frozen: dict[str, object],
    opts: LocalOpts,
) -> RunResult:
    if opts.plan_only:
        return _runplan(conn, spec, frozen, opts.quiet)
    multi_env = len({t.name for t in spec.tasks}) > 1
    rungs = _rungs(spec.rungs, spec.rounds)
    reports: list[PairedReport] = []
    run_dirs: list[str] = []
    plots_out: list[str] = []
    for t in spec.tasks:
        prefix = f"{t.name}__" if multi_env else ""
        last_report, last_metas = _runtask(conn, spec, t, rungs, prefix, opts.quiet)
        if last_report is None:
            continue
        reports.append(last_report)
        run_dir = cache.write_run(root, t.name, frozen, last_report, last_metas)
        run_dirs.append(str(run_dir))
        emitted = opts.record_hook(run_dir, opts.plot) if opts.record_hook else ()
        if opts.plot and not emitted:
            emitted = (cache.write_svg(run_dir, t.name, last_metas),)
        plots_out.extend(emitted)
    return RunResult(
        kind="study",
        reports=tuple(reports),
        run_dirs=tuple(run_dirs),
        plots=tuple(plots_out),
        frozen=frozen,
    )


def run_local(
    spec: _StudyBase,
    *,
    root: Path,
    frozen: dict[str, object],
    opts: LocalOpts = LocalOpts(),
) -> RunResult:
    """Execute or plan a Python-callable study with caching and paired stats."""
    conn = cache.open_cache(root / ".cache" / "baux" / "py_study")
    try:
        return _execstudy(conn, spec, root, frozen, opts)
    finally:
        if conn is not None:
            conn.close()
