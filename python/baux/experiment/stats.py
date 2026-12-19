"""Exact paired statistics, Holm-Bonferroni correction, and rung formatting."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .reports import PlanRow
from .results import ArmSummary, PairedReport


def _meansem(xs: Sequence[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / float(n)
    if n <= 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / float(n - 1)
    return m, math.sqrt(var / float(n))


def _median(sorted_xs: Sequence[float]) -> float:
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_xs[mid])
    return 0.5 * (float(sorted_xs[mid - 1]) + float(sorted_xs[mid]))


def _iqr(sorted_xs: Sequence[float]) -> float:
    n = len(sorted_xs)
    if n < 2:
        return 0.0
    mid = n // 2
    lower = sorted_xs[:mid]
    upper = sorted_xs[mid:] if n % 2 == 0 else sorted_xs[mid + 1 :]
    return _median(upper) - _median(lower)


def flip_pval(diffs: Sequence[float]) -> float:
    """Two-sided exact sign-flip permutation p-value (exact for m <= 20)."""
    nz = [float(d) for d in diffs if abs(float(d)) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(sum(nz))
    if m <= 20:
        arr = np.asarray(nz, dtype=np.float64)
        total = 1 << m
        masks = np.arange(total, dtype=np.uint32)[:, None]
        bits = (masks >> np.arange(m, dtype=np.uint32)) & 1
        signs = np.where(bits != 0, 1.0, -1.0)
        sums = np.abs(signs @ arr)
        hits = int(np.sum(sums >= obs - 1e-12))
        return min(1.0, max(0.0, hits / float(total)))
    var_sum = sum(d * d for d in nz)
    if var_sum <= 1e-24:
        return 1.0
    z = obs / math.sqrt(var_sum)
    return min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))


def holm_adjust(p_vals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error adjustment."""
    k = len(p_vals)
    if k == 0:
        return []
    order = sorted(range(k), key=lambda i: p_vals[i])
    out = [1.0] * k
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(0.0, p_vals[idx] * float(k - rank)))
        running = max(running, adj)
        out[idx] = min(1.0, running)
    return out


def _armsummary(
    arm: tuple[str, str, bool, dict[int, list[float]]],
    is_base: bool,
    common: list[int],
    h_idx: int,
    base_losses: list[float],
) -> ArmSummary:
    cell_id, arm_id, _, traces = arm
    inits = [traces[r][0] for r in common]
    losses = [traces[r][h_idx] for r in common]
    diffs = [base_losses[i] - losses[i] for i in range(len(common))]
    wins = sum(1 for d in diffs if d > 1e-12)
    losses_cnt = sum(1 for d in diffs if d < -1e-12)
    sorted_l = sorted(losses)
    init_m, init_s = _meansem(inits)
    loss_m, loss_s = _meansem(losses)
    delta_m, delta_s = _meansem(diffs)
    return ArmSummary(
        cell_id=cell_id,
        arm_id=arm_id,
        baseline=is_base,
        n_seeds=len(common),
        init_mean=init_m,
        init_sem=init_s,
        loss_mean=loss_m,
        loss_sem=loss_s,
        loss_median=_median(sorted_l),
        loss_iqr=_iqr(sorted_l),
        best_loss=min(losses) if losses else 0.0,
        delta_mean=delta_m,
        delta_sem=delta_s,
        wins=wins,
        ties=len(diffs) - wins - losses_cnt,
        losses=losses_cnt,
        p_raw=1.0 if is_base else flip_pval(diffs),
        p_holm=1.0,
    )


def _applyholm(rows: list[ArmSummary]) -> tuple[ArmSummary, ...]:
    non_base_idx = [i for i, r in enumerate(rows) if not r.baseline]
    adjusted = holm_adjust([rows[i].p_raw for i in non_base_idx])
    p_holm_map = dict(zip(non_base_idx, adjusted, strict=True))
    return tuple(
        ArmSummary(
            cell_id=row.cell_id,
            arm_id=row.arm_id,
            baseline=row.baseline,
            n_seeds=row.n_seeds,
            init_mean=row.init_mean,
            init_sem=row.init_sem,
            loss_mean=row.loss_mean,
            loss_sem=row.loss_sem,
            loss_median=row.loss_median,
            loss_iqr=row.loss_iqr,
            best_loss=row.best_loss,
            delta_mean=row.delta_mean,
            delta_sem=row.delta_sem,
            wins=row.wins,
            ties=row.ties,
            losses=row.losses,
            p_raw=row.p_raw,
            p_holm=p_holm_map.get(i, 1.0),
        )
        for i, row in enumerate(rows)
    )


def paired_report(
    env_id: str,
    horizon: int,
    arms: Sequence[tuple[str, str, bool, dict[int, list[float]]]],
) -> PairedReport:
    """Compute paired summary and Holm-adjusted p-values at `horizon`."""
    if not arms:
        raise ValueError("empty arms list")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    rep_sets = [
        {r for r, curve in traces.items() if len(curve) >= horizon}
        for _, _, _, traces in arms
    ]
    common = sorted(set.intersection(*rep_sets)) if rep_sets else []
    h_idx = horizon - 1
    base_idx = next((i for i, a in enumerate(arms) if a[2]), 0)
    base_losses = [arms[base_idx][3][r][h_idx] for r in common]
    max_drift = max(
        (
            max(t[r][0] for _, _, _, t in arms) - min(t[r][0] for _, _, _, t in arms)
            for r in common
        ),
        default=0.0,
    )
    raw_rows = [
        _armsummary(arm, idx == base_idx, common, h_idx, base_losses)
        for idx, arm in enumerate(arms)
    ]
    return PairedReport(
        env_id=env_id,
        horizon=horizon,
        common_reps=tuple(common),
        init_drift=max_drift,
        baseline_id=arms[base_idx][0],
        arms=_applyholm(raw_rows),
    )


def active_arms(report: PairedReport) -> set[str]:
    """Return active cell IDs for the study."""
    return {a.cell_id for a in report.arms}


def format_plan(rows: Sequence[PlanRow]) -> str:
    """Render an execution-plan cache table."""
    total_reps = sum(r.reps for r in rows)
    cut = sum(r.cutoff for r in rows)
    res = sum(r.resume for r in rows)
    cold = sum(r.cold for r in rows)
    lines = [
        "\nExecution Plan:",
        f"{'Cell':<48} {'Reps':>5} {'Cutoff':>8} {'Resume':>8} {'Cold':>8}",
        "-" * 81,
    ]
    lines.extend(
        f"{r.cell_id:<48} {r.reps:>5} {r.cutoff:>8} {r.resume:>8} {r.cold:>8}"
        for r in rows
    )
    lines.append("-" * 81)
    lines.append(
        f"Total: {len(rows)} cells, {total_reps} trajectories "
        f"({cut} cutoff, {res} resume, {cold} cold)\n"
    )
    return "\n".join(lines)


def format_rung(report: PairedReport, active: set[str] | None = None) -> str:
    """Render a paired rung comparison table."""
    active_set = active if active is not None else {a.cell_id for a in report.arms}
    lines = [
        f"\n[Rung {report.horizon}] env={report.env_id} n={len(report.common_reps)} "
        f"init_drift={report.init_drift:.2e} active={len(active_set)}",
        f"{'Arm':<36} {'Loss (mean±sem)':>16} {'Δ vs Base':>12} "
        f"{'p_Holm':>9} {'W/T/L':>9}",
        "-" * 86,
    ]
    prefix = f"{report.env_id}__"
    for a in report.arms:
        slug = a.cell_id.removeprefix(prefix)
        loss_s = f"{a.loss_mean:.4f}±{a.loss_sem:.4f}"
        wtl = f"{a.wins}/{a.ties}/{a.losses}"
        lines.append(
            f"{slug:<36} {loss_s:>16} {a.delta_mean:>+12.4f} {a.p_holm:>9.4f} {wtl:>9}"
        )
    return "\n".join(lines)
