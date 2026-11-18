"""Paired statistical summary and run-result record types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Required, TypedDict

from .recipe import OptInput
from .reports import PlanRow, StudyDiff
from .workloads import FlowWorkload, MatvecWorkload


class HardcamlOpts(TypedDict, total=False):
    """Keyword arguments for `baux.task.hardcaml`."""

    seeds: Required[Sequence[int]]
    budgets: Required[Sequence[int]]
    methods: Required[Sequence[str]]
    bits: Required[Sequence[int]]
    lanes: Required[Sequence[int]]
    pipelines: Required[Sequence[bool]]
    target_seeds: Required[Sequence[int]]
    inner_evaluations: Required[int]
    cycle_budget: Required[int]
    cache_capacity: int
    workers: int
    inner: Required[OptInput]
    outer: Required[OptInput]
    dimensions: Sequence[int]
    matrix: MatvecWorkload | None
    flow: FlowWorkload | None


@dataclass(frozen=True)
class ArmSummary:
    """Paired statistical summary for one arm at a rung horizon."""

    cell_id: str
    arm_id: str
    baseline: bool
    n_seeds: int
    init_mean: float
    init_sem: float
    loss_mean: float
    loss_sem: float
    loss_median: float
    loss_iqr: float
    best_seed: float
    delta_mean: float
    delta_sem: float
    wins: int
    ties: int
    losses: int
    p_raw: float
    p_holm: float


@dataclass(frozen=True)
class PairedReport:
    """Paired statistical comparison across arms on one task."""

    env_id: str
    horizon: int
    common_reps: tuple[int, ...]
    init_drift: float
    baseline_id: str
    arms: tuple[ArmSummary, ...]


@dataclass(frozen=True)
class RunResult:
    """Typed result returned by `baux.run(...)`."""

    kind: str
    plan: tuple[PlanRow, ...] = ()
    reports: tuple[PairedReport, ...] = ()
    run_dirs: tuple[str, ...] = ()
    plots: tuple[str, ...] = ()
    diff: StudyDiff | None = None
    frozen: dict[str, object] = field(default_factory=dict)
