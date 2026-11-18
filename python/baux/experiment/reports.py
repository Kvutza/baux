"""Structural diff and cache-plan record types for experiment studies."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiffItem:
    """Single key-path parameter difference relative to a baseline arm."""

    path: str
    baseline: object
    variant: object


@dataclass(frozen=True)
class ArmDiff:
    """Structural diff and control warnings for one arm against its baseline."""

    env_id: str
    arm_id: str
    baseline_id: str
    changes: tuple[DiffItem, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class StudyDiff:
    """Complete structural diff and confounder audit across all study tasks."""

    entries: tuple[ArmDiff, ...]
    warnings: tuple[str, ...] = ()
    duplicates: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class PlanRow:
    """Cache-status breakdown for one study cell."""

    cell_id: str
    reps: int
    cutoff: int
    resume: int
    cold: int
