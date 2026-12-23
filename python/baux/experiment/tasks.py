"""Typed optimization task payload records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PythonTask:
    """Typed in-process Python callable objective task."""

    name: str
    fn: Callable[[np.ndarray], np.ndarray]
    bounds: np.ndarray
    maximize: bool = True
    num_arms: int = 1


@dataclass(frozen=True)
class TokamakTask:
    """Typed Tokamak plasma control task (`tokagym` or `torax`)."""

    simulator: str

    def __post_init__(self) -> None:
        if self.simulator not in ("tokamak-tokagym", "tokamak-tcv"):
            raise ValueError(f"unknown tokamak simulator: {self.simulator!r}")


@dataclass(frozen=True)
class OceanTask:
    """Typed Oceananigans.jl Boussinesq PDE control task."""

    scenario: str = "kelvin-helmholtz"
    grid: tuple[int, int, int] = (64, 1, 64)
    actuators: int = 2
    steps: int = 15
    dt: float = 0.02
    bound: float = 0.25
    objectives: tuple[str, ...] = ()
    disk: bool = False

    def __post_init__(self) -> None:
        if not self.scenario.strip():
            raise ValueError("oceananigans scenario must be non-empty")
        if len(self.grid) != 3 or any(n <= 0 for n in self.grid):
            raise ValueError(f"grid must be 3 positive integers, got {self.grid}")
        if self.actuators <= 0 or self.steps <= 0:
            raise ValueError("actuators and steps must be positive")
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if not np.isfinite(self.bound) or self.bound <= 0.0:
            raise ValueError("bound must be positive")


@dataclass(frozen=True)
class FuseTask:
    """Typed FUSE.jl tokamak plant design/control task."""

    case: str = "ARC"
    workflow: str = "whole-facility"
    objective: str = "min_capital_cost"
    objectives: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    penalty: float = 25.0

    def __post_init__(self) -> None:
        if not self.case.strip() or not self.workflow.strip():
            raise ValueError("fuse case and workflow must be non-empty")
        if not np.isfinite(self.penalty) or self.penalty <= 0.0:
            raise ValueError("fuse penalty must be positive")


TaskPayload = PythonTask | TokamakTask | OceanTask | FuseTask
