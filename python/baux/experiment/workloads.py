"""HardCaml hardware/weight co-design workload specifications."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MatvecShape:
    """Matrix dimension pair `(rows, cols)` for HardCaml matvec schedules."""

    rows: int
    cols: int

    def __post_init__(self) -> None:
        if not (1 <= self.rows <= 256) or not (1 <= self.cols <= 4096):
            raise ValueError(
                f"MatvecShape ({self.rows}, {self.cols}) outside [1..256]x[1..4096]"
            )


@dataclass(frozen=True)
class MatvecWorkload:
    """Validated HardCaml matrix-vector consumer/producer schedule."""

    shapes: tuple[MatvecShape, ...]
    banks: tuple[int, ...]
    queues: tuple[int, ...]
    samples: int
    ready_periods: tuple[int, ...]
    ready_cycles: tuple[int, ...]
    initial_stalls: tuple[int, ...]
    load_gaps: tuple[int, ...]


@dataclass(frozen=True)
class FlowModel:
    """Validated FlowLOB architecture point for HardCaml co-design."""

    levels: int
    steps: int
    width: int
    depth: int
    heads: int
    expansion: int

    def __post_init__(self) -> None:
        ok = (
            2 <= self.levels <= 20
            and self.levels % 2 == 0
            and 1 <= self.steps <= 32
            and 4 <= self.width <= 1024
            and self.width % 2 == 0
            and 1 <= self.depth <= 32
            and self.heads > 0
            and self.width % self.heads == 0
            and 1 <= self.expansion <= 4
        )
        if not ok:
            raise ValueError(f"invalid FlowModel geometry: {self}")


@dataclass(frozen=True)
class FlowWorkload:
    """Validated FlowLOB simulation workload for HardCaml co-design."""

    models: tuple[FlowModel, ...]
    banks: tuple[int, ...]
    queues: tuple[int, ...]
    samples: int
    backend: str = "auto"
    ready_period: int = 1
    initial_seed: int = 0
    radius: float = 1.0
    solver: str = "euler"
    solver_steps: int = 4
    guidance: float = 1.0
    rollout_windows: int | None = None
    dataset: str | None = None
    checkpoint: str | None = None
