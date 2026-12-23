"""Pure base dataclasses for experiment specs (acyclic layer below lowering/diff)."""

from __future__ import annotations

from dataclasses import dataclass

from .recipe import Arm, Recipe, TaskSpec
from .workloads import FlowWorkload, MatvecWorkload


@dataclass(frozen=True)
class _StudyBase:
    """Data layout for a multi-task / multi-arm experiment study."""

    tasks: tuple[TaskSpec, ...]
    arms: tuple[Arm, ...]
    rounds: int = 100
    reps: int = 1
    device: str = "auto"
    rungs: tuple[int, ...] = ()
    jobs: int | None = None
    seed: int = 0
    allow_duplicates: bool = False


MIN_CONTEXT = 32_768


@dataclass(frozen=True)
class _PretrainBase:
    """Data layout for a native pretraining experiment."""

    model: str
    recipe: str
    opt: Recipe
    window: int = MIN_CONTEXT
    rounds: int = 128
    reps: int = 1
    objective: str = "cross-entropy"
    target_ms: int = 200
    check_every: int | None = None
    stage_samples: int | None = None
    trace: bool = False
    device: str = "metal"

    def __post_init__(self) -> None:
        if not self.model.strip() or not self.recipe.strip():
            raise ValueError("pretrain model and recipe must be non-empty")
        if self.window < MIN_CONTEXT:
            raise ValueError(f"window must be >= {MIN_CONTEXT}, got {self.window}")
        if self.rounds <= 0 or self.reps <= 0:
            raise ValueError("rounds and reps must be positive")
        if self.target_ms <= 0:
            raise ValueError("target_ms must be positive")


@dataclass(frozen=True)
class _HardcamlBase:
    """Data layout for a HardCaml hardware/weight co-optimization spec."""

    experiment: str
    seeds: tuple[int, ...]
    budgets: tuple[int, ...]
    methods: tuple[str, ...]
    bits: tuple[int, ...]
    lanes: tuple[int, ...]
    pipelines: tuple[bool, ...]
    target_seeds: tuple[int, ...]
    inner_evaluations: int
    cycle_budget: int
    cache_capacity: int
    workers: int
    inner: Recipe
    outer: Recipe
    dimensions: tuple[int, ...] = ()
    matrix: MatvecWorkload | None = None
    flow: FlowWorkload | None = None

    def __post_init__(self) -> None:
        valid = ("hardcaml-nested-scaling", "hardcaml-matvec", "hardcaml-flowlob")
        if self.experiment not in valid:
            raise ValueError(
                f"HardcamlSpec experiment must be in {valid}, got {self.experiment!r}"
            )
        if (self.experiment == "hardcaml-matvec") != (self.matrix is not None):
            raise ValueError("hardcaml-matvec requires matrix=MatvecWorkload(...)")
        if (self.experiment == "hardcaml-flowlob") != (self.flow is not None):
            raise ValueError("hardcaml-flowlob requires flow=FlowWorkload(...)")


@dataclass(frozen=True)
class _OcamlBase:
    """Data layout for an OxCaml catalogue or HardCaml distance-grid spec."""

    experiment: str
    samples: int | None = None
    dimensions: tuple[int, ...] = ()
    bits: tuple[int, ...] = ()
    lanes: tuple[int, ...] = ()
    pipelines: tuple[bool, ...] = ()
    error_budget: float | None = None
    bit_budget: int | None = None

    def __post_init__(self) -> None:
        if self.experiment not in ("oxcaml-catalogue", "hardcaml-distance"):
            raise ValueError(
                "OcamlSpec experiment must be 'oxcaml-catalogue' or "
                f"'hardcaml-distance', got {self.experiment!r}"
            )
