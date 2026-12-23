"""Task catalog (`task`) and study builders (`arm`, `ablate`, `grid`, `study`)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import TypedDict, Unpack

import numpy as np

from .boep_opts import _defaults
from .cli import StudyOpts
from .recipe import Arm, OptInput, Recipe, TaskSpec, check_keys, coerce_recipe
from .results import HardcamlOpts
from .spec import HardcamlSpec, OcamlSpec, PretrainSpec, StudySpec
from .tasks import FuseTask, OceanTask, PythonTask, TokamakTask


class OceanOpts(TypedDict, total=False):
    """Keyword arguments for `baux.task.oceananigans`."""

    grid: tuple[int, int, int]
    actuators: int
    steps: int
    dt: float
    bound: float
    objectives: Sequence[str]
    disk: bool


class PretrainOpts(TypedDict, total=False):
    """Keyword arguments for `baux.task.pretrain`."""

    window: int
    rounds: int
    reps: int
    objective: str
    target_ms: int
    check_every: int | None
    val_every: int | None
    stage_samples: int | None
    trace: bool
    device: str


class OcamlOpts(TypedDict, total=False):
    """Keyword arguments for `baux.task.ocaml`."""

    samples: int | None
    dimensions: Sequence[int]
    bits: Sequence[int]
    lanes: Sequence[int]
    pipelines: Sequence[bool]
    error_budget: float | None
    bit_budget: int | None


_OCEAN_KEYS = frozenset(OceanOpts.__annotations__)
_PRETRAIN_KEYS = frozenset(PretrainOpts.__annotations__)
_HARDCAML_KEYS = frozenset(HardcamlOpts.__annotations__)
_OCAML_KEYS = frozenset(OcamlOpts.__annotations__)
_STUDY_KEYS = frozenset(StudyOpts.__annotations__)
_EMPTY_RECIPE = Recipe()


def _ints(seq: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in seq)


class TaskCatalog:
    """Constructors for Python callable, physics, pretrain, and hardware tasks."""

    @staticmethod
    def fn(
        name: str,
        fn: Callable[[np.ndarray], np.ndarray],
        bounds: np.ndarray | Sequence[Sequence[float]],
        *,
        maximize: bool = True,
        num_arms: int = 1,
    ) -> TaskSpec:
        """Define an in-process Python objective task."""
        if not name or not name.strip():
            raise ValueError("task name must be non-empty")
        arr = np.array(bounds, dtype=np.float64, copy=True)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"bounds must have shape (d, 2), got {arr.shape}")
        if not np.all(np.isfinite(arr)) or np.any(arr[:, 0] >= arr[:, 1]):
            raise ValueError("bounds must be finite with low < high on every axis")
        if not callable(fn):
            raise TypeError("task objective must be callable")
        if num_arms <= 0:
            raise ValueError("num_arms must be positive")
        arr.setflags(write=False)
        return TaskSpec(
            PythonTask(
                name=name.strip(),
                fn=fn,
                bounds=arr,
                maximize=bool(maximize),
                num_arms=int(num_arms),
            )
        )

    @staticmethod
    def tokagym() -> TaskSpec:
        """Define the TokaGym TCV plasma control task."""
        return TaskSpec(TokamakTask(simulator="tokamak-tokagym"))

    @staticmethod
    def torax() -> TaskSpec:
        """Define the TORAX 2.0.0 TCV plasma control task."""
        return TaskSpec(TokamakTask(simulator="tokamak-tcv"))

    @staticmethod
    def oceananigans(
        scenario: str = "kelvin-helmholtz",
        **opts: Unpack[OceanOpts],
    ) -> TaskSpec:
        """Define an Oceananigans.jl Boussinesq PDE control task."""
        check_keys("oceananigans", dict(opts), _OCEAN_KEYS)
        gx, gy, gz = (int(v) for v in opts.get("grid", (64, 1, 64)))
        return TaskSpec(
            OceanTask(
                scenario=scenario,
                grid=(gx, gy, gz),
                actuators=int(opts.get("actuators", 2)),
                steps=int(opts.get("steps", 15)),
                dt=float(opts.get("dt", 0.02)),
                bound=float(opts.get("bound", 0.25)),
                objectives=tuple(str(o) for o in opts.get("objectives", ())),
                disk=bool(opts.get("disk", False)),
            )
        )

    @staticmethod
    def fuse(
        case: str = "ARC",
        workflow: str = "whole-facility",
        *,
        objective: str = "min_capital_cost",
        objectives: Sequence[str] = (),
        constraints: Sequence[str] = (),
        penalty: float = 25.0,
    ) -> TaskSpec:
        """Define a FUSE.jl tokamak plant design/control task."""
        return TaskSpec(
            FuseTask(
                case=case,
                workflow=workflow,
                objective=objective,
                objectives=tuple(str(o) for o in objectives),
                constraints=tuple(str(c) for c in constraints),
                penalty=float(penalty),
            )
        )

    @staticmethod
    def pretrain(
        model: str,
        recipe: str,
        opt: OptInput,
        **opts: Unpack[PretrainOpts],
    ) -> PretrainSpec:
        """Define a native Metal/CUDA full-weight pretraining experiment."""
        check_keys("pretrain", dict(opts), _PRETRAIN_KEYS)
        defaults = {
            name: value
            for name, value in _defaults(PretrainSpec).items()
            if name not in ("model", "recipe", "opt")
        }
        ve = opts.get("check_every", opts.get("val_every", defaults["check_every"]))
        ss = opts.get("stage_samples", defaults["stage_samples"])
        return PretrainSpec(
            model=model,
            recipe=recipe,
            opt=coerce_recipe(opt),
            window=int(opts.get("window", defaults["window"])),
            rounds=int(opts.get("rounds", defaults["rounds"])),
            reps=int(opts.get("reps", defaults["reps"])),
            objective=opts.get("objective", defaults["objective"]),
            target_ms=int(opts.get("target_ms", defaults["target_ms"])),
            check_every=None if ve is None else int(ve),
            stage_samples=None if ss is None else int(ss),
            trace=bool(opts.get("trace", defaults["trace"])),
            device=opts.get("device", defaults["device"]),
        )

    @staticmethod
    def hardcaml(
        experiment: str,
        **opts: Unpack[HardcamlOpts],
    ) -> HardcamlSpec:
        """Define a closed, validated HardCaml hardware/weight co-design spec."""
        check_keys("hardcaml", dict(opts), _HARDCAML_KEYS)
        return HardcamlSpec(
            experiment=experiment,
            seeds=_ints(opts["seeds"]),
            budgets=_ints(opts["budgets"]),
            methods=tuple(str(m) for m in opts["methods"]),
            bits=_ints(opts["bits"]),
            lanes=_ints(opts["lanes"]),
            pipelines=tuple(bool(p) for p in opts["pipelines"]),
            target_seeds=_ints(opts["target_seeds"]),
            inner_evaluations=int(opts["inner_evaluations"]),
            cycle_budget=int(opts["cycle_budget"]),
            cache_capacity=int(opts.get("cache_capacity", 4096)),
            workers=int(opts.get("workers", 1)),
            inner=coerce_recipe(opts["inner"]),
            outer=coerce_recipe(opts["outer"]),
            dimensions=_ints(opts.get("dimensions", ())),
            matrix=opts.get("matrix"),
            flow=opts.get("flow"),
        )

    @staticmethod
    def ocaml(
        experiment: str,
        **opts: Unpack[OcamlOpts],
    ) -> OcamlSpec:
        """Define a closed OxCaml SFU catalogue or HardCaml circuit-grid spec."""
        check_keys("ocaml", dict(opts), _OCAML_KEYS)
        samples = opts.get("samples")
        eb = opts.get("error_budget")
        bb = opts.get("bit_budget")
        return OcamlSpec(
            experiment=experiment,
            samples=None if samples is None else int(samples),
            dimensions=_ints(opts.get("dimensions", ())),
            bits=_ints(opts.get("bits", ())),
            lanes=_ints(opts.get("lanes", ())),
            pipelines=tuple(bool(p) for p in opts.get("pipelines", ())),
            error_budget=None if eb is None else float(eb),
            bit_budget=None if bb is None else int(bb),
        )


task = TaskCatalog()


def arm(
    name: str,
    opt: OptInput,
    *,
    baseline: bool = False,
    factors: Sequence[tuple[str, str]] = (),
) -> Arm:
    """Create a named optimizer arm for a study."""
    if not name or not name.strip():
        raise ValueError("arm name must be non-empty")
    return Arm(
        name=name.strip(),
        opt=coerce_recipe(opt),
        baseline=bool(baseline),
        factors=tuple((str(k), str(v)) for k, v in factors),
    )


def ablate(
    baseline_name: str,
    baseline_opt: OptInput,
    **variants: OptInput,
) -> tuple[Arm, ...]:
    """Construct ceteris-paribus single-factor ablations over a shared baseline."""
    base = coerce_recipe(baseline_opt)
    out: list[Arm] = [
        arm(
            baseline_name,
            base,
            baseline=True,
            factors=(("ablation", baseline_name),),
        )
    ]
    for v_name, delta in variants.items():
        slug = v_name.replace("_", "-")
        out.append(
            arm(
                slug,
                base | coerce_recipe(delta),
                baseline=False,
                factors=(("ablation", slug),),
            )
        )
    return tuple(out)


def grid(
    base_opt: OptInput = _EMPTY_RECIPE,
    *,
    baseline: str | None = None,
    **axes: Mapping[str, OptInput],
) -> tuple[Arm, ...]:
    """Construct a full-factorial Cartesian grid of arms with factor tags."""
    if not axes:
        raise ValueError("grid requires at least one factor axis")
    base = coerce_recipe(base_opt)
    axis_names = list(axes.keys())
    axis_items = [list(axes[k].items()) for k in axis_names]
    arms_out: list[Arm] = []
    for idx, combo in enumerate(itertools.product(*axis_items)):
        rec = base
        factors: list[tuple[str, str]] = []
        slugs: list[str] = []
        for ax, (lvl_name, lvl_opt) in zip(axis_names, combo, strict=True):
            rec = rec | coerce_recipe(lvl_opt)
            factors.append((ax, lvl_name))
            slugs.append(lvl_name.replace("_", "-"))
        cell_name = "-".join(slugs)
        is_base = cell_name == baseline if baseline is not None else idx == 0
        arms_out.append(arm(cell_name, rec, baseline=is_base, factors=tuple(factors)))
    if baseline is not None and not any(a.baseline for a in arms_out):
        known = [a.name for a in arms_out]
        raise ValueError(f"grid baseline {baseline!r} not in generated arms {known}")
    return tuple(arms_out)


def study(
    *,
    tasks: Sequence[TaskSpec] | TaskSpec,
    arms: Sequence[Arm],
    rounds: int = 100,
    reps: int = 1,
    device: str = "auto",
    seed: int = 0,
    **opts: Unpack[StudyOpts],
) -> StudySpec:
    """Build a lazy, immutable multi-task / multi-arm study specification."""
    check_keys("study", dict(opts), _STUDY_KEYS)
    task_tuple = (tasks,) if isinstance(tasks, TaskSpec) else tuple(tasks)
    arm_tuple = tuple(arms)
    if not task_tuple:
        raise ValueError("study requires at least one task")
    if not arm_tuple:
        raise ValueError("study requires at least one arm")
    seen_arms: set[str] = set()
    for a in arm_tuple:
        if a.name in seen_arms:
            raise ValueError(f"duplicate arm name {a.name!r} in study")
        seen_arms.add(a.name)
    if rounds <= 0:
        raise ValueError(f"rounds must be positive, got {rounds}")
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    has_py = any(t.kind == "python" for t in task_tuple)
    has_sim = any(t.kind != "python" for t in task_tuple)
    if has_py and has_sim:
        raise ValueError("cannot mix baux.task.fn and simulator tasks in one StudySpec")
    jobs = opts.get("jobs")
    return StudySpec(
        tasks=task_tuple,
        arms=arm_tuple,
        rounds=int(rounds),
        reps=int(reps),
        device=device,
        rungs=_ints(opts.get("rungs", ())),
        jobs=None if jobs is None else int(jobs),
        seed=int(seed),
        allow_duplicates=bool(opts.get("allow_duplicates", False)),
    )
