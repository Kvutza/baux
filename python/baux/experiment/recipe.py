"""Associative `Recipe` monoid and protocol facet constructors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypedDict, Unpack

from ..config.optimizer import OptimizerConfig
from ..transforms import Transform, chain
from .boep_opts import BoepKw, BoepOpts
from .facets import ManifoldOpts, MorboOpts, RestartOpts, SurrogateOpts
from .tasks import OceanTask, PythonTask, TaskPayload, TokamakTask


class ManifoldKw(TypedDict, total=False):
    """Keyword arguments for `baux.experiment.manifold_opts`."""

    scale_x: bool
    metric_learning: bool
    stiefel_rank: int | None
    calibrate_alpha: float | None
    noise_aware: bool


_BOEP_KEYS = frozenset(BoepKw.__annotations__)
_MANIFOLD_KEYS = frozenset(ManifoldKw.__annotations__)


def check_keys(fn_name: str, given: dict[str, object], valid: frozenset[str]) -> None:
    """Raise `TypeError` when `given` contains an unexpected keyword."""
    extra = set(given) - valid
    if extra:
        raise TypeError(
            f"{fn_name}() got an unexpected keyword argument {sorted(extra)[0]!r}"
        )


@dataclass(frozen=True)
class Recipe:
    """Associative monoid of optimizer transforms and native protocol facets."""

    steps: tuple[Transform | OptimizerConfig, ...] = ()
    algorithm: str | None = None
    distribution: str | None = None
    arms: int | None = None
    candidates: int | None = None
    pareto_scales: tuple[float, ...] = ()
    surrogate: SurrogateOpts | None = None
    restart: RestartOpts | None = None
    morbo: MorboOpts | None = None
    manifold: ManifoldOpts | None = None
    boep: BoepOpts | None = None

    @property
    def config(self) -> OptimizerConfig:
        """Fold accumulated pipeline steps left-to-right into an `OptimizerConfig`."""
        return chain(*self.steps)

    def _merge(self, other: OptInput) -> Recipe:
        if isinstance(other, (Transform, OptimizerConfig)):
            return replace(self, steps=(*self.steps, other))
        if isinstance(other, Recipe):
            if self.surrogate is not None and other.surrogate is not None:
                sur: SurrogateOpts | None = self.surrogate.merge(other.surrogate)
            else:
                sur = other.surrogate if other.surrogate is not None else self.surrogate
            return Recipe(
                steps=(*self.steps, *other.steps),
                algorithm=other.algorithm
                if other.algorithm is not None
                else self.algorithm,
                distribution=(
                    other.distribution
                    if other.distribution is not None
                    else self.distribution
                ),
                arms=other.arms if other.arms is not None else self.arms,
                candidates=(
                    other.candidates
                    if other.candidates is not None
                    else self.candidates
                ),
                pareto_scales=other.pareto_scales or self.pareto_scales,
                surrogate=sur,
                restart=other.restart if other.restart is not None else self.restart,
                morbo=other.morbo if other.morbo is not None else self.morbo,
                manifold=other.manifold
                if other.manifold is not None
                else self.manifold,
                boep=other.boep if other.boep is not None else self.boep,
            )
        raise TypeError(f"cannot compose Recipe with {type(other)!r}")

    def __or__(self, other: OptInput) -> Recipe:
        return self._merge(other)

    def __ror__(self, other: OptInput) -> Recipe:
        return coerce_recipe(other)._merge(self)


OptInput = OptimizerConfig | Transform | Recipe


def coerce_recipe(opt: OptInput) -> Recipe:
    """Coerce a `Transform`, `OptimizerConfig`, or `Recipe` into a `Recipe`."""
    if isinstance(opt, Recipe):
        return opt
    if isinstance(opt, (Transform, OptimizerConfig)):
        return Recipe(steps=(opt,))
    raise TypeError(
        f"expected Transform, OptimizerConfig, or Recipe; got {type(opt)!r}"
    )


def gaussian(candidates: int = 4, *, arms: int = 1) -> Recipe:
    """Select full-coordinate Gaussian proposals for resident GPU/native engines."""
    if candidates <= 0 or arms <= 0 or candidates % arms != 0:
        raise ValueError("candidates and arms must be positive and divisible")
    return Recipe(distribution="gaussian", candidates=int(candidates), arms=int(arms))


def single_state(*, distribution: str = "gaussian") -> Recipe:
    """Select acquisition-free single-candidate (`K = 1`) ENN Bayesian optimization."""
    if distribution not in ("gaussian", "origin-sphere"):
        raise ValueError(f"unsupported single_state distribution: {distribution!r}")
    return Recipe(
        algorithm="single-state-bo",
        distribution=distribution,
        candidates=1,
        arms=1,
    )


def muon() -> Recipe:
    """Select the Muon matrix optimizer baseline for pretraining."""
    return Recipe(algorithm="muon")


def muon_vs() -> Recipe:
    """Select Variance-Adaptive Matrix-Equilibrated Muon (`Muon-VS` + `MeqMuon`)."""
    return Recipe(algorithm="muon-vs")


def adamw() -> Recipe:
    """Select the AdamW optimizer baseline for pretraining."""
    return Recipe(algorithm="adamw")


def ppo() -> Recipe:
    """Select the Candle Metal PPO baseline for Tokamak control."""
    return Recipe(algorithm="ppo")


def boep(**opts: Unpack[BoepKw]) -> Recipe:
    """Select unified-IR optimizer options for pretraining."""
    check_keys("boep", dict(opts), _BOEP_KEYS)
    return Recipe(
        algorithm="boep",
        boep=BoepOpts(
            arch=opts.get("arch", "mhc4"),
            lr=float(opts.get("lr", 0.0025)),
            lr_embed=float(opts.get("lr_embed", 0.008)),
            ridge=float(opts.get("ridge", 0.05)),
            decay=float(opts.get("decay", 0.01)),
            momentum=float(opts.get("momentum", 0.9)),
            schedule=opts.get("schedule", "wsd"),
            mode=opts.get("mode", "newton-polar"),
            pull=opts.get("pull", "expect"),
            dtype=opts.get("dtype", "bf16"),
            skip_batches=int(opts.get("skip_batches", 2)),
            kron_rank=int(opts.get("kron_rank", 8)),
            polar_steps=int(opts.get("polar_steps", 5)),
            tied_cap=float(opts.get("tied_cap", 0.0)),
            ada_ns=bool(opts.get("ada_ns", False)),
            kacz_iters=int(opts.get("kacz_iters", 0)),
            kacz_vel=float(opts.get("kacz_vel", 0.0)),
            metric_gs=bool(opts.get("metric_gs", False)),
            shortlist_k=int(opts.get("shortlist_k", 8)),
            keep_checkpoints=int(opts.get("keep_checkpoints", 0)),
            skip_checks=bool(opts.get("skip_checks", False)),
            schedule_path=str(opts.get("schedule_path", "")),
        ),
    )


def surrogate_opts(
    *,
    fit_candidates: int | None = None,
    epistemic_scale: float | None = None,
    aleatoric_scale: float | None = None,
    y_scale: float | None = None,
    neighbor_rule: str | None = None,
) -> Recipe:
    """Attach validated native surrogate scale and LOO fitting options."""
    return Recipe(
        surrogate=SurrogateOpts(
            fit_candidates=fit_candidates,
            epistemic_scale=epistemic_scale,
            aleatoric_scale=aleatoric_scale,
            y_scale=y_scale,
            neighbor_rule=neighbor_rule,
        )
    )


def restart_opts(center: str = "maximin", candidates: int = 8) -> Recipe:
    """Attach regional restart-center policy (`uniform` or `maximin`)."""
    return Recipe(
        restart=RestartOpts(center=center.strip().lower(), candidates=int(candidates))
    )


def morbo_opts(
    *,
    regions: int = 4,
    alpha: float = 0.05,
    preferences: Sequence[float] = (),
    scales: Sequence[float] = (),
    rescalarize: str = "on-restart",
) -> Recipe:
    """Attach validated multi-objective MORBO trust-region options."""
    return Recipe(
        morbo=MorboOpts(
            regions=int(regions),
            alpha=float(alpha),
            preferences=tuple(float(x) for x in preferences),
            scales=tuple(float(x) for x in scales),
            rescalarize=rescalarize,
        )
    )


def manifold_opts(**opts: Unpack[ManifoldKw]) -> Recipe:
    """Attach validated Stiefel/conformal manifold surrogate options."""
    check_keys("manifold_opts", dict(opts), _MANIFOLD_KEYS)
    sr = opts.get("stiefel_rank")
    ca = opts.get("calibrate_alpha")
    return Recipe(
        manifold=ManifoldOpts(
            scale_x=bool(opts.get("scale_x", False)),
            metric_learning=bool(opts.get("metric_learning", False)),
            stiefel_rank=None if sr is None else int(sr),
            calibrate_alpha=None if ca is None else float(ca),
            noise_aware=bool(opts.get("noise_aware", False)),
        )
    )


@dataclass(frozen=True)
class TaskSpec:
    """Immutable description of one optimization task or simulator environment."""

    payload: TaskPayload

    @property
    def kind(self) -> str:
        """Canonical simulator/runtime discriminator."""
        p = self.payload
        if isinstance(p, PythonTask):
            return "python"
        if isinstance(p, TokamakTask):
            return p.simulator
        if isinstance(p, OceanTask):
            return "oceananigans"
        return "fuse"

    @property
    def name(self) -> str:
        """Human-readable task/environment identifier."""
        p = self.payload
        if isinstance(p, PythonTask):
            return p.name
        if isinstance(p, TokamakTask):
            return p.simulator
        if isinstance(p, OceanTask):
            return f"oceananigans:{p.scenario}"
        return f"fuse:{p.case}:{p.workflow}"


@dataclass(frozen=True)
class Arm:
    """Named optimizer arm inside a study."""

    name: str
    opt: Recipe
    baseline: bool = False
    factors: tuple[tuple[str, str], ...] = ()
