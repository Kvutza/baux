"""Optimizer, surrogate, trust-region, and task IR lowering helpers."""

from __future__ import annotations

from typing import assert_never

from ..config.acquisition import (
    DrawAcquisitionConfig,
    LookaheadConfig,
    ParetoAcquisitionConfig,
    RandomAcquisitionConfig,
    UCBAcquisitionConfig,
)
from ..config.candidates import CandidateSampler, RAASPDriver
from ..config.optimizer import OptimizerConfig
from ..region import RegionalSearchPolicy, TurboTrustRegion
from ..surrogate import ENNSurrogate, NoSurrogate
from ..train.encode import encode_opt
from .boep_opts import BoepOpts
from .facets import ManifoldOpts, MorboOpts, SurrogateOpts, norm_alloc, norm_sharing
from .recipe import Recipe
from .tasks import FuseTask, OceanTask

_DEVICE_MAP = {
    "auto": "auto",
    "metal": "metal",
    "cpu": "host-ram",
    "host-ram": "host-ram",
    "disk": "host-disk",
    "host-disk": "host-disk",
}

_SAMPLER_MAP = {
    CandidateSampler.RAASP: "raasp",
    CandidateSampler.SOBOL: "sobol",
    CandidateSampler.UNIFORM: "uniform",
}


def dev_name(device: str) -> str:
    """Resolve a user-facing device name to its canonical manifest mode."""
    key = device.strip().lower()
    if key not in _DEVICE_MAP:
        raise ValueError(f"unsupported device {device!r}; expected auto/metal/cpu/disk")
    return _DEVICE_MAP[key]


def _surrscales(opts: SurrogateOpts | None, out: dict[str, object]) -> None:
    if opts is None:
        return
    if opts.neighbor_rule is not None:
        out["neighbor-rule"] = opts.neighbor_rule
    if opts.epistemic_scale is not None:
        out["epistemic-scale"] = float(opts.epistemic_scale)
    if opts.aleatoric_scale is not None:
        out["aleatoric-scale"] = float(opts.aleatoric_scale)
    if opts.y_scale is not None:
        out["y-scale"] = float(opts.y_scale)


def _surrfit(
    sur: ENNSurrogate, opts: SurrogateOpts | None, out: dict[str, object]
) -> None:
    if sur.fit.num_samples is None:
        out["fit"] = "fixed"
        return
    fit_cands = (
        opts.fit_candidates
        if (opts is not None and opts.fit_candidates is not None)
        else (sur.fit.num_candidates if sur.fit.num_candidates is not None else 10)
    )
    out["fit"] = "leave-one-out"
    out["fit-candidates"] = int(fit_cands)
    out["fit-samples"] = int(sur.fit.num_samples)


def surr_ir(recipe: Recipe) -> dict[str, object] | None:
    """Lower an ENN surrogate recipe facet into Rust manifest IR."""
    sur = recipe.config.surrogate
    if isinstance(sur, NoSurrogate):
        return None
    if not isinstance(sur, ENNSurrogate):
        raise ValueError(f"native IR requires ENNSurrogate, got {type(sur)!r}")
    out: dict[str, object] = {"neighbors": 10 if sur.k is None else int(sur.k)}
    if sur.geometry != "euclidean":
        out["metric"] = sur.geometry
        out["local-neighbors"] = int(sur.local_k)
    _surrscales(recipe.surrogate, out)
    _surrfit(sur, recipe.surrogate, out)
    return out


def pert_ir(recipe: Recipe, *, metal: bool) -> dict[str, object] | None:
    """Lower candidate perturbation settings for host execution."""
    if metal or recipe.distribution == "gaussian":
        return None
    cand = recipe.config.candidates
    sampler = _SAMPLER_MAP.get(cand.sampler)
    if sampler is None:
        return None
    out: dict[str, object] = {"sampler": sampler}
    if cand.num_pert is not None:
        out["num-pert"] = int(cand.num_pert)
    if cand.sampler is CandidateSampler.RAASP:
        out["raasp-fast"] = cand.raasp_driver is RAASPDriver.FAST
    return out


def tr_ir(recipe: Recipe) -> dict[str, object]:
    """Lower trust-region length bounds into Rust manifest IR."""
    tr = recipe.config.trust_region
    if isinstance(tr, (TurboTrustRegion, RegionalSearchPolicy)):
        return {
            "initial": float(tr.length_init),
            "min": float(tr.length_min),
            "max": float(tr.length_max),
        }
    return {"initial": 0.8, "min": 0.5**7, "max": 1.6}


def reg_ir(recipe: Recipe) -> dict[str, object] | None:
    """Lower regional search policy settings into Rust manifest IR."""
    tr = recipe.config.trust_region
    if not isinstance(tr, RegionalSearchPolicy):
        return None
    out: dict[str, object] = {
        "count": int(tr.count),
        "sharing": norm_sharing(str(tr.sharing)),
        "allocation": norm_alloc(str(tr.allocation)),
        "controller": tr.controller.replace("_", "-"),
        "success-tolerance": int(tr.success_tolerance),
        "failure-tolerance": int(tr.failure_tolerance),
    }
    if recipe.restart is not None:
        out["restart-center"] = recipe.restart.center
        out["restart-candidates"] = int(recipe.restart.candidates)
    return out


def morbo_ir(m: MorboOpts) -> dict[str, object]:
    """Lower MORBO options into Rust manifest IR."""
    out: dict[str, object] = {
        "regions": int(m.regions),
        "alpha": float(m.alpha),
        "rescalarize": m.rescalarize,
    }
    if m.preferences:
        out["preferences"] = list(m.preferences)
    if m.scales:
        out["scales"] = list(m.scales)
    return out


def manif_ir(mf: ManifoldOpts) -> dict[str, object]:
    """Lower manifold surrogate options into Rust manifest IR."""
    out: dict[str, object] = {
        "scale-x": mf.scale_x,
        "metric-learning": mf.metric_learning,
        "noise-aware": mf.noise_aware,
    }
    if mf.stiefel_rank is not None:
        out["stiefel-rank"] = int(mf.stiefel_rank)
    if mf.calibrate_alpha is not None:
        out["calibrate-alpha"] = float(mf.calibrate_alpha)
    return out


def ocean_ir(p: OceanTask) -> dict[str, object]:
    """Lower an Oceananigans task into Rust manifest IR."""
    nx, ny, nz = p.grid
    out: dict[str, object] = {
        "task": p.scenario,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "actuators": p.actuators,
        "steps": p.steps,
        "dt": p.dt,
    }
    if p.bound != 0.25:
        out["bound"] = p.bound
    if p.objectives:
        out["objectives"] = list(p.objectives)
    if p.disk:
        out["disk"] = True
    return out


def fuse_ir(p: FuseTask) -> dict[str, object]:
    """Lower a FUSE.jl task into Rust manifest IR."""
    out: dict[str, object] = {
        "case": p.case,
        "workflow": p.workflow,
        "objective": p.objective,
        "penalty": p.penalty,
    }
    if p.objectives:
        out["objectives"] = list(p.objectives)
    if p.constraints:
        out["constraints"] = list(p.constraints)
    return out


def _attachcommon(
    out: dict[str, object],
    recipe: Recipe,
    pert: dict[str, object] | None,
    *,
    include_surr: bool,
) -> dict[str, object]:
    if pert is not None:
        out["perturbation"] = pert
    if include_surr:
        sur = surr_ir(recipe)
        if sur is not None:
            out["surrogate"] = sur
    reg = reg_ir(recipe)
    if reg is not None:
        out["regional-search"] = reg
    return out


def _acqfields(recipe: Recipe, cfg: OptimizerConfig) -> dict[str, object]:
    if isinstance(cfg.surrogate, NoSurrogate):
        return {"acquisition": "random"}
    acq = cfg.acquisition
    out: dict[str, object]
    match acq:
        case RandomAcquisitionConfig():
            out = {"acquisition": "random"}
        case UCBAcquisitionConfig():
            out = {"acquisition": "upper-confidence-bound"}
            if abs(float(acq.beta) - 1.0) > 1e-12:
                out["beta"] = float(acq.beta)
        case DrawAcquisitionConfig():
            out = {"acquisition": "thompson"}
        case LookaheadConfig():
            out = {
                "acquisition": "lookahead",
                "beta": float(acq.beta),
                "num_fantasies": int(acq.num_fantasies),
                "num_batches": int(acq.num_batches),
            }
        case ParetoAcquisitionConfig():
            out = {
                "acquisition": "pareto",
                "scales": list(recipe.pareto_scales or (1.0, 1.0)),
            }
        case _:
            assert_never(acq)
    return out


def _boepextra(opts: BoepOpts, out: dict[str, object]) -> None:
    if opts.expert_opt != "auto":
        out["expert-opt"] = opts.expert_opt
    if opts.embed_opt != "auto":
        out["embed-opt"] = opts.embed_opt
    if opts.norm_opt != "auto":
        out["norm-opt"] = opts.norm_opt
    if opts.tied_cap > 0.0:
        out["tied-cap"] = float(opts.tied_cap)
    if opts.ada_ns:
        out["ada-ns"] = True
    if opts.kacz_iters:
        out["kacz-iters"] = int(opts.kacz_iters)
    if opts.kacz_vel > 0.0:
        out["kacz-vel"] = float(opts.kacz_vel)
    if opts.metric_gs:
        out["metric-gs"] = True
    if opts.secant > 0.0:
        out["secant"] = float(opts.secant)


def _boepmeta(opts: BoepOpts, out: dict[str, object]) -> None:
    if opts.arch == "mhc4":
        out["shortlist-k"] = int(opts.shortlist_k)
    if opts.keep_checkpoints > 0:
        out["keep-checkpoints"] = int(opts.keep_checkpoints)
    if opts.skip_checks:
        out["skip-checks"] = True
    if opts.schedule_path:
        out["schedule-manifest"] = opts.schedule_path
    if opts.recipe != "fuse":
        out["recipe"] = opts.recipe
    if opts.history_path:
        out["history-path"] = opts.history_path


def _boepir(recipe: Recipe) -> dict[str, object]:
    opts = recipe.boep
    out: dict[str, object] = {"algorithm": "boep"}
    if opts is None:
        return out
    if opts.opt_spec is not None:
        opt_arch = "dense" if opts.arch == "dense" else "moe"
        out.update(
            {
                "arch": opts.arch,
                "dtype": opts.dtype,
                "schedule": opts.opt_spec.schedule.kind,
                "skip-batches": int(opts.skip_batches),
                "opt-spec": encode_opt(opts.opt_spec, arch=opt_arch),
            }
        )
        _boepmeta(opts, out)
        return out
    out.update(
        {
            "arch": opts.arch,
            "mode": opts.mode,
            "pull": opts.pull,
            "dtype": opts.dtype,
            "lr": float(opts.lr),
            "lr-embed": float(opts.lr_embed),
            "ridge": float(opts.ridge),
            "decay": float(opts.decay),
            "momentum": float(opts.momentum),
            "schedule": opts.schedule,
            "skip-batches": int(opts.skip_batches),
            "kron-rank": int(opts.kron_rank),
            "strip-width": int(opts.strip_width),
            "polar-steps": int(opts.polar_steps),
        }
    )
    _boepextra(opts, out)
    _boepmeta(opts, out)
    return out


def lower_opt(recipe: Recipe, *, metal: bool = False) -> dict[str, object]:
    """Lower a `Recipe` into the canonical Rust `OptimizerSpec` JSON object."""
    algo = recipe.algorithm or "bayesian-search"
    if algo == "boep":
        return _boepir(recipe)
    if algo in ("muon", "muon-vs", "adamw", "ppo"):
        return {"algorithm": algo}
    pert = pert_ir(recipe, metal=metal)
    if algo == "single-state-bo":
        out: dict[str, object] = {
            "algorithm": "single-state-bo",
            "distribution": recipe.distribution or "gaussian",
            "trust-region": tr_ir(recipe),
        }
        return _attachcommon(out, recipe, pert, include_surr=True)

    cfg = recipe.config
    cands = (
        recipe.candidates
        if recipe.candidates is not None
        else (
            cfg.candidates.num_candidates
            if cfg.candidates.num_candidates is not None
            else 4
        )
    )
    out = {
        "algorithm": "bayesian-search",
        "candidates": int(cands),
        "arms": 1 if recipe.arms is None else int(recipe.arms),
        "trust-region": tr_ir(recipe),
        **_acqfields(recipe, cfg),
    }
    if recipe.distribution is not None:
        out["distribution"] = recipe.distribution
    return _attachcommon(out, recipe, pert, include_surr=out["acquisition"] != "random")
