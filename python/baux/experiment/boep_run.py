"""In-process unified IR PyO3 execution bridge for pretraining experiment specs."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

from .. import bx
from ..train.encode import ArchName, encode_opt
from .boep_opts import (
    BoepArch,
    BoepDtype,
    BoepKw,
    BoepMode,
    BoepOpts,
    BoepPull,
    BoepRecipe,
    BoepSchedule,
)
from .lower import dump_json
from .models import _PretrainBase
from .results import RunResult


class BoepCall(TypedDict, total=False):
    """Typed keyword arguments forwarded into `bx.train.train_boep`."""

    preset: str
    arch: str
    rounds: int
    seq_len: int
    check_interval: int
    save_interval: int
    lr: float
    lr_embed: float
    ridge: float
    decay: float
    momentum: float
    schedule: str
    seed: int | None
    save_path: str | None
    load_path: str | None
    manifest_path: str | None
    history_path: str | None
    recipe: str
    skip_preflight: bool
    device: str
    mode: str
    dtype: str
    pull: str
    expert_opt: str
    embed_opt: str
    norm_opt: str
    skip_batches: int
    kron_rank: int
    strip_width: int
    polar_steps: int
    tied_cap: float
    ada_ns: bool
    kacz_iters: int
    kacz_vel: float
    metric_gs: bool
    secant: float
    shortlist_k: int
    keep_checkpoints: int
    opt_spec: Mapping[str, object]


def _savepath(out: object, root: Path) -> Path | None:
    if not isinstance(out, Path):
        return None
    resolved = out if out.is_absolute() else (root / out)
    return (
        resolved
        if resolved.suffix == ".safetensors"
        else resolved / "checkpoint.safetensors"
    )


class _RunHead(TypedDict):
    preset: str
    arch: str
    seed: int | None
    save_path: str | None
    device: str


class _OptStep(TypedDict):
    lr: float
    lr_embed: float
    ridge: float
    decay: float
    momentum: float


class _OptExtra(TypedDict):
    skip_batches: int
    kron_rank: int
    strip_width: int
    polar_steps: int
    tied_cap: float
    ada_ns: bool
    kacz_iters: int
    kacz_vel: float
    metric_gs: bool
    secant: float
    shortlist_k: int
    keep_checkpoints: int


def _runheader(
    spec: _PretrainBase,
    opts: BoepOpts,
    eff: Mapping[str, object],
    root: Path,
) -> _RunHead:
    seed_raw = eff.get("seed")
    seed = (
        int(seed_raw)
        if isinstance(seed_raw, int) and not isinstance(seed_raw, bool)
        else None
    )
    save = _savepath(eff.get("out"), root)
    preset = (
        spec.recipe
        if ("/" in spec.recipe or os.sep in spec.recipe or Path(spec.recipe).exists())
        else spec.recipe.replace("-", "_")
    )
    model_key = spec.model.strip().lower()
    if model_key in ("dense", "transformer"):
        arch = "dense"
    elif model_key in ("mhc", "mhc4"):
        arch = "mhc4"
    else:
        raise ValueError(
            f"unsupported pretrain model {spec.model!r}; expected 'dense', "
            "'transformer', 'mhc', or 'mhc4'"
        )
    return {
        "preset": preset,
        "arch": arch,
        "seed": seed,
        "save_path": str(save) if save is not None else None,
        "device": spec.device.strip().lower(),
    }


def _optstep(opts: BoepOpts) -> _OptStep:
    return {
        "lr": float(opts.lr),
        "lr_embed": float(opts.lr_embed),
        "ridge": float(opts.ridge),
        "decay": float(opts.decay),
        "momentum": float(opts.momentum),
    }


def _optextra(opts: BoepOpts) -> _OptExtra:
    return {
        "skip_batches": int(opts.skip_batches),
        "kron_rank": int(opts.kron_rank),
        "strip_width": int(opts.strip_width),
        "polar_steps": int(opts.polar_steps),
        "tied_cap": float(opts.tied_cap),
        "ada_ns": bool(opts.ada_ns),
        "kacz_iters": int(opts.kacz_iters),
        "kacz_vel": float(opts.kacz_vel),
        "metric_gs": bool(opts.metric_gs),
        "secant": float(opts.secant),
        "shortlist_k": int(opts.shortlist_k),
        "keep_checkpoints": int(opts.keep_checkpoints),
    }


def _trainkwargs(
    spec: _PretrainBase,
    opts: BoepOpts,
    eff: Mapping[str, object],
    root: Path,
) -> BoepCall:
    head = _runheader(spec, opts, eff, root)
    common: BoepCall = {
        **head,
        "rounds": int(spec.rounds),
        "seq_len": int(spec.window),
        "check_interval": int(spec.check_every or 64),
        "save_interval": 512,
        "schedule": opts.schedule,
        "load_path": None,
        "manifest_path": opts.schedule_path or None,
        "history_path": opts.history_path or None,
        "recipe": opts.recipe,
        "skip_preflight": bool(opts.skip_checks),
        "dtype": opts.dtype,
    }
    if opts.opt_spec is not None:
        arch: ArchName = "dense" if head["arch"] == "dense" else "moe"
        common["opt_spec"] = encode_opt(opts.opt_spec, arch=arch)
        common["schedule"] = opts.opt_spec.schedule.kind
        common["skip_batches"] = int(opts.skip_batches)
        common["shortlist_k"] = int(opts.shortlist_k)
        common["keep_checkpoints"] = int(opts.keep_checkpoints)
        return common
    return {
        **common,
        **_optstep(opts),
        **_optextra(opts),
        "mode": opts.mode,
        "pull": opts.pull,
        "expert_opt": opts.expert_opt,
        "embed_opt": opts.embed_opt,
        "norm_opt": opts.norm_opt,
    }


def run_boep(
    spec: _PretrainBase,
    root: Path,
    frozen: Mapping[str, object],
    eff: Mapping[str, object],
    quiet: bool,
) -> RunResult:
    """Plan or execute a unified-IR `PretrainSpec` directly in-process via PyO3."""
    opts = spec.opt.boep or BoepOpts()
    if bool(eff["plan"]):
        if not quiet:
            print(dump_json(dict(frozen)))
        return RunResult(kind="plan", frozen=dict(frozen))
    kwargs = _trainkwargs(spec, opts, eff, root)
    train_mod = getattr(bx, "train", None) or bx.fbt
    report = train_mod.train_boep(**kwargs)
    out = eff.get("out")
    run_dirs = (str(out),) if isinstance(out, Path) else ()
    payload = dict(frozen)
    payload["metrics"] = dict(report)
    return RunResult(kind="pretrain", run_dirs=run_dirs, frozen=payload)


__all__ = [
    "BoepArch",
    "BoepCall",
    "BoepDtype",
    "BoepKw",
    "BoepMode",
    "BoepOpts",
    "BoepPull",
    "BoepRecipe",
    "BoepSchedule",
    "run_boep",
]
