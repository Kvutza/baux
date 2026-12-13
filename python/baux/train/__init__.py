"""Pure functional unified-IR neural training over Metal 4, CUDA Tile IR, and CPU."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from . import ops as _ops
from .ffi import StepGuardProto, _ext
from .model import Mhc, Model, Transformer, _FbtModel
from .optim import (
    DeviceName,
    DTypeName,
    Optimizer,
    OptModeName,
    PullModeName,
    RecipeName,
    Schedule,
    ScheduleKind,
    boep,
    cosine_decay,
    muon,
    sqrt_decay,
    warmup_decay,
)
from .profile import KernelSpan, PlanInfo, StepProfile, torch_profile
from .state import Metrics, Pending, State, WeightStats
from .store import (
    CheckpointSource,
    checkpoints,
    dumps,
    latest_step,
    load,
    load_all,
    rollback,
    save,
    save_all,
)
from .track import Run, open_run, setup_log

Batch = _ops.Batch
ScaleInput = _ops.ScaleInput
SeedInput = _ops.SeedInput
digest = _ops.digest
init = _ops.init
loss = _ops.loss
profile = _ops.profile
scan = _ops.scan
stats = _ops.stats
step = _ops.step
submit = _ops.submit

if TYPE_CHECKING:
    Fbt: type[_FbtModel]
    StepGuard: type[StepGuardProto]


def __getattr__(name: str) -> object:
    if name == "StepGuard":
        return _ext().StepGuard
    if name == "Fbt":
        return importlib.import_module("baux.experimental.fbt").Fbt
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Batch",
    "CheckpointSource",
    "DTypeName",
    "DeviceName",
    "Fbt",
    "KernelSpan",
    "Metrics",
    "Mhc",
    "Model",
    "OptModeName",
    "Optimizer",
    "Pending",
    "PlanInfo",
    "PullModeName",
    "RecipeName",
    "Run",
    "ScaleInput",
    "Schedule",
    "ScheduleKind",
    "SeedInput",
    "State",
    "StepGuard",
    "StepGuardProto",
    "StepProfile",
    "Transformer",
    "WeightStats",
    "boep",
    "checkpoints",
    "cosine_decay",
    "digest",
    "dumps",
    "init",
    "latest_step",
    "load",
    "load_all",
    "loss",
    "muon",
    "open_run",
    "profile",
    "rollback",
    "save",
    "save_all",
    "scan",
    "setup_log",
    "sqrt_decay",
    "stats",
    "step",
    "submit",
    "torch_profile",
    "warmup_decay",
]
