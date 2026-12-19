"""Pure functional unified-IR neural training over Metal 4, CUDA Tile IR, and CPU."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import credit as _credit
from . import dosa as _dosa
from . import encode as _encode
from . import groups as _groups
from . import inspect as _inspect
from . import matrix as _matrix
from . import ops as _ops
from . import optim as _optim
from . import policy as _policy
from . import presets as _presets
from . import profile as _profile
from . import stages as _stages
from . import state as _state
from . import store as _store
from . import track as _track
from . import tx as _tx
from .ffi import StepGuardProto, _ext
from .model import (
    CausalAttn,
    Dosa,
    Dsa,
    FullSoftmax,
    Indexer,
    LocalWindow,
    LocalWindowAttn,
    MhcResidual,
    Model,
    Pisa,
    PisaAttn,
    Quest,
    QuestAttn,
    Residual,
    SampledSoftmax,
    SharedMoe,
    SparseAttn,
    SwiGlu,
    Transformer,
    dense,
    research,
)

DosaStats = _dosa.DosaStats
dosa_topk = _dosa.dosa_topk

DeviceName = _optim.DeviceName
DTypeName = _optim.DTypeName
EmbedOptName = _optim.EmbedOptName
ExpertOptName = _optim.ExpertOptName
NormOptName = _optim.NormOptName
Optimizer = _optim.Optimizer
OptModeName = _optim.OptModeName
PullModeName = _optim.PullModeName
RecipeName = _optim.RecipeName
Schedule = _optim.Schedule
ScheduleKind = _optim.ScheduleKind
boep = _optim.boep
cosine_decay = _optim.cosine_decay
muon = _optim.muon
sqrt_decay = _optim.sqrt_decay
warmup_decay = _optim.warmup_decay

KernelSpan = _profile.KernelSpan
PlanInfo = _profile.PlanInfo
StepProfile = _profile.StepProfile
torch_profile = _profile.torch_profile

CreditPolicy = _state.CreditPolicy
Metrics = _state.Metrics
Pending = _state.Pending
State = _state.State
WeightStats = _state.WeightStats
GroupStage = _inspect.GroupStage
StagePolicy = _inspect.StagePolicy

CheckpointSource = _store.CheckpointSource
checkpoints = _store.checkpoints
dumps = _store.dumps
latest_step = _store.latest_step
load = _store.load
load_all = _store.load_all
rollback = _store.rollback
save = _store.save
save_all = _store.save_all

Run = _track.Run
open_run = _track.open_run
setup_log = _track.setup_log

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

Backprop = _credit.Backprop
CreditTx = _credit.CreditTx
Kacz = _credit.Kacz
Eki = _credit.Eki
backprop = _credit.backprop
kacz = _credit.kacz
eki = _credit.eki

BulkKind = _stages.BulkKind
MetricKind = _stages.MetricKind
MetricTx = _stages.MetricTx
MomKind = _stages.MomKind
MomTx = _stages.MomTx
SpectralKind = _stages.SpectralKind
SpectralTx = _stages.SpectralTx
rms_equil = _stages.rms_equil
col_scale = _stages.col_scale
diag_equil = _stages.diag_equil
nystrom_both = _stages.nystrom_both
nystrom_left = _stages.nystrom_left
momentum = _stages.momentum
mona = _stages.mona
polar = _stages.polar
block_polar = _stages.block_polar
hadamard_polar = _stages.hadamard_polar
secant = _stages.secant
spec_norm = _stages.spec_norm
spiked_polar = _stages.spiked_polar

DecayTx = _policy.DecayTx
GuardTx = _policy.GuardTx
LrTx = _policy.LrTx
PostTx = _policy.PostTx
ProxKind = _policy.ProxKind
ProxTx = _policy.ProxTx
ada_scale = _policy.ada_scale
no_prox = _policy.no_prox
prox_clamp = _policy.prox_clamp
scale_lr = _policy.scale_lr
step_guard = _policy.step_guard
tangent_proj = _policy.tangent_proj
weight_decay = _policy.weight_decay

MatrixTx = _matrix.MatrixTx

EmbedKindName = _groups.EmbedKindName
EmbedTx = _groups.EmbedTx
GroupPartition = _groups.GroupPartition
HeadTx = _groups.HeadTx
NormKindName = _groups.NormKindName
NormTx = _groups.NormTx
adam = _groups.adam
embed_adam = _groups.embed_adam
embed_tiedlmo = _groups.embed_tiedlmo
gated_norm = _groups.gated_norm
norm_adam = _groups.norm_adam
norm_gated = _groups.norm_gated
partition = _groups.partition
row_norm = _groups.row_norm
tied_lmo = _groups.tied_lmo
vec_norm = _groups.vec_norm

GroupStep = _tx.GroupStep
MomentumTx = _tx.MomentumTx
OptSpec = _tx.OptSpec
TrainStep = _tx.TrainStep
chain = _tx.chain

CompileConfig = _presets.CompileConfig
equil_moe = _presets.equil_moe
equil_dense = _presets.equil_dense
muon_dense = _presets.muon_dense
muon_moe = _presets.muon_moe
nystrom_dense = _presets.nystrom_dense
nystrom_moe = _presets.nystrom_moe
block_dense = _presets.block_dense
block_moe = _presets.block_moe
spiked_moe = _presets.spiked_moe

encode_opt = _encode.encode_opt
from_legacy = _encode.from_legacy

if TYPE_CHECKING:
    StepGuard: type[StepGuardProto]


def __getattr__(name: str) -> object:
    if name == "StepGuard":
        return _ext().StepGuard
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Backprop",
    "Batch",
    "BulkKind",
    "CausalAttn",
    "CheckpointSource",
    "CompileConfig",
    "CreditPolicy",
    "CreditTx",
    "DTypeName",
    "DecayTx",
    "DeviceName",
    "Dosa",
    "DosaStats",
    "Dsa",
    "Eki",
    "EmbedKindName",
    "EmbedOptName",
    "EmbedTx",
    "ExpertOptName",
    "FullSoftmax",
    "GroupPartition",
    "GroupStage",
    "GroupStep",
    "GuardTx",
    "HeadTx",
    "Indexer",
    "Kacz",
    "KernelSpan",
    "LocalWindow",
    "LocalWindowAttn",
    "LrTx",
    "MatrixTx",
    "MetricKind",
    "MetricTx",
    "Metrics",
    "MhcResidual",
    "Model",
    "MomKind",
    "MomTx",
    "MomentumTx",
    "NormKindName",
    "NormOptName",
    "NormTx",
    "OptModeName",
    "OptSpec",
    "Optimizer",
    "Pending",
    "Pisa",
    "PisaAttn",
    "PlanInfo",
    "PostTx",
    "ProxKind",
    "ProxTx",
    "PullModeName",
    "Quest",
    "QuestAttn",
    "RecipeName",
    "Residual",
    "Run",
    "SampledSoftmax",
    "ScaleInput",
    "Schedule",
    "ScheduleKind",
    "SeedInput",
    "SharedMoe",
    "SparseAttn",
    "SpectralKind",
    "SpectralTx",
    "StagePolicy",
    "State",
    "StepGuard",
    "StepGuardProto",
    "StepProfile",
    "SwiGlu",
    "TrainStep",
    "Transformer",
    "WeightStats",
    "ada_scale",
    "adam",
    "backprop",
    "block_dense",
    "block_moe",
    "block_polar",
    "boep",
    "chain",
    "checkpoints",
    "col_scale",
    "cosine_decay",
    "dense",
    "diag_equil",
    "digest",
    "dosa_topk",
    "dumps",
    "eki",
    "embed_adam",
    "embed_tiedlmo",
    "encode_opt",
    "equil_dense",
    "equil_moe",
    "from_legacy",
    "gated_norm",
    "hadamard_polar",
    "init",
    "kacz",
    "latest_step",
    "load",
    "load_all",
    "loss",
    "momentum",
    "mona",
    "muon",
    "muon_dense",
    "muon_moe",
    "no_prox",
    "norm_adam",
    "norm_gated",
    "nystrom_both",
    "nystrom_dense",
    "nystrom_left",
    "nystrom_moe",
    "open_run",
    "partition",
    "polar",
    "profile",
    "prox_clamp",
    "research",
    "rms_equil",
    "rollback",
    "row_norm",
    "save",
    "save_all",
    "scale_lr",
    "scan",
    "secant",
    "setup_log",
    "spec_norm",
    "spiked_moe",
    "spiked_polar",
    "sqrt_decay",
    "stats",
    "step",
    "step_guard",
    "submit",
    "tangent_proj",
    "tied_lmo",
    "torch_profile",
    "vec_norm",
    "warmup_decay",
    "weight_decay",
]
