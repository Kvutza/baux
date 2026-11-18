"""Type stubs for the lazy `baux.experimental` namespace."""

from __future__ import annotations

from types import ModuleType

from .._rust import (
    BayesOptimizer as BayesOptimizer,
)
from .._rust import (
    DenseLinear as DenseLinear,
)
from .._rust import (
    Device as Device,
)
from .._rust import (
    FlameEvaluator as FlameEvaluator,
)
from .._rust import (
    MetalFlameEvaluator as MetalFlameEvaluator,
)
from .._rust import (
    MetalQwenEvaluator as MetalQwenEvaluator,
)
from .._rust import (
    MultiTrustRegion as MultiTrustRegion,
)
from .._rust import (
    Portfolio as Portfolio,
)
from .._rust import (
    Posterior as Posterior,
)
from .._rust import (
    Region as Region,
)
from .._rust import (
    RegionTrial as RegionTrial,
)
from .._rust import (
    ResidentBoSession as ResidentBoSession,
)
from .._rust import (
    Span as Span,
)
from .._rust import (
    StepGuard as StepGuard,
)
from .._rust import (
    Telemetry as Telemetry,
)
from .._rust import (
    Tensor as Tensor,
)
from .._rust import (
    Trial as Trial,
)
from .._rust import (
    Var as Var,
)
from .._rust import (
    dense_apply as dense_apply,
)
from .._rust import (
    dense_dist2 as dense_dist2,
)
from .._rust import (
    enn_tr as enn_tr,
)
from ..index import NeighborIndex as NeighborIndex
from ..index import Storage as Storage
from ..surrogate import ENNSurrogate as ENNSurrogate
from . import multi_region as multi_region
from .fbt import Fbt as Fbt
from .multi_region import (
    CandidateProposal as CandidateProposal,
)
from .multi_region import (
    RegionalSearchLoop as RegionalSearchLoop,
)
from .multi_region import (
    RegionBatch as RegionBatch,
)
from .multi_region import (
    RegionCandidate as RegionCandidate,
)
from .multi_region import (
    RegionRound as RegionRound,
)
from .multi_region import (
    SharingPolicy as SharingPolicy,
)
from .multi_region import (
    allocate_batches as allocate_batches,
)
from .multi_region import (
    make_region as make_region,
)
from .multi_region import (
    select_candidates as select_candidates,
)
from .program import (
    Executable as Executable,
)
from .program import (
    Invocation as Invocation,
)
from .program import (
    ModelInvocation as ModelInvocation,
)
from .program import (
    ModelOutput as ModelOutput,
)
from .program import (
    ResidentModel as ResidentModel,
)
from .program import (
    TensorSpec as TensorSpec,
)
from .program import (
    compile as compile,
)
from .train import (
    Metrics as Metrics,
)
from .train import (
    Mhc as Mhc,
)
from .train import (
    Optimizer as Optimizer,
)
from .train import (
    Pending as Pending,
)
from .train import (
    Schedule as Schedule,
)
from .train import (
    State as State,
)
from .train import (
    Transformer as Transformer,
)
from .train import (
    WeightStats as WeightStats,
)
from .train import (
    boep as boep,
)
from .train import (
    cosine_decay as cosine_decay,
)
from .train import (
    digest as digest,
)
from .train import (
    checkpoints as checkpoints,
)
from .train import (
    dumps as dumps,
)
from .train import (
    init as init,
)
from .train import (
    latest_step as latest_step,
)
from .train import (
    load as load,
)
from .train import (
    load_all as load_all,
)
from .train import (
    loss as loss,
)
from .train import (
    muon as muon,
)
from .train import (
    rollback as rollback,
)
from .train import (
    save as save,
)
from .train import (
    save_all as save_all,
)
from .train import (
    scan as scan,
)
from .train import (
    sqrt_decay as sqrt_decay,
)
from .train import (
    stats as stats,
)
from .train import (
    step as step,
)
from .train import (
    submit as submit,
)
from .train import (
    warmup_decay as warmup_decay,
)

_LAZY_ATTRS: dict[str, tuple[str, str]]
experimental: ModuleType

__all__: list[str]
