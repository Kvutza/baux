"""Static type stubs for lazy top-level re-exports in `baux`."""

from __future__ import annotations

from . import benchmarks as benchmarks
from . import config as config
from . import experiment as experiment
from . import experimental as experimental
from . import region as region
from . import surrogate as surrogate
from ._portfolio import portfolio as portfolio
from .baux_rust import (
    Device as Device,
)
from .baux_rust import (
    Key as Key,
)
from .baux_rust import (
    Portfolio as Portfolio,
)
from .baux_rust import (
    Region as Region,
)
from .baux_rust import (
    RegionTrial as RegionTrial,
)
from .baux_rust import (
    Span as Span,
)
from .baux_rust import (
    Tensor as Tensor,
)
from .baux_rust import (
    Trial as Trial,
)
from .baux_rust import (
    Var as Var,
)
from .bo import AskBatch as AskBatch
from .bo import AskId as AskId
from .bo import Telemetry as Telemetry
from .config import OptimizerConfig as OptimizerConfig
from .enn import enn as enn
from .enn.enn_geom import calibrate as calibrate
from .enn.enn_geom import stein as stein
from .enn.enn_geom import with_geometry as with_geometry
from .enn.enn_params import ENNParams as ENNParams
from .enn.enn_state import ENNState as ENNState
from .enn.enn_state import append as append
from .enn.enn_state import enn_init as enn_init
from .enn.enn_state import ensure_sync as ensure_sync
from .enn.enn_state import fit as fit
from .enn.enn_state import persist_index as persist_index
from .enn.enn_state import posterior as posterior
from .enn.enn_state import sample as sample
from .enn.surrogate_config import ENNSurrogate as ENNSurrogate
from .enn.surrogate_config import SurrogateFit as SurrogateFit
from .experiment import Recipe as Recipe
from .experiment import ablate as ablate
from .experiment import arm as arm
from .experiment import grid as grid
from .experiment import history as history
from .experiment import run as run
from .experiment import study as study
from .experiment import task as task
from .functional import ask as ask
from .functional import cancel as cancel
from .functional import complete as complete
from .functional import fold as fold
from .functional import import_observations as import_observations
from .functional import init as init
from .functional import key as key
from .functional import pmap as pmap
from .functional import posterior_mu as posterior_mu
from .functional import restart_region as restart_region
from .functional import scan as scan
from .functional import split as split
from .functional import step as step
from .functional import tell as tell
from .index import DistanceMetric as DistanceMetric
from .index import NeighborIndex as NeighborIndex
from .pytree import Affine as Affine
from .pytree import Categorical as Categorical
from .pytree import Log as Log
from .pytree import Periodic as Periodic
from .pytree import PyTreeSpec as PyTreeSpec
from .pytree import Simplex as Simplex
from .pytree import Space as Space
from .pytree import Stiefel as Stiefel
from .pytree import pytree_bounds as pytree_bounds
from .pytree import ravel as ravel
from .pytree import unflatten as unflatten
from .region import RegionalSearchPolicy as RegionalSearchPolicy
from .region import TrustRegionBounds as TrustRegionBounds
from .runtime import capabilities as capabilities
from .state import OptimizerState as OptimizerState
from .state import digest as digest
from .state import freeze as freeze
from .state import thaw as thaw
from .transforms import Transform as Transform
from .transforms import chain as chain
from .transforms import gp as gp
from .transforms import lhd as lhd
from .transforms import lookahead as lookahead
from .transforms import pareto as pareto
from .transforms import raasp as raasp
from .transforms import random_acq as random_acq
from .transforms import regions as regions
from .transforms import sobol as sobol
from .transforms import thompson as thompson
from .transforms import tr_bounds as tr_bounds
from .transforms import ucb as ucb
from .transforms import uniform_pert as uniform_pert
from .transforms import zero as zero

__version__: str
__all__: list[str]
_LAZY_ATTRS: dict[str, tuple[str, str]]
