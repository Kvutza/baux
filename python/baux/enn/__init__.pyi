"""Static type stubs for the callable `baux.enn` package namespace."""

from __future__ import annotations

from typing import Unpack

from .._codomain import Affine as Affine
from .._codomain import Stiefel as Stiefel
from ..config.optimizer import EnnOpts
from ..index import DistanceMetric as DistanceMetric
from ..index import NeighborIndex as NeighborIndex
from ..index import Storage as Storage
from ..pytree import Log as Log
from ..pytree import Periodic as Periodic
from ..pytree import Simplex as Simplex
from ..pytree import Space as Space
from ..transforms import Transform
from .enn_geom import calibrate as calibrate
from .enn_geom import stein as stein
from .enn_geom import with_geometry as with_geometry
from .enn_normal import ENNNormal as ENNNormal
from .enn_state import ENNState as ENNState
from .enn_state import append as append
from .enn_state import enn_init as enn_init
from .enn_state import ensure_sync as ensure_sync
from .enn_state import fit as fit
from .enn_state import persist_index as persist_index
from .enn_state import posterior as posterior
from .enn_state import sample as sample
from .posterior_flags import DiagonalMetric as DiagonalMetric
from .posterior_flags import ENNParams as ENNParams
from .posterior_flags import MetricLearning as MetricLearning
from .posterior_flags import PosteriorFlags as PosteriorFlags
from .proposal import mk_enn as mk_enn
from .surrogate_config import ENNSurrogate as ENNSurrogate
from .surrogate_config import SurrogateFit as SurrogateFit

class _EnnNamespace:
    Affine: type[Affine]
    DiagonalMetric: type[DiagonalMetric]
    DistanceMetric: type[DistanceMetric]
    ENNNormal: type[ENNNormal]
    ENNParams: type[ENNParams]
    ENNState: type[ENNState]
    ENNSurrogate: type[ENNSurrogate]
    Log: type[Log]
    MetricLearning: type[MetricLearning]
    NeighborIndex: type[NeighborIndex]
    Periodic: type[Periodic]
    PosteriorFlags: type[PosteriorFlags]
    Simplex: type[Simplex]
    Space: type[Space]
    Stiefel: type[Stiefel]
    Storage: type[Storage]
    SurrogateFit: type[SurrogateFit]
    append = staticmethod(append)
    calibrate = staticmethod(calibrate)
    enn_init = staticmethod(enn_init)
    ensure_sync = staticmethod(ensure_sync)
    fit = staticmethod(fit)
    init = staticmethod(enn_init)
    mk_enn = staticmethod(mk_enn)
    persist_index = staticmethod(persist_index)
    posterior = staticmethod(posterior)
    sample = staticmethod(sample)
    stein = staticmethod(stein)
    with_geometry = staticmethod(with_geometry)
    def __call__(
        self,
        *,
        k: int | None = 10,
        num_samples: int | None = 100,
        scale_x: bool = False,
        index: NeighborIndex | str = NeighborIndex.FLAT,
        geometry: str = "euclidean",
        local_k: int = 4,
        **opts: Unpack[EnnOpts],
    ) -> Transform: ...

enn: _EnnNamespace
__all__: list[str]
