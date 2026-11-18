"""Functional Epistemic Nearest Neighbors (ENN) namespace and surrogate config."""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Unpack

from .._lazy import module_attr
from ..index import DistanceMetric, NeighborIndex, Storage
from ..pytree import Log, Periodic, Simplex, Space
from .enn_normal import ENNNormal
from .enn_params import ENNParams
from .posterior_flags import DiagonalMetric, MetricLearning, PosteriorFlags
from .surrogate_config import ENNSurrogate, SurrogateFit

if TYPE_CHECKING:
    from ..config.optimizer import EnnOpts
    from ..transforms import Transform

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "Affine": (".._codomain", "Affine"),
    "ENNState": (".enn_state", "ENNState"),
    "Stiefel": (".._codomain", "Stiefel"),
    "append": (".enn_state", "append"),
    "calibrate": (".enn_geom", "calibrate"),
    "enn_init": (".enn_state", "enn_init"),
    "ensure_sync": (".enn_state", "ensure_sync"),
    "fit": (".enn_state", "fit"),
    "init": (".enn_state", "enn_init"),
    "mk_enn": (".proposal", "mk_enn"),
    "persist_index": (".enn_state", "persist_index"),
    "posterior": (".enn_state", "posterior"),
    "sample": (".enn_state", "sample"),
    "stein": (".enn_geom", "stein"),
    "with_geometry": (".enn_geom", "with_geometry"),
}


class _EnnModule(types.ModuleType):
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
    ) -> Transform:
        from ..transforms import enn as _enntransform

        return _enntransform(
            k=k,
            num_samples=num_samples,
            scale_x=scale_x,
            index=index,
            geometry=geometry,
            local_k=local_k,
            **opts,
        )

    def __getattr__(self, name: str) -> object:
        return module_attr(name, globals())


sys.modules[__name__].__class__ = _EnnModule
enn: types.ModuleType = sys.modules[__name__]

__all__ = [
    "Affine",
    "DiagonalMetric",
    "DistanceMetric",
    "ENNNormal",
    "ENNParams",
    "ENNState",
    "ENNSurrogate",
    "Log",
    "MetricLearning",
    "NeighborIndex",
    "Periodic",
    "PosteriorFlags",
    "Simplex",
    "Space",
    "Stiefel",
    "Storage",
    "SurrogateFit",
    "append",
    "calibrate",
    "enn",
    "enn_init",
    "ensure_sync",
    "fit",
    "init",
    "mk_enn",
    "persist_index",
    "posterior",
    "sample",
    "stein",
    "with_geometry",
]
