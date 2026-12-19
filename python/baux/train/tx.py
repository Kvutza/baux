"""Optax-modeled composable transform chaining (`chain`, `OptSpec`, `|`)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import cast, overload

import numpy as np

from .credit import Backprop, CreditTx, Eki, Kacz
from .groups import (
    EmbedTx,
    GroupPartition,
    HeadTx,
    NormTx,
    apply_head,
)
from .matrix import MatrixTx
from .optim import Schedule, warmup_decay
from .policy import GuardTx, LrTx, PostTx, ProxTx
from .stages import MetricTx, MomTx, SpectralTx

MatStep = MomTx | MetricTx | SpectralTx | MatrixTx | PostTx | LrTx
HeadStep = HeadTx | MomTx | PostTx | LrTx
EmbedStep = EmbedTx | HeadTx | MomTx | PostTx | LrTx
NormStep = NormTx | HeadTx | MomTx | PostTx | LrTx
GroupStep = (
    MomTx | MetricTx | SpectralTx | MatrixTx | HeadTx | EmbedTx | NormTx | PostTx | LrTx
)
TrainStep = (
    CreditTx | GroupPartition | MomTx | PostTx | LrTx | GuardTx | ProxTx | Schedule
)

_DEF_MOM = MomTx("momentum", beta=0.9)
_DEF_MET = MetricTx("identity")


def _nonneg(val: float, name: str) -> float:
    f = float(val)
    if not np.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val}")
    return f


@dataclass(frozen=True)
class OptSpec:
    """Validated, explicit composable pretraining optimizer specification."""

    credit: CreditTx
    groups: GroupPartition
    lr: float = 0.0025
    lr_embed: float = 0.008
    momentum: float = 0.9
    decay: float = 0.01
    metric_gs: bool = False
    schedule: Schedule = field(default_factory=warmup_decay)
    guard: GuardTx | None = None
    prox: ProxTx | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.credit, (Backprop, Kacz, Eki)):
            raise TypeError(f"credit must be CreditTx, got {type(self.credit)!r}")
        if not isinstance(self.groups, GroupPartition):
            raise TypeError(f"groups must be GroupPartition, got {type(self.groups)!r}")
        _nonneg(self.lr, "lr")
        _nonneg(self.lr_embed, "lr_embed")
        if not np.isfinite(self.momentum) or not (0.0 <= self.momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1), got {self.momentum}")
        _nonneg(self.decay, "decay")
        if not isinstance(self.schedule, Schedule):
            raise TypeError(f"schedule must be Schedule, got {type(self.schedule)!r}")
        if self.guard is not None and not isinstance(self.guard, GuardTx):
            raise TypeError(f"guard must be GuardTx, got {type(self.guard)!r}")
        if self.prox is not None and not isinstance(self.prox, ProxTx):
            raise TypeError(f"prox must be ProxTx, got {type(self.prox)!r}")

    def group_lrs(self) -> tuple[float, float, float, float]:
        """Return resolved `(trunk, experts, embed, norms)` learning rates."""
        g = self.groups
        tr = self.lr if g.trunk.lr is None else g.trunk.lr
        ex = tr if (g.experts is None or g.experts.lr is None) else g.experts.lr
        em = self.lr_embed if g.embed.lr is None else g.embed.lr
        nm = em if g.norms.lr is None else g.norms.lr
        return (float(tr), float(ex), float(em), float(nm))

    def __or__(self, other: TrainStep) -> OptSpec:
        """Apply a transform modifier left-to-right to produce a new `OptSpec`."""
        return _applyspec(self, other, overwrite=True)

    def __ror__(self, other: TrainStep) -> OptSpec:
        """Apply a leading transform modifier onto an `OptSpec` (`tx | spec`)."""
        return _applyspec(self, other, overwrite=True)


def _updmat(
    mat: MatrixTx,
    *,
    mom: MomTx | None = None,
    post: PostTx | None = None,
    lr: float | None = None,
    overwrite: bool = False,
) -> MatrixTx:
    out = mat
    if mom is not None and (overwrite or not out.mom_set):
        out = replace(
            out,
            mom=mom,
            tangent_proj=out.tangent_proj or mom.metric_gs,
            mom_set=True,
        )
    if post is not None:
        if post.ada_beta is not None:
            out = replace(out, ada_beta=post.ada_beta)
        if post.tangent_proj is not None:
            out = replace(out, tangent_proj=post.tangent_proj)
        if post.decay is not None and (overwrite or out.decay is None):
            out = replace(out, decay=post.decay)
    if lr is not None and (overwrite or out.lr is None):
        out = replace(out, lr=lr)
    return out


def _applylr(spec: OptSpec, step: LrTx, overwrite: bool) -> OptSpec:
    g = spec.groups
    elr = spec.lr_embed if step.lr_embed is None else step.lr_embed
    tr = _updmat(g.trunk, lr=step.lr, overwrite=overwrite)
    ex = (
        None
        if g.experts is None
        else _updmat(g.experts, lr=step.lr, overwrite=overwrite)
    )
    em = g.embed
    nm = g.norms
    if step.lr_embed is not None and (overwrite or em.lr is None):
        em = replace(em, lr=step.lr_embed)
    if step.lr_embed is not None and (overwrite or nm.lr is None):
        nm = replace(nm, lr=step.lr_embed)
    return replace(
        spec,
        lr=step.lr,
        lr_embed=elr,
        groups=GroupPartition(trunk=tr, experts=ex, embed=em, norms=nm),
    )


def _applypost(spec: OptSpec, step: PostTx, overwrite: bool) -> OptSpec:
    g = spec.groups
    tr = _updmat(g.trunk, post=step, overwrite=overwrite)
    ex = (
        None
        if g.experts is None
        else _updmat(g.experts, post=step, overwrite=overwrite)
    )
    em = g.embed
    if step.decay is not None and (overwrite or em.decay is None):
        em = replace(em, decay=step.decay)
    return replace(
        spec,
        decay=spec.decay if step.decay is None else step.decay,
        metric_gs=spec.metric_gs if step.tangent_proj is None else step.tangent_proj,
        groups=GroupPartition(trunk=tr, experts=ex, embed=em, norms=g.norms),
    )


def _applymom(spec: OptSpec, step: MomTx, overwrite: bool) -> OptSpec:
    g = spec.groups
    tr = _updmat(g.trunk, mom=step, overwrite=overwrite)
    ex = (
        None if g.experts is None else _updmat(g.experts, mom=step, overwrite=overwrite)
    )
    return replace(
        spec,
        momentum=step.beta,
        metric_gs=spec.metric_gs or step.metric_gs,
        groups=GroupPartition(trunk=tr, experts=ex, embed=g.embed, norms=g.norms),
    )


def _applyspec(spec: OptSpec, step: TrainStep, *, overwrite: bool) -> OptSpec:
    if isinstance(step, (Backprop, Kacz, Eki)):
        return replace(spec, credit=step)
    if isinstance(step, GroupPartition):
        return replace(spec, groups=step)
    if isinstance(step, MomTx):
        return _applymom(spec, step, overwrite)
    if isinstance(step, PostTx):
        return _applypost(spec, step, overwrite)
    if isinstance(step, LrTx):
        return _applylr(spec, step, overwrite)
    if isinstance(step, GuardTx):
        return replace(spec, guard=step)
    if isinstance(step, ProxTx):
        return replace(spec, prox=step)
    if isinstance(step, Schedule):
        return replace(spec, schedule=step)
    raise TypeError(f"unsupported optimizer transform step: {type(step)!r}")


def _buildhead(
    head: HeadTx | EmbedTx | NormTx, steps: tuple[object, ...]
) -> HeadTx | EmbedTx | NormTx:
    out = head
    for item in steps:
        if item is head:
            continue
        if isinstance(item, MomTx):
            if item.kind != "momentum":
                raise ValueError(f"head transform does not support {item.kind!r}")
            out = apply_head(out, beta=item.beta)
        elif isinstance(item, PostTx):
            if item.ada_beta is not None or item.tangent_proj is not None:
                raise ValueError(
                    "head transform does not support ada_scale or tangent_proj"
                )
            out = apply_head(out, decay=item.decay)
        elif isinstance(item, LrTx):
            out = apply_head(out, lr=item.lr)
        else:
            raise TypeError(f"unsupported head chain step: {type(item)!r}")
    return out


def _buildmat(steps: tuple[object, ...]) -> MatrixTx:
    mom, metric, spectral = _DEF_MOM, _DEF_MET, None
    ada, tan, decay, lr, mom_set = None, False, None, None, False
    for item in steps:
        if isinstance(item, MatrixTx):
            mom, metric, spectral = item.mom, item.metric, item.spectral
            ada, tan, decay, lr, mom_set = (
                item.ada_beta,
                item.tangent_proj,
                item.decay,
                item.lr,
                item.mom_set,
            )
        elif isinstance(item, MomTx):
            mom, mom_set, tan = item, True, tan or item.metric_gs
        elif isinstance(item, MetricTx):
            if metric.kind != "identity":
                raise ValueError(
                    f"conflicting metrics {metric.kind!r} and {item.kind!r} in chain()"
                )
            metric = item
        elif isinstance(item, SpectralTx):
            if spectral is not None:
                raise ValueError(
                    f"duplicate spectral family {spectral.kind!r} and {item.kind!r}"
                )
            spectral = item
        elif isinstance(item, PostTx):
            ada = ada if item.ada_beta is None else item.ada_beta
            tan = tan if item.tangent_proj is None else item.tangent_proj
            decay = decay if item.decay is None else item.decay
        elif isinstance(item, LrTx):
            lr = item.lr
        else:
            raise TypeError(f"unsupported matrix chain step: {type(item)!r}")
    if spectral is None:
        raise ValueError(
            "chain() requires a spectral family (e.g. polar(), block_polar()) "
            "or an explicit partition(...) / OptSpec"
        )
    if ada is None and spectral.kind == "spiked_polar" and spectral.bulk == "cut":
        ada = 0.9
    return MatrixTx(
        spectral=spectral,
        mom=mom,
        metric=metric,
        ada_beta=ada,
        tangent_proj=tan,
        decay=decay,
        lr=lr,
        mom_set=mom_set,
    )


def _istoplevel(steps: tuple[object, ...]) -> bool:
    return any(
        isinstance(
            s, (OptSpec, GroupPartition, Backprop, Kacz, Eki, GuardTx, ProxTx, Schedule)
        )
        for s in steps
    )


@overload
def chain(*steps: MatStep) -> MatrixTx: ...


@overload
def chain(*steps: HeadStep) -> HeadTx: ...


@overload
def chain(*steps: EmbedStep) -> EmbedTx | HeadTx: ...


@overload
def chain(*steps: NormStep) -> NormTx | HeadTx: ...


@overload
def chain(*steps: OptSpec | TrainStep) -> OptSpec: ...


def chain(*steps: object) -> OptSpec | MatrixTx | HeadTx | EmbedTx | NormTx:
    """Compose Optax-style transforms either per-group or into a full `OptSpec`."""
    if not steps:
        raise ValueError("chain() requires at least one transform or OptSpec")
    if not _istoplevel(steps):
        heads = [s for s in steps if isinstance(s, (HeadTx, EmbedTx, NormTx))]
        if heads:
            if len(heads) > 1:
                raise ValueError("head chain() accepts only one head transform")
            return _buildhead(heads[0], steps)
        return _buildmat(steps)
    first = steps[0]
    if isinstance(first, OptSpec):
        spec: OptSpec = first
        start, overwrite = 1, True
    else:
        groups = next((s for s in steps if isinstance(s, GroupPartition)), None)
        if groups is None:
            raise ValueError(
                "top-level chain() requires an explicit partition(...) or base OptSpec "
                "(no implicit auto defaults)"
            )
        tr_lr = 0.0025 if groups.trunk.lr is None else groups.trunk.lr
        em_lr = 0.008 if groups.embed.lr is None else groups.embed.lr
        spec = OptSpec(
            credit=Backprop(),
            groups=groups,
            lr=tr_lr,
            lr_embed=em_lr,
            momentum=groups.trunk.mom.beta,
            decay=0.01 if groups.trunk.decay is None else groups.trunk.decay,
            metric_gs=groups.trunk.tangent_proj,
        )
        start, overwrite = 0, False
    for item in steps[start:]:
        spec = (
            item
            if isinstance(item, OptSpec)
            else _applyspec(spec, cast("TrainStep", item), overwrite=overwrite)
        )
    return spec


MomentumTx = MomTx

__all__ = [
    "GroupStep",
    "MomentumTx",
    "OptSpec",
    "TrainStep",
    "chain",
]
