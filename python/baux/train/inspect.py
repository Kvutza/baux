"""Structured per-group stage inspection types for `State.stage_policy`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from .policy import GuardTx, ProxKind, ProxTx


@dataclass(frozen=True)
class GroupStage:
    """Resolved orthogonal stage breakdown for one parameter group."""

    name: str
    mom: str
    metric: str
    spectral: str
    post: str
    lr: float
    decay: float


@dataclass(frozen=True)
class StagePolicy:
    """Machine-reported resolved optimizer stages, guard, and prox policy."""

    groups: tuple[GroupStage, ...]
    guard: GuardTx
    prox: ProxTx

    def group(self, name: str) -> GroupStage:
        """Look up a parameter group (`trunk`, `experts`, `embed`, or `norms`)."""
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"unknown parameter group {name!r}")

    @property
    def trunk(self) -> GroupStage:
        """Resolved stage tuple for the trunk matrix group."""
        return self.group("trunk")

    @property
    def experts(self) -> GroupStage | None:
        """Resolved stage tuple for the routed MoE experts group, if present."""
        for g in self.groups:
            if g.name == "experts":
                return g
        return None

    @property
    def embed(self) -> GroupStage:
        """Resolved stage tuple for the embedding group."""
        return self.group("embed")

    @property
    def norms(self) -> GroupStage:
        """Resolved stage tuple for the norm/site group."""
        return self.group("norms")


def parse_stages(
    raw: tuple[
        list[tuple[str, str, str, str, str, float, float]],
        tuple[float, float, float],
        tuple[str, float, float, float],
    ],
) -> StagePolicy:
    """Decode Rust `Arena.stage_policy()` into a typed `StagePolicy`."""
    rows, (gb, gs, gf), (pk, pg, pgp, pt) = raw
    groups = tuple(
        GroupStage(
            name=str(n),
            mom=str(mo),
            metric=str(me),
            spectral=str(sp),
            post=str(po),
            lr=float(lr),
            decay=float(dec),
        )
        for n, mo, me, sp, po, lr, dec in rows
    )
    prox_kind = cast("ProxKind", str(pk))
    prox = (
        ProxTx("none")
        if prox_kind == "none"
        else ProxTx(prox_kind, gamma=float(pg), gp=float(pgp), tau=float(pt))
    )
    return StagePolicy(
        groups=groups,
        guard=GuardTx(beta=float(gb), spike=float(gs), floor=float(gf)),
        prox=prox,
    )


__all__ = ["GroupStage", "StagePolicy", "parse_stages"]
