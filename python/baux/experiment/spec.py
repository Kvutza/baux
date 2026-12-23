"""Immutable experiment spec classes with lowering, serialization, and diff methods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .diff import study_diff
from .lower import (
    dump_json,
    lower_hardcaml,
    lower_ocaml,
    lower_pretrain,
    lower_study,
)
from .models import _HardcamlBase, _OcamlBase, _PretrainBase, _StudyBase
from .reports import StudyDiff


@dataclass(frozen=True)
class StudySpec(_StudyBase):
    """Lazy, immutable multi-task / multi-arm experiment study."""

    def freeze(
        self, *, provenance: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        """Lower this study into its canonical `baux.manifest.v1` JSON IR."""
        return lower_study(self, provenance=provenance)

    def to_json(self) -> str:
        """Serialize the canonical `baux.manifest.v1` JSON manifest."""
        return dump_json(self.freeze())

    def diff(self) -> StudyDiff:
        """Compute minimal structural diffs and experimental-control audit."""
        return study_diff(self)

    def filter(
        self,
        *,
        arms: Sequence[str] = (),
        tasks: Sequence[str] = (),
    ) -> StudySpec:
        """Return a sliced `StudySpec` preserving each task's baseline arm."""
        sel_tasks = self.tasks
        if tasks:
            known_t = [t.name for t in self.tasks]
            for req in tasks:
                if not any(t == req or req in t for t in known_t):
                    raise ValueError(
                        f"unknown task filter {req!r}; available: {known_t}"
                    )
            sel_tasks = tuple(
                t for t in self.tasks if any(t.name == r or r in t.name for r in tasks)
            )
        sel_arms = self.arms
        if arms:
            known_a = [a.name for a in self.arms]
            for req in arms:
                if req not in known_a:
                    raise ValueError(
                        f"unknown arm filter {req!r}; available: {known_a}"
                    )
            base_idx = next((i for i, a in enumerate(self.arms) if a.baseline), 0)
            keep = set(arms) | {self.arms[base_idx].name}
            sel_arms = tuple(a for a in self.arms if a.name in keep)
        return replace(self, tasks=sel_tasks, arms=sel_arms)


@dataclass(frozen=True)
class PretrainSpec(_PretrainBase):
    """Lazy, immutable native pretraining specification (Metal or CUDA)."""

    def freeze(
        self, *, provenance: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        """Lower this pretraining spec into its canonical `baux.manifest.v1` IR."""
        return lower_pretrain(self, provenance=provenance)

    def to_json(self) -> str:
        """Serialize the canonical `baux.manifest.v1` JSON manifest."""
        return dump_json(self.freeze())


@dataclass(frozen=True)
class HardcamlSpec(_HardcamlBase):
    """Closed, validated HardCaml nested hardware/weight co-optimization spec."""

    def freeze(
        self, *, provenance: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        """Lower this HardCaml spec into its canonical `baux.manifest.v1` IR."""
        return lower_hardcaml(self, provenance=provenance)

    def to_json(self) -> str:
        """Serialize the canonical `baux.manifest.v1` JSON manifest."""
        return dump_json(self.freeze())


@dataclass(frozen=True)
class OcamlSpec(_OcamlBase):
    """Closed, validated OxCaml catalogue or HardCaml distance-grid spec."""

    def freeze(
        self, *, provenance: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        """Lower this OCaml spec into its canonical `baux.manifest.v1` IR."""
        return lower_ocaml(self, provenance=provenance)

    def to_json(self) -> str:
        """Serialize the canonical `baux.manifest.v1` JSON manifest."""
        return dump_json(self.freeze())


ExperimentSpec = StudySpec | PretrainSpec | HardcamlSpec | OcamlSpec
