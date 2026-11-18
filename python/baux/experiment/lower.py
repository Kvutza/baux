"""Pure lowering of typed Python experiment specs into `baux.manifest.v1` IR."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from .facets import MANIFEST_SCHEMA
from .lower_ir import dev_name, fuse_ir, lower_opt, manif_ir, morbo_ir, ocean_ir
from .models import _HardcamlBase, _OcamlBase, _PretrainBase, _StudyBase
from .recipe import Arm, TaskSpec
from .tasks import FuseTask, OceanTask
from .workloads import FlowModel, FlowWorkload, MatvecShape, MatvecWorkload


def dump_json(payload: Mapping[str, object]) -> str:
    """Serialize a canonical deterministic JSON manifest."""
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _seal(
    body: Mapping[str, object], provenance: Mapping[str, object] | None = None
) -> dict[str, object]:
    core: dict[str, object] = {
        k: v for k, v in body.items() if k not in ("digest", "provenance")
    }
    core["schema"] = MANIFEST_SCHEMA
    canon = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(b"baux.manifest.v1\0" + canon).hexdigest()
    out = dict(core)
    out["digest"] = digest
    if provenance is not None:
        out["provenance"] = dict(provenance)
    return out


def _pystudy(
    spec: _StudyBase, provenance: Mapping[str, object] | None
) -> dict[str, object]:
    return _seal(
        {
            "kind": "python-study",
            "tasks": [t.name for t in spec.tasks],
            "arms": [
                {
                    "name": a.name,
                    "baseline": a.baseline,
                    "factors": [list(f) for f in a.factors],
                    "config": repr(a.opt.config),
                    "manifold": repr(a.opt.manifold),
                }
                for a in spec.arms
            ],
            "rounds": spec.rounds,
            "repetitions": spec.reps,
            "device": spec.device,
            "rungs": list(spec.rungs),
            "seed": spec.seed,
        },
        provenance=provenance,
    )


def _studycell(
    spec: _StudyBase,
    task_spec: TaskSpec,
    arm_spec: Arm,
    device_mode: str,
    multi_env: bool,
) -> dict[str, object]:
    cell_id = f"{task_spec.name}__{arm_spec.name}" if multi_env else arm_spec.name
    leaf: dict[str, object] = {
        "version": 4,
        "experiment": task_spec.kind,
        "backend": device_mode,
        "rounds": spec.rounds,
        "repetitions": spec.reps,
        "optimizer": lower_opt(
            arm_spec.opt, resident_metal=device_mode == "resident-metal"
        ),
    }
    if isinstance(task_spec.payload, OceanTask):
        leaf["ocean"] = ocean_ir(task_spec.payload)
    elif isinstance(task_spec.payload, FuseTask):
        leaf["fuse"] = fuse_ir(task_spec.payload)
    if arm_spec.opt.morbo is not None:
        leaf["morbo"] = morbo_ir(arm_spec.opt.morbo)
    if arm_spec.opt.manifold is not None:
        leaf["manifold"] = manif_ir(arm_spec.opt.manifold)
    return {
        "env_id": task_spec.name,
        "arm_id": arm_spec.name,
        "cell_id": cell_id,
        "baseline": arm_spec.baseline,
        "factors": [[k, v] for k, v in arm_spec.factors],
        "experiment": task_spec.kind,
        "rounds": spec.rounds,
        "repetitions": spec.reps,
        "value": leaf,
    }


def lower_study(
    spec: _StudyBase, *, provenance: Mapping[str, object] | None = None
) -> dict[str, object]:
    """Lower a `StudySpec` into a canonical `baux.manifest.v1` JSON manifest."""
    if any(t.kind == "python" for t in spec.tasks):
        return _pystudy(spec, provenance)
    device_mode = dev_name(spec.device)
    multi_env = len({t.name for t in spec.tasks}) > 1
    cells = [
        _studycell(spec, t, a, device_mode, multi_env)
        for t in spec.tasks
        for a in spec.arms
    ]
    return _seal(
        {
            "kind": "study",
            "study": {
                "is_multi": len(cells) > 1,
                "rungs": list(spec.rungs),
                "seed": spec.seed,
                "cells": cells,
            },
        },
        provenance=provenance,
    )


def lower_pretrain(
    spec: _PretrainBase, *, provenance: Mapping[str, object] | None = None
) -> dict[str, object]:
    """Lower a `PretrainSpec` into its canonical `baux.manifest.v1` JSON manifest."""
    doc: dict[str, object] = {
        "version": 4,
        "experiment": "pretrain",
        "model": spec.model,
        "recipe": spec.recipe,
        "objective": spec.objective,
        "window-tokens": spec.window,
        "rounds": spec.rounds,
        "repetitions": spec.reps,
        "round-target-ms": spec.target_ms,
    }
    if spec.check_every is not None:
        doc["check-interval"] = spec.check_every
    if spec.trace:
        doc["trace"] = True
    if spec.stage_samples is not None:
        doc["stage-samples"] = spec.stage_samples
    doc["optimizer"] = lower_opt(spec.opt, resident_metal=True)
    return _seal(
        {
            "kind": "pretrain",
            "device": spec.device,
            "spec": doc,
        },
        provenance=provenance,
    )


def _matvecir(m: MatvecWorkload) -> dict[str, object]:
    def _sh(s: MatvecShape) -> dict[str, int]:
        return {"rows": s.rows, "cols": s.cols}

    return {
        "shapes": [_sh(s) for s in m.shapes],
        "banks": list(m.banks),
        "queues": list(m.queues),
        "samples": m.samples,
        "ready-periods": list(m.ready_periods),
        "ready-cycles": list(m.ready_cycles),
        "initial-stalls": list(m.initial_stalls),
        "load-gaps": list(m.load_gaps),
    }


def _flowir(f: FlowWorkload) -> dict[str, object]:
    def _mod(m: FlowModel) -> dict[str, int]:
        return {
            "levels": m.levels,
            "steps": m.steps,
            "width": m.width,
            "depth": m.depth,
            "heads": m.heads,
            "expansion": m.expansion,
        }

    out: dict[str, object] = {
        "models": [_mod(m) for m in f.models],
        "banks": list(f.banks),
        "queues": list(f.queues),
        "samples": f.samples,
        "backend": f.backend,
        "ready-period": f.ready_period,
        "initial-seed": f.initial_seed,
        "radius": f.radius,
        "solver": f.solver,
        "solver-steps": f.solver_steps,
        "guidance": f.guidance,
    }
    if f.rollout_windows is not None:
        out["rollout-windows"] = f.rollout_windows
    if f.dataset is not None:
        out["dataset"] = f.dataset
    if f.checkpoint is not None:
        out["checkpoint"] = f.checkpoint
    return out


def lower_hardcaml(
    spec: _HardcamlBase, *, provenance: Mapping[str, object] | None = None
) -> dict[str, object]:
    """Lower a `HardcamlSpec` into its canonical `baux.manifest.v1` JSON manifest."""
    body: dict[str, object] = {
        "version": 1,
        "experiment": spec.experiment,
        "seeds": list(spec.seeds),
        "budgets": list(spec.budgets),
        "methods": list(spec.methods),
        "bits": list(spec.bits),
        "lanes": list(spec.lanes),
        "pipelines": list(spec.pipelines),
        "target-seeds": list(spec.target_seeds),
        "inner-evaluations": spec.inner_evaluations,
        "cycle-budget": spec.cycle_budget,
        "cache-capacity": spec.cache_capacity,
        "workers": spec.workers,
        "inner": lower_opt(spec.inner),
        "outer": lower_opt(spec.outer),
    }
    if spec.dimensions:
        body["dimensions"] = list(spec.dimensions)
    if spec.matrix is not None:
        body["matrix"] = _matvecir(spec.matrix)
    if spec.flow is not None:
        body["flow"] = _flowir(spec.flow)
    return _seal({"kind": "hardcaml", "spec": body}, provenance=provenance)


def lower_ocaml(
    spec: _OcamlBase, *, provenance: Mapping[str, object] | None = None
) -> dict[str, object]:
    """Lower an `OcamlSpec` into its canonical `baux.manifest.v1` JSON manifest."""
    version = 2 if spec.experiment == "oxcaml-catalogue" else 1
    body: dict[str, object] = {
        "version": version,
        "experiment": spec.experiment,
    }
    if spec.samples is not None:
        body["samples"] = spec.samples
    if spec.dimensions:
        body["dimensions"] = list(spec.dimensions)
    if spec.bits:
        body["bits"] = list(spec.bits)
    if spec.lanes:
        body["lanes"] = list(spec.lanes)
    if spec.pipelines:
        body["pipelines"] = list(spec.pipelines)
    if spec.error_budget is not None:
        body["error-budget"] = spec.error_budget
    if spec.bit_budget is not None:
        body["bit-budget"] = spec.bit_budget
    return _seal({"kind": "ocaml", "spec": body}, provenance=provenance)


__all__ = [
    "dump_json",
    "lower_hardcaml",
    "lower_ocaml",
    "lower_opt",
    "lower_pretrain",
    "lower_study",
]
