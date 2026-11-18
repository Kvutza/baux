"""Structural IR diffing (`fdl.diff`), confounder auditing, and dot-path overrides."""

from __future__ import annotations

import dataclasses
import difflib
import json
from collections.abc import Mapping, Sequence
from typing import cast

from ..config.encode import encode
from .facets import SurrogateOpts
from .lower_ir import lower_opt
from .models import _StudyBase
from .recipe import Arm, Recipe
from .reports import ArmDiff, DiffItem, StudyDiff

_BOOL_TRUE = frozenset(("1", "true", "yes", "on"))
_BOOL_FALSE = frozenset(("0", "false", "no", "off"))


def _numcompat(a: object, b: object) -> bool:
    return (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    )


def _walkdict(
    prefix: str,
    base: Mapping[str, object],
    var: Mapping[str, object],
    out: list[DiffItem],
) -> None:
    for k in sorted(set(base.keys()) | set(var.keys())):
        sub = f"{prefix}.{k}" if prefix else str(k)
        if k not in base:
            out.append(DiffItem(sub, "<absent>", var[k]))
        elif k not in var:
            out.append(DiffItem(sub, base[k], "<absent>"))
        else:
            _walkdiff(sub, base[k], var[k], out)


def _walkdiff(prefix: str, base: object, var: object, out: list[DiffItem]) -> None:
    if type(base) is not type(var) and not _numcompat(base, var):
        if base != var:
            out.append(DiffItem(prefix or "<root>", base, var))
        return
    if isinstance(base, Mapping) and isinstance(var, Mapping):
        _walkdict(prefix, base, var, out)
        return
    if base != var:
        out.append(DiffItem(prefix or "<root>", base, var))


def diff_trees(
    base: Mapping[str, object], var: Mapping[str, object]
) -> tuple[DiffItem, ...]:
    """Compute sorted minimal leaf-level differences between two IR dictionaries."""
    items: list[DiffItem] = []
    _walkdiff("", base, var, items)
    return tuple(items)


def _armir(spec: _StudyBase, arm_obj: Arm) -> dict[str, object]:
    if any(t.kind == "python" for t in spec.tasks):
        raw = encode(arm_obj.opt.config)
        ir: dict[str, object] = json.loads(
            json.dumps(raw, sort_keys=True, default=repr)
        )
        if arm_obj.opt.manifold is not None:
            ir["manifold"] = dataclasses.asdict(arm_obj.opt.manifold)
        return ir
    resident = spec.device.strip().lower() in ("metal", "resident-metal")
    ir = {"optimizer": lower_opt(arm_obj.opt, resident_metal=resident)}
    if arm_obj.opt.morbo is not None:
        ir["morbo"] = dataclasses.asdict(arm_obj.opt.morbo)
    if arm_obj.opt.manifold is not None:
        ir["manifold"] = dataclasses.asdict(arm_obj.opt.manifold)
    return ir


def _taskdups(
    task_name: str,
    arm_irs: list[tuple[Arm, dict[str, object]]],
    duplicates: list[tuple[str, str, str]],
    warns: list[str],
) -> None:
    seen: dict[str, str] = {}
    for a, ir in arm_irs:
        canon = json.dumps(ir, sort_keys=True)
        if canon in seen:
            prev = seen[canon]
            duplicates.append((task_name, prev, a.name))
            warns.append(
                f"[{task_name}] arms {prev!r} and {a.name!r} lower to identical "
                "optimizer IR (no-op ablation)"
            )
        else:
            seen[canon] = a.name


def _finddups(
    spec: _StudyBase, arm_irs: list[tuple[Arm, dict[str, object]]]
) -> tuple[list[tuple[str, str, str]], list[str]]:
    duplicates: list[tuple[str, str, str]] = []
    warns: list[str] = []
    for t in spec.tasks:
        _taskdups(t.name, arm_irs, duplicates, warns)
    return duplicates, warns


def _armwarns(arm_obj: Arm, base_arm: Arm, is_py: bool) -> tuple[str, ...]:
    if arm_obj.name == base_arm.name:
        return ()
    warns: list[str] = []
    base_init = base_arm.opt.config.init.num_init
    arm_init = arm_obj.opt.config.init.num_init
    if is_py and arm_init != base_init:
        warns.append(
            f"init.num_init={arm_init} differs from baseline ({base_init}); "
            "warmup budget mismatch may confound comparisons"
        )
    if (
        not is_py
        and (arm_obj.opt.arms or 1) != (base_arm.opt.arms or 1)
        and "arms" not in {k for k, _ in arm_obj.factors}
    ):
        warns.append(
            f"arms={arm_obj.opt.arms or 1} differs from baseline "
            f"({base_arm.opt.arms or 1}) per-round evaluation budget"
        )
    return tuple(warns)


def study_diff(spec: _StudyBase) -> StudyDiff:
    """Compute per-arm structural diffs vs baseline and audit control confounders."""
    base_idx = next((i for i, a in enumerate(spec.arms) if a.baseline), 0)
    base_arm = spec.arms[base_idx]
    base_ir = _armir(spec, base_arm)
    is_py = any(t.kind == "python" for t in spec.tasks)
    arm_irs = [(a, _armir(spec, a)) for a in spec.arms]
    duplicates, study_warns = _finddups(spec, arm_irs)
    entries = [
        ArmDiff(
            env_id=t.name,
            arm_id=a.name,
            baseline_id=base_arm.name,
            changes=() if a.name == base_arm.name else diff_trees(base_ir, ir),
            warnings=_armwarns(a, base_arm, is_py),
        )
        for t in spec.tasks
        for a, ir in arm_irs
    ]
    return StudyDiff(
        entries=tuple(entries),
        warnings=tuple(study_warns),
        duplicates=tuple(duplicates),
    )


def format_diff(diff: StudyDiff) -> str:
    """Format a `StudyDiff` into a concise structural diff and audit report."""
    lines = ["\nStudy Structural Diff & Control Audit:", "-" * 78]
    seen_envs: set[str] = set()
    for entry in diff.entries:
        if entry.env_id not in seen_envs:
            seen_envs.add(entry.env_id)
            lines.append(f"Task: {entry.env_id} (baseline: {entry.baseline_id})")
        if entry.arm_id == entry.baseline_id:
            lines.append(f"  * {entry.arm_id} [baseline]")
            continue
        lines.append(f"  * {entry.arm_id} vs {entry.baseline_id}:")
        if not entry.changes:
            lines.append("      (identical to baseline!)")
        lines.extend(
            f"      {c.path}: {c.baseline!r} -> {c.variant!r}" for c in entry.changes
        )
        lines.extend(f"      [control-warn] {w}" for w in entry.warnings)
    if diff.warnings:
        lines.append("-" * 78)
        lines.extend(f"  [audit-warn] {w}" for w in diff.warnings)
    lines.append("-" * 78 + "\n")
    return "\n".join(lines)


def _parsebool(text: str, raw: str, field_name: str) -> bool:
    low = text.lower()
    if low in _BOOL_TRUE:
        return True
    if low in _BOOL_FALSE:
        return False
    raise ValueError(f"invalid bool for {field_name!r}: {raw!r}")


def _parseint(text: str) -> int:
    return int(text.replace("_", ""))


def _parsetuple(text: str, current: tuple[object, ...]) -> tuple[object, ...]:
    if not text:
        return ()
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if current and isinstance(current[0], bool):
        return tuple(_parsebool(p, text, "tuple") for p in parts)
    if current and isinstance(current[0], float):
        return tuple(float(p) for p in parts)
    if current and isinstance(current[0], str):
        return tuple(parts)
    return tuple(_parseint(p) for p in parts)


def _parsenone(text: str) -> object:
    if text.lower() == "none":
        return None
    for caster in (_parseint, float):
        try:
            return caster(text)
        except ValueError:
            continue
    return text


def _parseval(raw: str, current: object, field_name: str) -> object:
    text = raw.strip()
    if isinstance(current, bool):
        return _parsebool(text, raw, field_name)
    if isinstance(current, int):
        return _parseint(text)
    if isinstance(current, float):
        return float(text)
    if isinstance(current, tuple):
        return _parsetuple(text, current)
    return _parsenone(text) if current is None else text


def _setpath(obj: object, parts: Sequence[str], raw_val: str) -> object:
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise ValueError(f"cannot traverse non-dataclass {type(obj).__name__}")
    head = parts[0].replace("-", "_")
    fields = {f.name: f for f in dataclasses.fields(obj)}

    if isinstance(obj, Recipe) and head == "surrogate" and obj.surrogate is None:
        obj = dataclasses.replace(obj, surrogate=SurrogateOpts())

    if head not in fields:
        close = difflib.get_close_matches(head, list(fields.keys()), n=2, cutoff=0.5)
        hint = (
            f"; did you mean {close[0]!r}?" if close else f"; valid: {sorted(fields)}"
        )
        raise ValueError(
            f"unknown override field {parts[0]!r} on {type(obj).__name__}{hint}"
        )

    cur = getattr(obj, head)
    if len(parts) == 1:
        return dataclasses.replace(obj, **{head: _parseval(raw_val, cur, head)})
    return dataclasses.replace(obj, **{head: _setpath(cur, parts[1:], raw_val)})


def _overridearm(
    spec: _StudyBase, target: str, tail: list[str], rhs: str, token: str
) -> _StudyBase:
    if not any(a.name == target for a in spec.arms):
        known = [a.name for a in spec.arms]
        raise ValueError(f"unknown arm {target!r} in {token!r}; available: {known}")
    updated = tuple(
        cast("Arm", _setpath(a, tail, rhs)) if a.name == target else a
        for a in spec.arms
    )
    return dataclasses.replace(spec, arms=updated)


def apply_overrides[T](spec: T, overrides: Sequence[str]) -> T:
    """Apply validated `key.subkey=value` CLI overrides to an `ExperimentSpec`."""
    out = spec
    for token in overrides:
        if "=" not in token or token.startswith("-"):
            raise ValueError(
                f"invalid override {token!r}; expected 'field=value' or '--flag'"
            )
        lhs, rhs = token.split("=", 1)
        parts = [p.strip() for p in lhs.strip().split(".") if p.strip()]
        if not parts:
            raise ValueError(f"empty override path in {token!r}")
        if isinstance(out, _StudyBase) and len(parts) >= 3 and parts[0] == "arms":
            out = cast("T", _overridearm(out, parts[1], parts[2:], rhs, token))
        else:
            out = cast("T", _setpath(out, parts, rhs))
    return out
