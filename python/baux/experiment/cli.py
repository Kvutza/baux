"""CLI parsing, spec resolution, runner command building, and JSON decoding."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TypedDict, cast

import click

from .diff import apply_overrides
from .reports import PlanRow
from .results import ArmSummary, PairedReport, RunResult
from .spec import ExperimentSpec, PretrainSpec, StudySpec

_IGNORE_PROGS = frozenset(
    ("", "-c", "-m", "pytest", "py.test", "ipykernel_launcher.py")
)


class StudyOpts(TypedDict, total=False):
    """Additional keyword arguments for `baux.study`."""

    rungs: Sequence[int]
    jobs: int | None
    allow_duplicates: bool


class RunOpts(TypedDict, total=False):
    """Additional keyword arguments for `baux.run`."""

    device: str | None
    rounds: int | None
    reps: int | None
    jobs: int | None
    seed: int | None
    arms: Sequence[str] | None
    tasks: Sequence[str] | None
    overrides: Sequence[str] | None
    freeze: bool


class HistoryOpts(TypedDict, total=False):
    """Additional keyword arguments for `baux.history`."""

    reindex: bool
    diff: bool
    serve: int | None


class EffOpts(TypedDict):
    """Resolved runtime flags merged from CLI args and keyword arguments."""

    plan: bool
    diff: bool
    plot: bool
    freeze: bool
    device: str | None
    rounds: int | None
    reps: int | None
    jobs: int | None
    seed: int | None
    arms: tuple[str, ...]
    tasks: tuple[str, ...]
    overrides: list[str]
    out: Path | None


def cli_args(argv: Sequence[str] | None) -> list[str]:
    """Resolve CLI tokens from explicit `argv` or `sys.argv`, skipping test runners."""
    if argv is not None:
        return list(argv)
    if not sys.argv:
        return []
    prog_path = Path(sys.argv[0])
    prog = prog_path.name
    is_pytest_main = prog == "__main__.py" and (
        "pytest" in sys.modules or prog_path.parent.name in ("pytest", "unittest")
    )
    if (
        prog in _IGNORE_PROGS
        or is_pytest_main
        or ("pytest" in sys.modules and "pytest" in prog)
    ):
        return []
    return list(sys.argv[1:])


_PARAMS: list[click.Parameter] = [
    click.Argument(["overrides"], nargs=-1, type=str),
    click.Option(["--plan"], is_flag=True, default=None),
    click.Option(["--diff"], is_flag=True, default=None),
    click.Option(["--plot"], is_flag=True, default=None),
    click.Option(["--freeze"], is_flag=True, default=False),
    click.Option(["--device"], default=None),
    click.Option(["--rounds"], type=int, default=None),
    click.Option(["--reps", "--repetitions", "reps"], type=int, default=None),
    click.Option(["--jobs"], type=int, default=None),
    click.Option(["--seed"], type=int, default=None),
    click.Option(["--arms"], default=None),
    click.Option(["--tasks"], default=None),
    click.Option(["--out"], default=None),
]


def build_cmd(callback: Callable[..., object]) -> click.Command:
    """Construct the Click command for experiment execution scripts."""
    return click.Command(
        name=Path(sys.argv[0]).name if sys.argv else "experiment.py",
        params=_PARAMS,
        callback=callback,
        help=(
            "Execute, inspect, or slice a baux experiment specification. "
            "Supports 'key.subkey=value' positional overrides."
        ),
    )


def split_csv(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize a comma-separated string or sequence into stripped tokens."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        return tuple(s.strip() for s in raw.split(",") if s.strip())
    return tuple(str(s).strip() for s in raw if str(s).strip())


def _optint(val: object) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def _optstr(val: object) -> str | None:
    return str(val) if isinstance(val, str) else None


def _boolopt(
    parsed: Mapping[str, object], explicit: Mapping[str, object], key: str
) -> bool:
    val = explicit.get(key)
    return bool(parsed.get(key)) if val is None else bool(val)


def _csvopt(raw: object) -> tuple[str, ...]:
    return split_csv(raw if isinstance(raw, (str, Sequence)) else None)


def _strovr(raw: object) -> list[str]:
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        return [str(x) for x in raw]
    return []


def resolve_opts(
    parsed: Mapping[str, object],
    explicit: Mapping[str, object],
) -> EffOpts:
    """Merge explicit Python keyword arguments over parsed CLI defaults."""

    def pick(k: str) -> object:
        return explicit[k] if explicit.get(k) is not None else parsed.get(k)

    raw_out = pick("out")
    return {
        "plan": _boolopt(parsed, explicit, "plan"),
        "diff": _boolopt(parsed, explicit, "diff"),
        "plot": _boolopt(parsed, explicit, "plot"),
        "freeze": bool(explicit.get("freeze", False) or parsed.get("freeze", False)),
        "device": _optstr(pick("device")),
        "rounds": _optint(pick("rounds")),
        "reps": _optint(pick("reps")),
        "jobs": _optint(pick("jobs")),
        "seed": _optint(pick("seed")),
        "arms": _csvopt(pick("arms")),
        "tasks": _csvopt(pick("tasks")),
        "overrides": [
            *_strovr(parsed.get("overrides")),
            *_strovr(explicit.get("overrides")),
        ],
        "out": Path(raw_out) if isinstance(raw_out, (str, Path)) else None,
    }


def apply_spec(spec: ExperimentSpec, eff: EffOpts) -> ExperimentSpec:
    """Apply CLI/keyword overrides and task/arm filters to `spec`."""
    out = apply_overrides(spec, eff["overrides"]) if eff["overrides"] else spec
    if isinstance(out, StudySpec):
        out = replace(
            out,
            device=eff["device"] if eff["device"] is not None else out.device,
            rounds=eff["rounds"] if eff["rounds"] is not None else out.rounds,
            reps=eff["reps"] if eff["reps"] is not None else out.reps,
            jobs=eff["jobs"] if eff["jobs"] is not None else out.jobs,
            seed=eff["seed"] if eff["seed"] is not None else out.seed,
        )
        if eff["arms"] or eff["tasks"]:
            return out.filter(arms=eff["arms"], tasks=eff["tasks"])
        return out
    if isinstance(out, PretrainSpec):
        return replace(
            out,
            device=eff["device"] if eff["device"] is not None else out.device,
            rounds=eff["rounds"] if eff["rounds"] is not None else out.rounds,
            reps=eff["reps"] if eff["reps"] is not None else out.reps,
        )
    return out


def _asfloat(val: object) -> float:
    return float(cast("int | float", val))


def _asint(val: object) -> int:
    return int(cast("int | float", val))


def _decodearm(a: Mapping[str, object]) -> ArmSummary:
    return ArmSummary(
        cell_id=str(a["cell_id"]),
        arm_id=str(a["arm_id"]),
        baseline=bool(a["baseline"]),
        n_seeds=_asint(a["n_seeds"]),
        init_mean=_asfloat(a["init_mean"]),
        init_sem=_asfloat(a["init_sem"]),
        loss_mean=_asfloat(a["loss_mean"]),
        loss_sem=_asfloat(a["loss_sem"]),
        loss_median=_asfloat(a["loss_median"]),
        loss_iqr=_asfloat(a["loss_iqr"]),
        best_loss=_asfloat(a["best_seed_loss"]),
        delta_mean=_asfloat(a["delta_vs_base_mean"]),
        delta_sem=_asfloat(a["delta_vs_base_sem"]),
        wins=_asint(a["wins"]),
        ties=_asint(a["ties"]),
        losses=_asint(a["losses"]),
        p_raw=_asfloat(a["p_raw"]),
        p_holm=_asfloat(a["p_holm"]),
    )


def decode_report(raw: Mapping[str, object]) -> PairedReport:
    """Decode one `PairedReport` JSON entry returned by `baux-runner`."""
    reps_raw = raw.get("common_reps", ())
    arms_raw = raw.get("arms", ())
    return PairedReport(
        env_id=str(raw["env_id"]),
        horizon=_asint(raw["horizon"]),
        common_reps=tuple(_asint(r) for r in reps_raw)
        if isinstance(reps_raw, Sequence)
        else (),
        init_drift=_asfloat(raw["max_paired_init_drift"]),
        baseline_id=str(raw["baseline_cell_id"]),
        arms=tuple(_decodearm(a) for a in arms_raw if isinstance(a, Mapping))
        if isinstance(arms_raw, Sequence)
        else (),
    )


def _decodeplan(payload: Mapping[str, object], frozen: dict[str, object]) -> RunResult:
    plan_obj = payload.get("plan")
    raw_rows = plan_obj.get("rows", ()) if isinstance(plan_obj, Mapping) else ()
    rows = (
        tuple(
            PlanRow(
                cell_id=str(r["cell_id"]),
                reps=_asint(r["reps"]),
                cutoff=_asint(r["cutoff"]),
                resume=_asint(r["resume"]),
                cold=_asint(r["cold"]),
            )
            for r in raw_rows
            if isinstance(r, Mapping)
        )
        if isinstance(raw_rows, Sequence)
        else ()
    )
    return RunResult(kind="plan", plan=rows, frozen=frozen)


def decode_result(
    payload: Mapping[str, object], frozen: dict[str, object]
) -> RunResult:
    """Decode a `baux-runner exec --json-out` payload into a `RunResult`."""
    raw_kind = payload.get("kind")
    if not isinstance(raw_kind, str) or not raw_kind:
        raise ValueError("baux-runner exec result is missing a `kind` field")
    kind = raw_kind
    if kind == "plan":
        return _decodeplan(payload, frozen)
    if kind == "study":
        runs_raw = payload.get("runs", ())
        runs = (
            [e for e in runs_raw if isinstance(e, Mapping)]
            if isinstance(runs_raw, Sequence)
            else []
        )
        reports = tuple(
            decode_report(e["report"])
            for e in runs
            if isinstance(e.get("report"), Mapping)
        )
        run_dirs = tuple(str(e["run_dir"]) for e in runs if "run_dir" in e)
        plots: list[str] = []
        for e in runs:
            ep = e.get("plots", ())
            if isinstance(ep, Sequence) and not isinstance(ep, str):
                plots.extend(str(p) for p in ep)
        return RunResult(
            kind="study",
            reports=reports,
            run_dirs=run_dirs,
            plots=tuple(plots),
            frozen=frozen,
        )
    out_dir = payload.get("output")
    return RunResult(
        kind=kind, run_dirs=(str(out_dir),) if out_dir else (), frozen=frozen
    )


def exec_cmd(
    runner: Path,
    manifest_path: Path,
    result_path: Path,
    eff_spec: ExperimentSpec,
    eff: EffOpts,
) -> list[str]:
    """Assemble the `baux-runner exec` command line."""
    cmd = [str(runner), "exec", str(manifest_path), "--json-out", str(result_path)]
    if eff["plan"]:
        cmd.append("--plan")
    if eff["plot"]:
        cmd.append("--plot")
    if eff["rounds"] is not None:
        cmd.extend(["--rounds", str(eff["rounds"])])
    if eff["reps"] is not None:
        cmd.extend(["--repetitions", str(eff["reps"])])
    jobs = (
        eff["jobs"]
        if eff["jobs"] is not None
        else (eff_spec.jobs if isinstance(eff_spec, StudySpec) else None)
    )
    if jobs is not None:
        cmd.extend(["--jobs", str(jobs)])
    if isinstance(eff_spec, StudySpec) and eff_spec.seed != 0:
        cmd.extend(["--seed", str(eff_spec.seed)])
    dev = (
        eff["device"]
        if eff["device"] is not None
        else (eff_spec.device if isinstance(eff_spec, PretrainSpec) else None)
    )
    if dev is not None:
        cmd.extend(["--device", dev])
    if eff["out"] is not None:
        cmd.extend(["--out", str(eff["out"])])
    return cmd


def _readreport(
    rpt_path: Path, task: str | None, optimizer: str | None
) -> dict[str, object] | None:
    try:
        rpt = json.loads(rpt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(rpt, dict):
        return None
    env_id = str(rpt.get("env_id", rpt_path.parent.name))
    if task is not None and task not in env_id:
        return None
    arms = rpt.get("arms", [])
    arm_list = (
        [a for a in arms if isinstance(a, Mapping)] if isinstance(arms, list) else []
    )
    if optimizer is not None and not any(
        optimizer in str(a.get("arm_id", "")) for a in arm_list
    ):
        return None
    return {
        "run_dir": str(rpt_path.parent),
        "env_id": env_id,
        "horizon": rpt.get("horizon", 0),
        "arms": [a.get("arm_id", "") for a in arm_list],
    }


def _mtime(path: Path) -> float:
    return path.stat().st_mtime


def _scanreports(
    runs_dir: Path, task: str | None, optimizer: str | None, limit: int
) -> list[dict[str, object]]:
    if not runs_dir.is_dir():
        return []
    reports = sorted(runs_dir.rglob("report.json"), key=_mtime, reverse=True)
    items: list[dict[str, object]] = []
    for rpt_path in reports:
        row = _readreport(rpt_path, task, optimizer)
        if row is None:
            continue
        items.append(row)
        if len(items) >= int(limit):
            break
    return items


def local_history(
    root: Path,
    *,
    task: str | None,
    optimizer: str | None,
    limit: int,
    as_json: bool,
) -> dict[str, object] | None:
    """Fallback run-catalogue reader scanning `.cache/baux/runs/**/report.json`."""
    items = _scanreports(root / ".cache" / "baux" / "runs", task, optimizer, limit)
    if as_json:
        return {"runs": items}
    for row in items:
        print(f"{row['env_id']}  horizon={row['horizon']}  {row['run_dir']}")
    return None


def history_cmd(runner: Path, opts: Mapping[str, object]) -> list[str]:
    """Assemble the `baux-runner history` command line."""
    cmd = [str(runner), "history", "--limit", str(_asint(opts["limit"]))]
    for flag, key in (
        ("--since", "since"),
        ("--until", "until"),
        ("--task", "task"),
        ("--optimizer", "optimizer"),
    ):
        if opts.get(key) is not None:
            cmd.extend([flag, str(opts[key])])
    if opts.get("reindex"):
        cmd.append("--reindex")
    if opts.get("diff"):
        cmd.append("--diff")
    if opts.get("serve") is not None:
        cmd.extend(["--serve", str(_asint(opts["serve"]))])
    if opts.get("as_json"):
        cmd.append("--json")
    return cmd
