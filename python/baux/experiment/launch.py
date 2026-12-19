"""Execution launcher and run-catalogue bridge (`run`, `history`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Unpack, cast

import click

from . import cli
from .cli import EffOpts, HistoryOpts, RunOpts
from .diff import format_diff, study_diff
from .lower import dump_json
from .recipe import check_keys
from .results import RunResult
from .runner import _findrunner, _reporoot
from .spec import ExperimentSpec, PretrainSpec, StudySpec

_RUN_KEYS = frozenset(RunOpts.__annotations__)
_HIST_KEYS = frozenset(HistoryOpts.__annotations__)


def _recordhook(
    _root: Path, _quiet: bool
) -> Callable[[Path, bool], tuple[str, ...]] | None:
    return None


def _auditdiff(
    eff_spec: ExperimentSpec,
    frozen: dict[str, object],
    eff: EffOpts,
    quiet: bool,
) -> RunResult | None:
    if not isinstance(eff_spec, StudySpec):
        if eff["diff"]:
            raise ValueError("--diff applies only to StudySpec experiments")
        return None
    sdiff = study_diff(eff_spec)
    if eff["diff"]:
        if not quiet:
            print(format_diff(sdiff), end="")
        return RunResult(kind="diff", diff=sdiff, frozen=frozen)
    if sdiff.duplicates and not eff_spec.allow_duplicates:
        env_n, a1, a2 = sdiff.duplicates[0]
        raise ValueError(
            f"duplicate lowered arms {a1!r} and {a2!r} on task {env_n!r}; "
            "pass allow_duplicates=True on baux.study(...) if intentional"
        )
    return None


def _runpy(
    eff_spec: StudySpec,
    root: Path,
    frozen: dict[str, object],
    eff: EffOpts,
    quiet: bool,
) -> RunResult:
    if not all(t.kind == "python" for t in eff_spec.tasks):
        raise ValueError(
            "cannot mix in-process Python tasks (task.fn) with simulator tasks "
            "in a single study; split into separate baux.study(...) calls"
        )
    if eff_spec.jobs is not None and eff_spec.jobs > 1:
        raise ValueError(
            "in-process Python studies run serially; jobs > 1 is not supported"
        )
    from .local import LocalOpts, run_local

    target_root = eff["out"] if eff["out"] is not None else root
    hook = _recordhook(root, quiet) if (eff["out"] is None or eff["plot"]) else None
    opts = LocalOpts(
        plan_only=eff["plan"], plot=eff["plot"], quiet=quiet, record_hook=hook
    )
    return run_local(eff_spec, root=target_root, frozen=frozen, opts=opts)


def _runnative(
    eff_spec: ExperimentSpec,
    root: Path,
    frozen: dict[str, object],
    eff: EffOpts,
    quiet: bool,
) -> RunResult:
    runner = _findrunner(root)
    with tempfile.TemporaryDirectory(prefix="baux-exec-") as tmpdir:
        tmp = Path(tmpdir)
        manifest_path, result_path = tmp / "manifest.json", tmp / "result.json"
        manifest_path.write_text(dump_json(frozen), encoding="utf-8")
        cmd = cli.exec_cmd(runner, manifest_path, result_path, eff_spec, eff)
        env = os.environ.copy()
        env.setdefault("BUILD_WORKSPACE_DIRECTORY", str(root))
        proc = subprocess.run(
            cmd, cwd=root, env=env, capture_output=quiet, text=True, check=False
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            msg = f"baux-runner exec failed with exit code {proc.returncode}"
            raise RuntimeError(f"{msg}:\n{detail}" if detail else msg)
        if not result_path.is_file():
            raise RuntimeError(
                f"baux-runner exec exited 0 without writing {result_path.name}"
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("baux-runner exec result must be a JSON object")
        return cli.decode_result(payload, frozen)


def _execrun(
    spec: ExperimentSpec,
    explicit: Mapping[str, object],
    quiet: bool,
    parsed: Mapping[str, object],
) -> RunResult:
    eff = cli.resolve_opts(parsed, explicit)
    eff_spec = cli.apply_spec(spec, eff)
    prov: dict[str, object] = {
        "entrypoint": Path(sys.argv[0]).name if sys.argv else "",
        "overrides": list(eff["overrides"]),
        "arms_filter": list(eff["arms"]),
        "tasks_filter": list(eff["tasks"]),
    }
    frozen = eff_spec.freeze(provenance=prov)
    diff_res = _auditdiff(eff_spec, frozen, eff, quiet)
    if diff_res is not None:
        return diff_res
    if eff["freeze"]:
        if not quiet:
            print(dump_json(frozen), end="")
        return RunResult(kind="frozen", frozen=frozen)
    root = _reporoot()
    if isinstance(eff_spec, PretrainSpec) and eff_spec.opt.algorithm == "boep":
        from .boep_run import run_boep

        return run_boep(eff_spec, root, frozen, eff, quiet)
    if isinstance(eff_spec, StudySpec) and any(
        t.kind == "python" for t in eff_spec.tasks
    ):
        return _runpy(eff_spec, root, frozen, eff, quiet)
    return _runnative(eff_spec, root, frozen, eff, quiet)


def run(
    spec: ExperimentSpec,
    *,
    plan: bool | None = None,
    diff: bool | None = None,
    plot: bool | None = None,
    out: str | Path | None = None,
    quiet: bool = False,
    argv: Sequence[str] | None = None,
    **opts: Unpack[RunOpts],
) -> RunResult:
    """Execute, plan, diff, slice, or freeze a typed baux experiment."""
    check_keys("run", dict(opts), _RUN_KEYS)
    explicit: dict[str, object] = {
        **opts,
        "plan": plan,
        "diff": diff,
        "plot": plot,
        "out": out,
    }
    cmd = cli.build_cmd(lambda **parsed: _execrun(spec, explicit, quiet, parsed))
    try:
        res = cmd.main(
            args=cli.cli_args(argv), prog_name=cmd.name, standalone_mode=False
        )
    except click.ClickException as exc:
        exc.show()
        raise SystemExit(exc.exit_code) from None
    except click.exceptions.Exit as exc:
        raise SystemExit(int(exc.exit_code or 0)) from None
    if isinstance(res, int):
        raise SystemExit(res)
    return cast("RunResult", res)


def history(
    *,
    since: str | None = None,
    until: str | None = None,
    task: str | None = None,
    optimizer: str | None = None,
    limit: int = 20,
    as_json: bool = False,
    **opts: Unpack[HistoryOpts],
) -> dict[str, object] | None:
    """Browse, diff, or serve saved runs from the shared run catalogue."""
    check_keys("history", dict(opts), _HIST_KEYS)
    root = _reporoot()
    try:
        runner = _findrunner(root)
    except RuntimeError:
        if opts.get("serve") is not None:
            raise
        return cli.local_history(
            root, task=task, optimizer=optimizer, limit=limit, as_json=as_json
        )
    cmd = cli.history_cmd(
        runner,
        {
            **opts,
            "since": since,
            "until": until,
            "task": task,
            "optimizer": optimizer,
            "limit": limit,
            "as_json": as_json,
        },
    )
    env = os.environ.copy()
    env.setdefault("BUILD_WORKSPACE_DIRECTORY", str(root))
    proc = subprocess.run(
        cmd, cwd=root, env=env, capture_output=as_json, text=True, check=False
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"baux-runner history failed: {detail}")
    return json.loads(proc.stdout) if as_json else None
