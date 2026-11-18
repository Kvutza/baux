#!/usr/bin/env python3
"""Compare current baux source to baux==0.3.6 on TuRBO-ENN, TuRBO-ONE, and MORBO.

Runs three difficult benchmarks (Ackley 30D, DoubleAckley 30D, separable unimodal)
for each optimizer mode and reports answer quality plus wall-clock / ask() timing.

Example:
  python admin/ops/cmpxvers.py
  python admin/ops/cmpxvers.py --quick
  python admin/ops/cmpxvers.py worker --optimizer turbo_enn \
      --problem ackley_30d --version current
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from admin.ops.cmpxverscore import (
    OPTIMIZER_NAMES,
    PROBLEMS,
    BenchmarkResult,
    apply_overrides3,
    experiment_combos,
    run_benchmark,
)

BASELINE_VERSION = "0.3.6"
CURRENT_LABEL = "current"
BASELINE_LABEL = BASELINE_VERSION


def _pythonpathsrc(env: dict[str, str], src: str) -> None:
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if src not in parts:
        parts.insert(0, src)
    env["PYTHONPATH"] = os.pathsep.join(parts)


def _pythonpathsrc2(env: dict[str, str], src: str) -> None:
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != src]
    if parts:
        env["PYTHONPATH"] = os.pathsep.join(parts)
        return
    env.pop("PYTHONPATH", None)


def _envversion(version_label: str) -> dict[str, str]:
    env = os.environ.copy()
    src = str(ROOT / "python")
    if version_label == CURRENT_LABEL:
        _pythonpathsrc(env, src)
    else:
        _pythonpathsrc2(env, src)
    return env


def _runsubprocess(
    *,
    optimizer: str,
    problem: str,
    version_label: str,
    quick: bool,
) -> BenchmarkResult:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--optimizer",
        optimizer,
        "--problem",
        problem,
        "--version",
        version_label,
    ]
    if quick:
        cmd.append("--quick")
    proc = subprocess.run(
        cmd,
        env=_envversion(version_label),
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"worker failed ({optimizer}, {problem}, {version_label}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    payload = json.loads(proc.stdout)
    return BenchmarkResult(**payload)


def _workermain(
    *, optimizer: str, problem_name: str, version_label: str, quick: bool
) -> None:
    problems = apply_overrides3(PROBLEMS) if quick else PROBLEMS
    problem = problems[problem_name]
    result = run_benchmark(
        optimizer=optimizer,
        problem=problem,
        version_label=version_label,
    )
    click.echo(json.dumps(result.to_dict()))


def _formatrow(result: BenchmarkResult) -> str:
    return (
        f"{result.version_label:8s}  {result.optimizer:10s}  {result.problem:22s}  "
        f"{result.quality_metric:12s}  {result.quality:12.4f}  "
        f"wall={result.wall_seconds:8.2f}s  ask={result.ask_seconds:8.2f}s"
    )


def _comparesummary(
    current: BenchmarkResult, baseline: BenchmarkResult
) -> dict[str, float | str]:
    quality_delta = current.quality - baseline.quality
    return {
        "optimizer": current.optimizer,
        "problem": current.problem,
        "quality_metric": current.quality_metric,
        "current_quality": current.quality,
        "baseline_quality": baseline.quality,
        "quality_delta": quality_delta,
        "current_wall_s": current.wall_seconds,
        "baseline_wall_s": baseline.wall_seconds,
        "wall_ratio": (
            current.wall_seconds / baseline.wall_seconds
            if baseline.wall_seconds > 0
            else float("inf")
        ),
        "current_ask_s": current.ask_seconds,
        "baseline_ask_s": baseline.ask_seconds,
    }


def _runall(quick: bool) -> None:
    problems = apply_overrides3(PROBLEMS) if quick else PROBLEMS
    combos = experiment_combos(problems)

    print("Predicted running time: up to 15 minutes (use --quick for a smoke run)")
    print(
        f"Running {len(combos)} optimizer/problem pairs x 2 versions "
        f"= {2 * len(combos)} benchmarks\n"
    )

    results: dict[tuple[str, str, str], BenchmarkResult] = {}
    t0 = time.perf_counter()
    for version_label in (CURRENT_LABEL, BASELINE_LABEL):
        print(f"=== baux {version_label} ===")
        for optimizer, problem_name in combos:
            label = f"{version_label}:{optimizer}:{problem_name}"
            print(f"  running {label}...", flush=True)
            result = _runsubprocess(
                optimizer=optimizer,
                problem=problem_name,
                version_label=version_label,
                quick=quick,
            )
            results[(version_label, optimizer, problem_name)] = result
            print(f"    {_formatrow(result)}")
        print()

    comparisons: list[dict[str, float | str]] = []
    print("=== comparison (current minus baseline) ===")
    for optimizer, problem_name in combos:
        current = results[(CURRENT_LABEL, optimizer, problem_name)]
        baseline = results[(BASELINE_LABEL, optimizer, problem_name)]
        summary = _comparesummary(current, baseline)
        comparisons.append(summary)
        print(
            f"{optimizer:10s}  {problem_name:22s}  "
            f"Δquality={summary['quality_delta']:+.4f}  "
            f"wall_ratio={summary['wall_ratio']:.3f}x"
        )

    out_path = ROOT / "cmpxvers_report.json"
    report = {
        "baseline_version": BASELINE_VERSION,
        "quick": quick,
        "elapsed_seconds": time.perf_counter() - t0,
        "results": [r.to_dict() for r in results.values()],
        "comparisons": comparisons,
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {out_path}")
    print(f"Total elapsed: {report['elapsed_seconds']:.1f}s")


def cli(context: click.Context, quick: bool) -> None:
    context.ensure_object(dict)
    context.obj["quick"] = quick
    if context.invoked_subcommand is None:
        _runall(quick)


for _decorator in (
    click.pass_context,
    click.option("--quick", is_flag=True, help="Use reduced smoke-test workloads."),
    click.group(invoke_without_command=True, help=__doc__),
):
    cli = _decorator(cli)


def run_command(context: click.Context, quick: bool) -> None:
    _runall(quick or bool(context.obj["quick"]))


for _decorator in (
    click.pass_context,
    click.option("--quick", is_flag=True, help="Use reduced smoke-test workloads."),
    cli.command("run", help="Run the complete comparison."),
):
    run_command = _decorator(run_command)


def worker(optimizer: str, problem_name: str, version_label: str, quick: bool) -> None:
    _workermain(
        optimizer=optimizer,
        problem_name=problem_name,
        version_label=version_label,
        quick=quick,
    )


for _decorator in (
    click.option("--quick", is_flag=True),
    click.option(
        "--version",
        "version_label",
        type=click.Choice((CURRENT_LABEL, BASELINE_LABEL)),
        required=True,
    ),
    click.option(
        "--problem", "problem_name", type=click.Choice(tuple(PROBLEMS)), required=True
    ),
    click.option("--optimizer", type=click.Choice(OPTIMIZER_NAMES), required=True),
    cli.command(help="Run one benchmark cell and emit JSON."),
):
    worker = _decorator(worker)


def main(argv: list[str] | None = None) -> int:
    cli.main(args=argv, prog_name="cmpxvers", standalone_mode=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
