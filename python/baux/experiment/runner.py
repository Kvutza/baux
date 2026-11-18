"""Workspace root discovery and `baux-runner` binary resolution."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def _reporoot() -> Path:
    for env_key in ("BAUX_WORKSPACE", "BUILD_WORKSPACE_DIRECTORY"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).resolve()
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        if (base / "admin" / "tools" / "buck2w").is_file():
            return base
    for base in Path(__file__).resolve().parents:
        if (base / "admin" / "tools" / "buck2w").is_file():
            return base
    return cwd


def _explicitrunner(root: Path) -> Path | None:
    explicit = os.environ.get("BAUX_RUNNER_EXECUTABLE", "").strip()
    if not explicit:
        return None
    path = Path(explicit).expanduser()
    if not path.is_absolute():
        path = (root / path).resolve()
    if path.is_file():
        return path
    raise RuntimeError(f"BAUX_RUNNER_EXECUTABLE not found: {path}")


def _parsebuckout(root: Path, stdout: str) -> Path | None:
    for line in reversed(stdout.splitlines()):
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].endswith(":baux"):
            continue
        cand = Path(parts[1].strip())
        if not cand.is_absolute():
            cand = root / cand
        if cand.is_file():
            return cand
    return None


def _buckrunner(root: Path) -> Path | None:
    buck2w = root / "admin" / "tools" / "buck2w"
    if not buck2w.is_file():
        return None
    proc = subprocess.run(
        [
            str(buck2w),
            "build",
            "--show-full-output",
            "//rust/crates/cli:baux",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"failed to build baux-runner via buck2w:\n{err}")
    return _parsebuckout(root, proc.stdout)


def _findrunner(root: Path) -> Path:
    explicit = _explicitrunner(root)
    if explicit is not None:
        return explicit
    built = _buckrunner(root)
    if built is not None:
        return built
    found = shutil.which("baux")
    if found:
        return Path(found)
    raise RuntimeError(
        "baux binary not found; set BAUX_RUNNER_EXECUTABLE "
        "or build //rust/crates/cli:baux"
    )
