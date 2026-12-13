"""Source-input discovery and SHA-256 digesting for CUDA wheel Modal builds."""

from __future__ import annotations

import fnmatch
import hashlib
import subprocess
from pathlib import Path

IGNORED = {
    ".beads",
    ".buck2-tools",
    ".cache",
    ".git",
    ".jj",
    ".lake",
    "**/.lake/**",
    ".pixi",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "**/__pycache__/**",
    "**/*.pyc",
    "archive",
    "buck-out",
    "dist",
    "docs",
    "notebooks",
    "performance",
    "results",
    "target",
}

# Explicit Modal mount allowlist: only what Buck2 needs to build and test.
BUILD_ROOT_FILES = (
    ".buckconfig",
    "BUCK",
    "Cargo.toml",
    "LICENSE",
    "NOTICE",
    "README.md",
    "baux",
    "deny.toml",
    "pyproject.toml",
    "rust-toolchain.toml",
    "uv.lock",
)
ADMIN_ROOT_FILES = (
    "admin/BUCK",
    "admin/pins.json",
    "admin/targets.bzl",
)
BUILD_ROOT_DIRS = (
    "rust",
    "python",
    "tests",
    "admin/buck2",
    "admin/fixtures",
    "admin/ops",
    "admin/rules",
    "admin/toolchains",
    "admin/tools",
    "research/upstream",
)
SUBTREE_IGNORE = (
    "__pycache__",
    "**/__pycache__/**",
    "**/*.pyc",
    "target",
    "_build",
)

WHEEL_INPUTS = (
    Path(".buckconfig"),
    Path("BUCK"),
    Path("Cargo.toml"),
    Path("LICENSE"),
    Path("NOTICE"),
    Path("README.md"),
    Path("admin/BUCK"),
    Path("admin/pins.json"),
    Path("admin/buck2/cuda"),
    Path("admin/buck2/python.bzl"),
    Path("admin/targets.bzl"),
    Path("admin/toolchains"),
    Path("admin/ops/cuda_cmds.py"),
    Path("admin/ops/cuda_digest.py"),
    Path("admin/ops/cuda_env.py"),
    Path("admin/ops/cuda_wheel.py"),
    Path("admin/ops/modal_build.py"),
    Path("rust/crates/baux"),
    Path("rust/crates/baux-py"),
    Path("rust/crates/cli"),
    Path("rust/crates/corpus"),
    Path("rust/crates/cuda"),
    Path("rust/crates/fbt"),
    Path("rust/crates/modal-runner"),
    Path("rust/crates/properties"),
    Path("rust/crates/tooling"),
    Path("rust-toolchain.toml"),
    Path("python/baux"),
)


def _parseuquery(root: Path, raw_line: str) -> Path | None:
    line = raw_line.strip().strip('"').strip("'")
    if not line:
        return None
    if "//" in line:
        cell, rest = line.split("//", 1)
        if cell and cell != "root":
            return None
        line = rest
    line = line.lstrip(":")
    if not line.startswith("/"):
        return Path(line)
    try:
        return Path(line).relative_to(root)
    except ValueError:
        return None


def _buckinputs(root: Path) -> set[Path]:
    try:
        output = subprocess.check_output(
            ["./admin/tools/buck2w", "uquery", "inputs(deps(//:cuda-wheel))"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return set()
    parsed = (_parseuquery(root, line) for line in output.splitlines())
    return {rel for rel in parsed if rel is not None}


def _vcsfiles(root: Path) -> list[str]:
    try:
        return subprocess.check_output(
            ["jj", "file", "list"], cwd=root, text=True
        ).splitlines()
    except Exception:
        return subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            text=True,
        ).splitlines()


_GLOBS = tuple(pattern for pattern in IGNORED if any(c in pattern for c in "*?["))


def _ignored(relative: Path) -> bool:
    if any(part in IGNORED for part in relative.parts):
        return True
    posix = relative.as_posix()
    if relative.suffix == ".pyc":
        return True
    return any(fnmatch.fnmatch(posix, pattern) for pattern in _GLOBS)


def _hashpaths(root: Path, paths: list[Path]) -> str:
    result = hashlib.sha256()
    for relative in paths:
        if _ignored(relative):
            continue
        path = root / relative
        if not path.is_file():
            continue
        result.update(relative.as_posix().encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def source_digest(root: Path, extra: set[Path]) -> str:
    """Compute a deterministic SHA-256 digest over all CUDA wheel build inputs."""
    buck2_inputs = _buckinputs(root)
    if buck2_inputs:
        augmented = buck2_inputs | extra
        return _hashpaths(root, sorted(augmented, key=lambda p: p.as_posix()))
    selected = [
        relative
        for name in _vcsfiles(root)
        if any(
            (relative := Path(name)) == item or item in relative.parents
            for item in WHEEL_INPUTS
        )
    ]
    return _hashpaths(root, selected)
