"""CPU-side staging, Buck2 build, audit, and bundling for Modal BO-EP."""

from __future__ import annotations

import os
import shutil
import sys
import sysconfig
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cuda_env import start_recache, stop_recache


@dataclass(frozen=True)
class BuildPaths:
    remote: Path
    work: Path
    cache: Path
    cubins: Path
    pkg: Path
    audit: Path
    sm: int = 90


def cuda_env(cubins: Path) -> dict[str, str]:
    env = os.environ.copy()
    cuda_home = env.get("CUDA_HOME", "/usr/local/cuda")
    env.update(
        {
            "BUCK_ISOLATION_DIR": "cuda-py312",
            "BUCK2_NO_CACHE": "1",
            "BAUX_CUDA_ARCH": "sm_80",
            "CUDA_HOME": cuda_home,
            "CUDA_PATH": cuda_home,
            "CUDA_TOOLKIT_PATH": cuda_home,
            "CUDA_OXIDE_LLC": "/usr/bin/llc-21",
            "LIBCLANG_PATH": "/usr/lib/llvm-21/lib",
            "LLVM_CONFIG_PATH": "/usr/bin/llvm-config-21",
            "PYO3_PYTHON": sys.executable,
            "TILEIR_CACHE_DIR": str(cubins),
            "PATH": (
                f"/root/.cargo/bin:/usr/lib/llvm-21/bin:{cuda_home}/bin:"
                f"{env.get('PATH', '')}"
            ),
        }
    )
    return env


def _syncfile(src: Path, dst: Path) -> None:
    if (
        dst.is_file()
        and not dst.is_symlink()
        and dst.stat().st_size == src.stat().st_size
        and dst.read_bytes() == src.read_bytes()
    ):
        return
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)


def _copytree(remote: Path, work: Path, keep: set[str]) -> set[Path]:
    seen: set[Path] = set()
    for root, dirs, files in os.walk(remote):
        rel_dir = Path(root).relative_to(remote)
        if rel_dir == Path("."):
            dirs[:] = [d for d in dirs if d not in keep]
        (work / rel_dir).mkdir(parents=True, exist_ok=True)
        for name in files:
            rel = rel_dir / name
            seen.add(rel)
            _syncfile(Path(root) / name, work / rel)
    return seen


def _prunetree(work: Path, keep: set[str], seen: set[Path]) -> None:
    for root, dirs, files in os.walk(work, topdown=True):
        rel_dir = Path(root).relative_to(work)
        if rel_dir == Path("."):
            dirs[:] = [d for d in dirs if d not in keep]
        for name in files:
            rel = rel_dir / name
            if rel not in seen:
                (work / rel).unlink(missing_ok=True)


def _linktools(work: Path, cache: Path) -> None:
    tools_cache = cache / "buck2-tools"
    tools_cache.mkdir(parents=True, exist_ok=True)
    tools_link = work / ".buck2-tools"
    if not tools_link.is_symlink():
        if tools_link.exists():
            shutil.rmtree(tools_link)
        tools_link.symlink_to(tools_cache, target_is_directory=True)


def stage_work(remote: Path, work: Path, cache: Path) -> Path:
    """Sync `/opt/baux` into fast local NVMe `/work`, keeping warm `buck-out`."""
    work.mkdir(parents=True, exist_ok=True)
    keep = {"buck-out", ".buck2-tools"}
    seen = _copytree(remote, work, keep)
    _prunetree(work, keep, seen)
    _linktools(work, cache)
    return work / "buck-out"


def _checkwarns(lines: list[str]) -> None:
    warns = [
        f"{ln}\n{lines[i + 1]}"
        for i, ln in enumerate(lines)
        if "warning:" in ln
        and i + 1 < len(lines)
        and (
            "--> rust/crates/cuda" in lines[i + 1]
            or "--> rust/crates/baux-py" in lines[i + 1]
        )
    ]
    if warns:
        raise RuntimeError("Compiler warnings:\n" + "\n".join(warns))


def _findoutputs(lines: list[str]) -> tuple[Path, Path]:
    built_so: Path | None = None
    built_bin: Path | None = None
    for ln in reversed(lines):
        cand = Path(ln.strip())
        if not cand.is_file():
            continue
        if cand.name.endswith(".so") and built_so is None:
            built_so = cand
        elif cand.name == "baux_tile" or (
            "baux-tile-bin" in str(cand) and built_bin is None
        ):
            built_bin = cand
    if built_so is None or built_bin is None:
        raise RuntimeError(
            f"Expected Buck2 outputs missing: so={built_so} bin={built_bin}"
        )
    return built_so, built_bin


def _runaudit(
    built_bin: Path,
    audit_file: Path,
    work: Path,
    env: dict[str, str],
    stream: Callable[..., str],
    sm: int,
) -> str:
    if audit_file.is_file():
        print(f"Audit cache hit: {audit_file.name}", flush=True)
        return audit_file.read_text(encoding="utf-8")
    report = stream([str(built_bin), "tile-audit", "--sm", str(sm)], work, env)
    audit_file.write_text(report, encoding="utf-8")
    return report


def _stagepkg(work: Path, pkg_dir: Path, built_so: Path, built_bin: Path) -> None:
    ext_suffix = (
        sysconfig.get_config_var("EXT_SUFFIX") or ".cpython-312-x86_64-linux-gnu.so"
    )
    tmp_dir = pkg_dir.with_suffix(".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(work / "python/baux", tmp_dir / "baux")
    shutil.copy2(built_so, tmp_dir / "baux" / f"baux_rust{ext_suffix}")
    shutil.copy2(built_bin, tmp_dir / "baux-tile")
    os.chmod(tmp_dir / "baux-tile", 0o700)
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    tmp_dir.replace(pkg_dir)


def build_bundle(
    paths: BuildPaths,
    stream: Callable[..., str],
    commit_cache: Callable[[], None],
) -> str:
    """Build CUDA Tile IR Python extension + `baux-tile`, audit, and stage bundle."""
    env = cuda_env(paths.cubins)
    stage_work(paths.remote, paths.work, paths.cache)
    cmd = [
        "./admin/tools/buck2w",
        "--isolation-dir",
        "cuda-py312",
        "build",
        "//rust/crates/baux-py:baux-py[shared]",
        "//rust/crates/cuda:baux-tile-bin",
        "--target-platforms",
        "//:release-linux-x86_64-py312-platform",
        "--config-file",
        "admin/buck2/cuda/cuda.bcfg",
        "--num-threads",
        "16",
        "--show-full-simple-output",
    ]
    proc = start_recache(paths.cache)
    try:
        out = stream(cmd, paths.work, env)
    finally:
        stop_recache(proc)
        commit_cache()
    lines = out.splitlines()
    _checkwarns(lines)
    built_so, built_bin = _findoutputs(lines)
    report = _runaudit(built_bin, paths.audit, paths.work, env, stream, paths.sm)
    _stagepkg(paths.work, paths.pkg, built_so, built_bin)
    return report
