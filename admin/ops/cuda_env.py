"""Container environment, RE cache sidecar, and Buck2 runners for Modal CUDA builds."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path


def remove_path(path: Path) -> None:
    if not (path.is_symlink() or path.exists()):
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _cachelive() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/status", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


_RECACHE_SHA = "6a6b64666c2238ec6b49b7b29f5e41e4149de09417a0028897c9bffe40376876"
_RECACHE_URL = (
    "https://github.com/buchgr/bazel-remote/releases/download/v2.6.4/"
    "bazel-remote-2.6.4-linux-amd64"
)


def _recachebin(cache_dir: Path) -> Path:
    system = Path("/usr/local/bin/bazel-remote")
    if system.is_file():
        return system
    binary = cache_dir / "buck2-tools/bin/bazel-remote"
    if binary.is_file():
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    tmp = binary.with_suffix(f".tmp{os.getpid()}")
    with urllib.request.urlopen(_RECACHE_URL, timeout=60) as resp:
        data = resp.read()
    if hashlib.sha256(data).hexdigest() != _RECACHE_SHA:
        raise RuntimeError("bazel-remote sha256 mismatch")
    tmp.write_bytes(data)
    tmp.chmod(0o755)
    tmp.replace(binary)
    return binary


def start_recache(cache_dir: Path) -> subprocess.Popen | None:
    """Start the volume-backed RE action cache (bazel-remote sidecar).

    Returns the process handle, or `None` when a cache is already live. Pass the
    handle to `stop_recache` before `Volume.commit()` so the snapshot never
    captures a live, dirty CAS.
    """
    if _cachelive():
        return None
    cache = cache_dir / "re-cas"
    cache.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            str(_recachebin(cache_dir)),
            "--dir",
            str(cache),
            "--max_size",
            "64",
            "--grpc_address",
            "127.0.0.1:9092",
            "--http_address",
            "127.0.0.1:18080",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        if _cachelive():
            return proc
        if proc.poll() is not None:
            break
        time.sleep(1)
    stop_recache(proc)
    raise RuntimeError("bazel-remote cache did not start")


def stop_recache(proc: subprocess.Popen | None) -> None:
    """Terminate the sidecar (SIGTERM, then kill) and wait for it to exit."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def cuda_env(cubins: Path = Path("/cubins")) -> dict[str, str]:
    values = os.environ.copy()
    values.update(
        {
            "BUCK2_NO_CACHE": "1",
            "CUDA_HOME": "/usr/local/cuda",
            "CUDA_PATH": "/usr/local/cuda",
            "CUDA_TOOLKIT_PATH": "/usr/local/cuda",
            "CUDA_OXIDE_LLC": "/usr/bin/llc-21",
            "LIBCLANG_PATH": "/usr/lib/llvm-21/lib",
            "LLVM_CONFIG_PATH": "/usr/bin/llvm-config-21",
            "RUSTUP_HOME": "/root/.rustup",
            "HOME": "/cache/home",
            "CARGO_HOME": "/cache/home/.cargo",
            "CARGO_PROFILE_RELEASE_LTO": "false",
            "TILEIR_CACHE_DIR": str(cubins),
            "PATH": "/cache/home/.cargo/bin:/usr/lib/llvm-21/bin:/usr/local/cuda/bin:"
            + values["PATH"],
        }
    )
    return values


def _buildrun(
    work: Path,
    target: str,
    isolation: str,
    flags: tuple[str, ...],
    args: list[str],
    tails: tuple[int, int],
) -> dict:
    """Build one Buck2 binary target and execute it with args in `work`."""
    tail_lines, tail_chars = tails
    env = cuda_env()
    Path(env["TILEIR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "./admin/tools/buck2w",
            "--isolation-dir",
            isolation,
            "build",
            target,
            "--config-file",
            "admin/buck2/cuda/cuda.bcfg",
            "--local-only",
            *flags,
            "--num-threads",
            "8",
            "--show-simple-output",
        ],
        cwd=work,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(res.stdout.splitlines()[-30:]), flush=True)
    if res.returncode != 0:
        return {"stage": "build", "rc": res.returncode, "tail": res.stdout[-12000:]}
    binary = Path(res.stdout.strip().splitlines()[-1])
    if not binary.is_absolute():
        binary = work / binary
    runres = subprocess.run(
        [str(binary), *args],
        cwd=work,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(runres.stdout.splitlines()[-tail_lines:]), flush=True)
    return {
        "stage": "run",
        "rc": runres.returncode,
        "tail": runres.stdout[-tail_chars:],
    }


def run_tilebin(
    work: Path,
    args: list[str],
    *,
    extra_build: tuple[str, ...] = (),
    tail_lines: int = 40,
    tail_chars: int = 12000,
) -> dict:
    """Build baux-tile-bin (no SIMT device compile) and run it with args."""
    return _buildrun(
        work,
        "//rust/crates/cuda:baux-tile-bin",
        "cuda-tile",
        extra_build,
        args,
        (tail_lines, tail_chars),
    )


def run_cudabin(
    work: Path,
    args: list[str],
    *,
    extra_build: tuple[str, ...] = (),
    tail_lines: int = 40,
    tail_chars: int = 12000,
) -> dict:
    """Build baux-cuda-bin with SIMT device kernels and run it with args."""
    return _buildrun(
        work,
        "//rust/crates/cuda:baux-cuda-bin",
        "cuda-topk",
        ("-c", "baux.cuda_simt=1", *extra_build),
        args,
        (tail_lines, tail_chars),
    )


def stage_tilebin(work: Path, env: dict[str, str], binary: Path) -> None:
    """Build `baux-tile-bin` with Buck2 and stage it executable at `binary`."""
    out = subprocess.check_output(
        [
            "./admin/tools/buck2w",
            "--isolation-dir",
            "cuda-tile",
            "build",
            "//rust/crates/cuda:baux-tile-bin",
            "--config-file",
            "admin/buck2/cuda/cuda.bcfg",
            "--local-only",
            "--num-threads",
            "16",
            "--show-simple-output",
        ],
        cwd=work,
        env=env,
        text=True,
    )
    built = Path(out.strip().splitlines()[-1])
    shutil.copy2(built if built.is_absolute() else work / built, binary)
    binary.chmod(0o755)


def run_prebuilt(
    binary: Path,
    args: list[str],
    tails: tuple[int, int],
    cubins: Path,
    commit: Callable[[], None],
) -> dict:
    """Run a staged binary; call `commit` only if `cubins` gained new files."""
    before = sum(1 for _ in cubins.glob("*.cubin"))
    res = subprocess.run(
        [str(binary), *args],
        cwd="/",
        env={**os.environ, "TILEIR_CACHE_DIR": str(cubins)},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(res.stdout.splitlines()[-tails[0] :]), flush=True)
    if sum(1 for _ in cubins.glob("*.cubin")) > before:
        commit()
    return {"stage": "run", "rc": res.returncode, "tail": res.stdout[-tails[1] :]}


def _syncfile(src: Path, dst: Path) -> None:
    if (
        dst.is_file()
        and not dst.is_symlink()
        and src.stat().st_size == dst.stat().st_size
        and src.read_bytes() == dst.read_bytes()
    ):
        return
    remove_path(dst)
    shutil.copy2(src, dst, follow_symlinks=False)


def sync_tree(remote: Path, work: Path, keep: set[str]) -> None:
    """Mirror `remote` into `work`, rewriting changed files only.

    Top-level names in `keep` (warm `buck-out`, `.buck2-tools`) are neither
    copied nor pruned, so Buck2 keeps its incremental state across calls.
    """
    seen: set[Path] = set()
    for root, dirs, files in os.walk(remote):
        rel_dir = Path(root).relative_to(remote)
        if rel_dir == Path("."):
            dirs[:] = [d for d in dirs if d not in keep]
        (work / rel_dir).mkdir(parents=True, exist_ok=True)
        for name in files:
            seen.add(rel_dir / name)
            _syncfile(Path(root) / name, work / rel_dir / name)
    for root, dirs, files in os.walk(work):
        rel_dir = Path(root).relative_to(work)
        if rel_dir == Path("."):
            dirs[:] = [d for d in dirs if d not in keep]
        for name in files:
            if rel_dir / name not in seen:
                (work / rel_dir / name).unlink(missing_ok=True)


def run_pyhermetic(work: Path) -> dict:
    """Run buck2 python shards for Python 3.14 and 3.12 with hermetic testenvs."""
    env = cuda_env()
    results = {}
    overall = 0
    for version in ("3.14", "3.12"):
        runres = subprocess.run(
            [
                "./admin/tools/buck2w",
                "--isolation-dir",
                "pyhermetic",
                "test",
                "//admin/buck2/tests:python-parity",
                "//admin/buck2/tests:python-core",
                "-c",
                f"baux.python_version={version}",
                "--num-threads",
                "8",
            ],
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(runres.stdout, flush=True)
        results[version] = {"rc": runres.returncode, "tail": runres.stdout[-12000:]}
        overall = overall or runres.returncode
    return {"stage": "pyhermetic", "rc": overall, "results": results}
