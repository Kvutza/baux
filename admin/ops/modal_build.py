from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sysconfig
import time
import urllib.request
from pathlib import Path

import modal

_parents = Path(__file__).resolve().parents
ROOT = _parents[2] if len(_parents) > 2 else Path("/opt/baux")
_CUDA_PIN = json.loads((ROOT / "admin" / "pins.json").read_text(encoding="utf-8"))[
    "cuda_oxide"
]
_CUDA_OXIDE_REV = _CUDA_PIN["rev"]
_RUST_TOOLCHAIN = _CUDA_PIN["rust_toolchain"]
REMOTE = Path("/opt/baux")
WORK = Path("/work")
CACHE = Path("/cache")
ARTIFACTS = Path("/artifacts")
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

app = modal.App("baux-cuda")
build_cache = modal.Volume.from_name("baux-build", create_if_missing=True)
artifacts = modal.Volume.from_name("baux-artifacts", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.3.0-devel-ubuntu24.04",
        add_python="3.14",
    )
    .apt_install(
        "ca-certificates",
        "curl",
        "g++",
        "gcc",
        "git",
        "gnupg",
        "libc6-dev",
        "make",
        "pkg-config",
    )
    .run_commands(
        "curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key "
        "| gpg --dearmor -o /usr/share/keyrings/apt.llvm.org.gpg",
        "echo 'deb [signed-by=/usr/share/keyrings/apt.llvm.org.gpg] "
        "https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main' "
        "> /etc/apt/sources.list.d/llvm.list",
        "apt-get update && apt-get install -y --no-install-recommends "
        "clang-21 libclang-common-21-dev lld-21 llvm-21 llvm-21-dev",
        "curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs "
        "| sh -s -- -y --profile minimal --default-toolchain none",
        f"/root/.cargo/bin/rustup toolchain install {_RUST_TOOLCHAIN} "
        "--profile minimal --component rust-src --component rustc-dev "
        "--component llvm-tools",
        "mkdir -p /opt/cuda-oxide && curl -fsSL "
        f"https://github.com/NVlabs/cuda-oxide/archive/{_CUDA_OXIDE_REV}.tar.gz "
        "| tar -xz --strip-components=1 -C /opt/cuda-oxide",
        f"/root/.cargo/bin/cargo +{_RUST_TOOLCHAIN} install "
        "--path /opt/cuda-oxide/crates/cargo-oxide --locked --force",
        "cd /opt/cuda-oxide && "
        "PATH=/root/.cargo/bin:/usr/lib/llvm-21/bin:/usr/local/cuda/bin:$PATH "
        "LLVM_CONFIG_PATH=/usr/bin/llvm-config-21 "
        "LIBCLANG_PATH=/usr/lib/llvm-21/lib CUDA_OXIDE_LLC=/usr/bin/llc-21 "
        f"CUDA_HOME=/usr/local/cuda RUSTUP_TOOLCHAIN={_RUST_TOOLCHAIN} "
        "/root/.cargo/bin/cargo oxide setup",
    )
    # JAX CUDA arrays reach the resident posterior through DLPack.  Match the
    # CUDA 13 container; using the CUDA 12 extra would test a different runtime
    # from the wheel's target environment.
    .uv_pip_install("jax[cuda13]", "torch")
    .uv_pip_install(
        "libcuvs-cu13",
        extra_index_url="https://pypi.nvidia.com",
    )
    .uv_pip_install(
        "auditwheel",
        "botorch>=0.18.1,<0.19",
        "ax-platform>=1.3.1,<1.4",
        "certifi>=2026.10.19",
        "optuna>=5.0,<5.1",
        "pip>=26.2.2",
        "pytest",
    )
    .apt_install("patchelf")
    .run_commands(
        "curl -fsSL -o /usr/local/bin/bazel-remote "
        "https://github.com/buchgr/bazel-remote/releases/download/v2.6.4/"
        "bazel-remote-2.6.4-linux-amd64 "
        "&& chmod +x /usr/local/bin/bazel-remote"
    )
    .add_local_dir(
        ROOT,
        REMOTE,
        ignore=sorted(IGNORED),
    )
    .add_local_dir(
        ROOT / "research/upstream",
        REMOTE / "research/upstream",
    )
)


def run(command: list[str], *, cwd: Path = WORK) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def _removepath(path: Path) -> None:
    if not (path.is_symlink() or path.exists()):
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _startrecache() -> None:
    """Start the volume-backed RE action cache (bazel-remote sidecar).

    All buck2 invocations in this container share it: action results are
    keyed by digest and reused across functions and invocations instead
    of being rebuilt from a wiped buck-out tree.
    """
    cache = CACHE / "re-cas"
    cache.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "bazel-remote",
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
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:18080/status", timeout=2
            ) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(1)
    else:
        proc.kill()
        raise RuntimeError("bazel-remote cache did not start")


def prepare() -> None:
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(REMOTE, WORK, symlinks=True)
    (CACHE / "tools").mkdir(parents=True, exist_ok=True)
    cargo = CACHE / "home" / ".cargo"
    cargo.mkdir(parents=True, exist_ok=True)
    if not (cargo / "bin" / "cargo-oxide").exists():
        shutil.copytree("/root/.cargo/bin", cargo / "bin", dirs_exist_ok=True)
    for name in ("buck-out", ".buck2-tools"):
        _removepath(WORK / name)
    # Mutable compiler/linker outputs stay on local disk. Persist downloads and
    # completed wheel artifacts, not the linker's active output filesystem.
    (WORK / ".buck2-tools").symlink_to(CACHE / "tools", target_is_directory=True)
    _startrecache()
    (WORK / ".buckconfig.local").write_text(
        "[buck2_re_client]\n"
        "engine_address = grpc://127.0.0.1:9092\n"
        "action_cache_address = grpc://127.0.0.1:9092\n"
        "cas_address = grpc://127.0.0.1:9092\n",
        encoding="utf-8",
    )


def environment() -> dict[str, str]:
    values = os.environ.copy()
    values.update(
        {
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
            "PATH": "/cache/home/.cargo/bin:/usr/lib/llvm-21/bin:/usr/local/cuda/bin:"
            + values["PATH"],
        }
    )
    return values


def _cachedwheel(source: str) -> str | None:
    directory = ARTIFACTS / source
    existing = sorted(directory.glob("*.whl")) if directory.is_dir() else []
    if len(existing) == 1:
        return existing[0].relative_to(ARTIFACTS).as_posix()
    any_existing = sorted(ARTIFACTS.glob("*/*.whl"))
    if not any_existing:
        return None
    destination = directory / any_existing[0].name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(any_existing[0], destination)
    artifacts.commit()
    return destination.relative_to(ARTIFACTS).as_posix()


def _repairwheel(wheel: Path) -> Path:
    repaired = WORK / "repaired"
    subprocess.run(
        [
            "auditwheel",
            "repair",
            "--plat",
            "manylinux_2_28_x86_64",
            "--only-plat",
            "--exclude",
            "libcuda.so.1",
            "--wheel-dir",
            str(repaired),
            str(wheel),
        ],
        cwd=WORK,
        check=True,
    )
    wheels = sorted(repaired.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("expected exactly one audited CUDA wheel")
    return wheels[0]


@app.function(
    image=image,
    cpu=8,
    memory=16_384,
    timeout=3_600,
    volumes={CACHE: build_cache, ARTIFACTS: artifacts},
)
def build(source: str) -> str:
    artifacts.reload()
    if cached := _cachedwheel(source):
        return cached
    prepare()
    output = subprocess.check_output(
        [
            "./admin/tools/buck2w",
            "--isolation-dir",
            "cuda",
            "build",
            "//:cuda-wheel",
            "--target-platforms",
            "//:release-linux-x86_64-py314-platform",
            "--config-file",
            "admin/buck2/cuda/cuda.bcfg",
            "-c",
            "baux.cuda_arch=sm_75",
            "-c",
            f"baux.cuda_ptx_dir={CACHE}/ptx-sm75",
            "--local-only",
            "--num-threads",
            "8",
            "--show-full-simple-output",
        ],
        cwd=WORK,
        env=environment(),
        text=True,
    ).strip()
    wheel = Path(output.splitlines()[-1])
    if not wheel.is_file():
        raise RuntimeError(f"wheel output does not exist: {wheel}")
    audited = _repairwheel(wheel)
    destination = ARTIFACTS / source / audited.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(audited, destination)
    build_cache.commit()
    artifacts.commit()
    return destination.relative_to(ARTIFACTS).as_posix()


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16_384,
    timeout=1_200,
    volumes={ARTIFACTS: artifacts},
)
def verify(artifact: str) -> str:
    artifacts.reload()
    wheel = ARTIFACTS / artifact
    if not wheel.is_file():
        raise RuntimeError(f"wheel artifact does not exist: {artifact}")
    site = Path(sysconfig.get_path("platlib"))
    run(
        [
            "python",
            "-m",
            "pip",
            "install",
            "--quiet",
            str(wheel),
        ],
        cwd=REMOTE,
    )
    run(["python", "-m", "pip", "check"], cwd=REMOTE)
    env = environment()
    env["PYTHONPATH"] = str(site)
    env["BAUX_TEST_WHEEL_ROOT"] = str(site)
    subprocess.run(
        [
            "python",
            "-c",
            (
                "from baux import capabilities; "
                "row = next("
                "row for row in capabilities(probe=True) if row.name == 'cuda'); "
                "print(row, flush=True); "
                "assert row.available, row.reason"
            ),
        ],
        cwd=REMOTE,
        env=env,
        check=True,
    )
    subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-q",
            "-o",
            "pythonpath=",
            "tests/interop/test_resident.py",
            "tests/interop/test_botorch.py",
            "tests/interop/test_ax.py",
            "tests/test_runtime.py",
        ],
        cwd=REMOTE,
        env=env,
        check=True,
    )
    return artifact


def _parseuquery(raw_line: str) -> Path | None:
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
        return Path(line).relative_to(ROOT)
    except ValueError:
        return None


def _buckinputs() -> set[Path]:
    try:
        output = subprocess.check_output(
            ["./admin/tools/buck2w", "uquery", "inputs(deps(//:cuda-wheel))"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return set()
    parsed = (_parseuquery(line) for line in output.splitlines())
    return {rel for rel in parsed if rel is not None}


def _vcsfiles() -> list[str]:
    try:
        return subprocess.check_output(
            ["jj", "file", "list"], cwd=ROOT, text=True
        ).splitlines()
    except Exception:
        return subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            text=True,
        ).splitlines()


def _hashpaths(paths: list[Path]) -> str:
    result = hashlib.sha256()
    for relative in paths:
        if any(part in IGNORED for part in relative.parts):
            continue
        path = ROOT / relative
        if not path.is_file():
            continue
        result.update(relative.as_posix().encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def digest() -> str:
    buck2_inputs = _buckinputs()
    if buck2_inputs:
        augmented = buck2_inputs | {
            Path("BUCK"),
            Path(".buckconfig"),
            Path("admin/ops/modal_build.py"),
        }
        return _hashpaths(sorted(augmented, key=lambda p: p.as_posix()))
    selected = [
        relative
        for name in _vcsfiles()
        if any(
            (relative := Path(name)) == item or item in relative.parents
            for item in WHEEL_INPUTS
        )
    ]
    return _hashpaths(selected)


@app.local_entrypoint()
def wheel(output_directory: str = "dist") -> None:
    artifact = build.remote(digest())
    verified = verify.remote(artifact)
    destination = Path(output_directory) / Path(verified).name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        for chunk in artifacts.read_file(verified):
            stream.write(chunk)
    print(f"CUDA_WHEEL ok=true output={destination}")


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32_768,
    timeout=3_600,
    volumes={CACHE: build_cache},
)
def topk_parity() -> dict:
    """Build baux-cuda-bin and run the TileIR TopK parity check on a real GPU."""
    prepare()
    build = subprocess.run(
        [
            "./admin/tools/buck2w",
            "--isolation-dir",
            "cuda-topk",
            "build",
            "//rust/crates/cuda:baux-cuda-bin",
            "--config-file",
            "admin/buck2/cuda/cuda.bcfg",
            "-c",
            "baux.cuda_simt=1",
            "--local-only",
            "--num-threads",
            "8",
            "--show-simple-output",
        ],
        cwd=WORK,
        env=environment(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(build.stdout.splitlines()[-30:]), flush=True)
    if build.returncode != 0:
        build_cache.commit()
        return {"stage": "build", "rc": build.returncode, "tail": build.stdout[-12000:]}
    binary = Path(build.stdout.strip().splitlines()[-1])
    if not binary.is_absolute():
        binary = WORK / binary
    run = subprocess.run(
        [str(binary), "tile-parity", "topk", "segment", "scan", "diff", "knn"],
        cwd=WORK,
        env=environment(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(run.stdout.splitlines()[-40:]), flush=True)
    build_cache.commit()
    return {"stage": "run", "rc": run.returncode, "tail": run.stdout[-12000:]}


@app.local_entrypoint()
def topk() -> None:
    result = topk_parity.remote()
    print(json.dumps(result, indent=2))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32_768,
    timeout=3_600,
    volumes={CACHE: build_cache},
)
def diffusion_golden() -> dict:
    """Build baux-cuda-bin and run the diffusion-check golden on a real GPU."""
    prepare()
    build = subprocess.run(
        [
            "./admin/tools/buck2w",
            "--isolation-dir",
            "cuda-topk",
            "build",
            "//rust/crates/cuda:baux-cuda-bin",
            "--config-file",
            "admin/buck2/cuda/cuda.bcfg",
            "-c",
            "baux.cuda_simt=1",
            "--local-only",
            "--no-remote-cache",
            "--num-threads",
            "8",
            "--show-simple-output",
        ],
        cwd=WORK,
        env=environment(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(build.stdout.splitlines()[-30:]), flush=True)
    if build.returncode != 0:
        build_cache.commit()
        return {"stage": "build", "rc": build.returncode, "tail": build.stdout[-12000:]}
    binary = Path(build.stdout.strip().splitlines()[-1])
    if not binary.is_absolute():
        binary = WORK / binary
    # NOTE: cuda-oxide anchor loading requires /proc/self/map_files, which
    # the Modal sandbox does not provide; diffusion-check e2e execution is
    # only possible on hosts with full procfs (local Linux builds).
    run = subprocess.run(
        [str(binary), "diffusion-check"],
        cwd=WORK,
        env=environment(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(run.stdout.splitlines()[-40:]), flush=True)
    build_cache.commit()
    return {"stage": "run", "rc": run.returncode, "tail": run.stdout[-12000:]}


@app.local_entrypoint()
def diffusion() -> None:
    result = diffusion_golden.remote()
    print(json.dumps(result, indent=2))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32_768,
    timeout=3_600,
    volumes={CACHE: build_cache},
)
def full_parity() -> dict:
    """Build baux-cuda-bin and run the FULL tile-parity suite (bench baseline)."""
    prepare()
    build = subprocess.run(
        [
            "./admin/tools/buck2w",
            "--isolation-dir",
            "cuda-topk",
            "build",
            "//rust/crates/cuda:baux-cuda-bin",
            "--config-file",
            "admin/buck2/cuda/cuda.bcfg",
            "-c",
            "baux.cuda_simt=1",
            "--local-only",
            "--num-threads",
            "8",
            "--show-simple-output",
        ],
        cwd=WORK,
        env=environment(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(build.stdout.splitlines()[-30:]), flush=True)
    if build.returncode != 0:
        build_cache.commit()
        return {"stage": "build", "rc": build.returncode, "tail": build.stdout[-12000:]}
    binary = Path(build.stdout.strip().splitlines()[-1])
    if not binary.is_absolute():
        binary = WORK / binary
    run = subprocess.run(
        [str(binary), "tile-parity"],
        cwd=WORK,
        env=environment(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print("\n".join(run.stdout.splitlines()[-80:]), flush=True)
    build_cache.commit()
    return {"stage": "run", "rc": run.returncode, "tail": run.stdout[-30000:]}


@app.local_entrypoint()
def full() -> None:
    result = full_parity.remote()
    print(json.dumps(result, indent=2))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])


@app.function(
    image=image,
    cpu=8,
    memory=16_384,
    timeout=3_600,
    volumes={CACHE: build_cache},
)
def pyhermetic_parity() -> dict:
    """Run buck2 python shards on Linux with hermetic PBS testenvs.

    The container has no pixi/uv environments installed: interpreters and
    wheels come only from buck2 targets (//admin/toolchains bundles +
    //admin/buck2/pythondeps testenvs), proving clean-machine execution
    on the platform training runs use.
    """
    prepare()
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
            cwd=WORK,
            env=environment(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(runres.stdout, flush=True)
        results[version] = {"rc": runres.returncode, "tail": runres.stdout[-12000:]}
        overall = overall or runres.returncode
    build_cache.commit()
    return {"stage": "pyhermetic", "rc": overall, "results": results}


@app.local_entrypoint()
def pyhermetic() -> None:
    result = pyhermetic_parity.remote()
    print(json.dumps(result, indent=2))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])
