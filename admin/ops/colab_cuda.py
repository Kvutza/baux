"""Set up and exercise the pinned CUDA-Oxide toolchain on hosted Colab."""

from __future__ import annotations

import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import click
from cuoxtool import (
    CUDA_OXIDE_REV,
    CUDA_TOOLKIT_PACKAGE,
    CUDA_TOOLKIT_VERSION,
    LLVM_MAJOR,
    RUST_TOOLCHAIN,
)

DEFAULT_WORKSPACE = Path("/content/cuda-oxide")
DEFAULT_PROJECT = Path(__file__).resolve().parents[2] / "rust/crates/cuda"
LLVM_KEY_URL = "https://apt.llvm.org/llvm-snapshot.gpg.key"
TOOLCHAIN_STATE = Path.home() / ".cache/baux/cuda-oxide-toolchain.json"
CUDA_TOOLKIT_ROOT = Path(f"/usr/local/cuda-{CUDA_TOOLKIT_VERSION}")


def run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> float:
    print(f"+ {shlex.join(command)}", flush=True)
    started = time.monotonic()
    subprocess.run(command, cwd=cwd, env=env, check=True)
    return time.monotonic() - started


def capture(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def fingerprint() -> dict[str, object]:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("CUDA-Oxide Colab development requires Linux x86_64")
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "No NVIDIA runtime found; select a GPU under Runtime > Change runtime type"
        )
    nvcc = CUDA_TOOLKIT_ROOT / "bin/nvcc"
    if not nvcc.is_file():
        raise RuntimeError(
            f"CUDA Toolkit {CUDA_TOOLKIT_VERSION} is not installed; "
            "run the setup command"
        )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": capture(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "cuda": capture([str(nvcc), "--version"]),
    }


def _installllvm() -> None:
    base_packages = [
        "ca-certificates",
        "curl",
        "g++",
        "gcc",
        "gnupg",
        "libc6-dev",
        "make",
        "pkg-config",
    ]
    run(["apt-get", "update"])
    run(["apt-get", "install", "-y", "--no-install-recommends", *base_packages])

    os_release = {}
    for line in Path("/etc/os-release").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            os_release[key] = value.strip('"')
    codename = os_release.get("VERSION_CODENAME")
    if not codename:
        raise RuntimeError("Could not determine the Ubuntu release codename")

    with tempfile.TemporaryDirectory(prefix="baux_llvm_key_") as tmp_dir:
        key_download = Path(tmp_dir) / "llvm-snapshot.gpg.key"
        keyring = Path("/usr/share/keyrings/apt.llvm.org.gpg")
        source = Path(f"/etc/apt/sources.list.d/llvm-toolchain-{LLVM_MAJOR}.list")
        run(["curl", "-fsSL", LLVM_KEY_URL, "-o", str(key_download)])
        run(
            [
                "gpg",
                "--dearmor",
                "--yes",
                "--output",
                str(keyring),
                str(key_download),
            ]
        )
    source.write_text(
        f"deb [signed-by={keyring}] https://apt.llvm.org/{codename}/ "
        f"llvm-toolchain-{codename}-{LLVM_MAJOR} main\n"
    )
    run(["apt-get", "update"])
    run(
        [
            "apt-get",
            "install",
            "-y",
            "--no-install-recommends",
            f"clang-{LLVM_MAJOR}",
            f"libclang-common-{LLVM_MAJOR}-dev",
            f"lld-{LLVM_MAJOR}",
            f"llvm-{LLVM_MAJOR}",
            f"llvm-{LLVM_MAJOR}-dev",
        ]
    )


def install_packages() -> None:
    if os.geteuid() != 0:
        raise RuntimeError("Colab setup expects its default root notebook runtime")

    llvm_tools = [
        Path(f"/usr/bin/clang-{LLVM_MAJOR}"),
        Path(f"/usr/bin/llc-{LLVM_MAJOR}"),
        Path(f"/usr/bin/llvm-config-{LLVM_MAJOR}"),
    ]
    cuda_nvcc = CUDA_TOOLKIT_ROOT / "bin/nvcc"
    if cuda_nvcc.exists() and all(tool.exists() for tool in llvm_tools):
        print(
            f"CUDA {CUDA_TOOLKIT_VERSION} and LLVM {LLVM_MAJOR} are already installed",
            flush=True,
        )
        return

    if not cuda_nvcc.exists():
        run(["apt-get", "update"])
        run(
            [
                "apt-get",
                "install",
                "-y",
                "--no-install-recommends",
                CUDA_TOOLKIT_PACKAGE,
            ]
        )

    if all(tool.exists() for tool in llvm_tools):
        print(f"LLVM {LLVM_MAJOR} is already installed", flush=True)
        return

    _installllvm()


def install_rust() -> tuple[Path, Path]:
    cargo = Path.home() / ".cargo/bin/cargo"
    rustup = Path.home() / ".cargo/bin/rustup"
    if not rustup.exists():
        run(
            [
                "bash",
                "-c",
                (
                    "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
                    "| sh -s -- -y --profile minimal --default-toolchain none"
                ),
            ]
        )
    run(
        [
            str(rustup),
            "toolchain",
            "install",
            RUST_TOOLCHAIN,
            "--profile",
            "minimal",
            "--component",
            "rust-src",
            "--component",
            "rustc-dev",
            "--component",
            "llvm-tools",
            "--component",
            "rust-analyzer",
            "--component",
            "clippy",
            "--component",
            "rustfmt",
        ]
    )
    return cargo, rustup


def checkout(workspace: Path) -> None:
    if shutil.which("jj") is None:
        raise RuntimeError("CUDA-Oxide setup requires jj")
    if workspace.exists() and not (workspace / ".jj").is_dir():
        raise RuntimeError(f"Refusing to replace non-jj directory: {workspace}")
    if not workspace.exists():
        run(
            [
                "jj",
                "git",
                "clone",
                "https://github.com/NVlabs/cuda-oxide.git",
                str(workspace),
            ]
        )
    run(["jj", "git", "fetch"], cwd=workspace)
    run(["jj", "--ignore-immutable", "edit", CUDA_OXIDE_REV], cwd=workspace)


def toolchain_env() -> dict[str, str]:
    env = os.environ.copy()
    paths = [
        str(Path.home() / ".cargo/bin"),
        f"/usr/lib/llvm-{LLVM_MAJOR}/bin",
        "/usr/local/cuda/bin",
        env.get("PATH", ""),
    ]
    env.update(
        {
            "CUDA_HOME": str(CUDA_TOOLKIT_ROOT),
            "CUDA_PATH": str(CUDA_TOOLKIT_ROOT),
            "CUDA_TOOLKIT_PATH": str(CUDA_TOOLKIT_ROOT),
            "CUDA_OXIDE_LLC": f"/usr/bin/llc-{LLVM_MAJOR}",
            "LIBCLANG_PATH": f"/usr/lib/llvm-{LLVM_MAJOR}/lib",
            "LLVM_CONFIG_PATH": f"/usr/bin/llvm-config-{LLVM_MAJOR}",
            "PATH": os.pathsep.join(paths),
        }
    )
    return env


def setup(workspace: Path) -> dict[str, object]:
    timings = {}
    started = time.monotonic()
    install_packages()
    timings["system_packages"] = time.monotonic() - started
    cargo, _ = install_rust()
    timings["rust"] = time.monotonic() - started - timings["system_packages"]
    checkout(workspace)
    install_started = time.monotonic()
    expected_state = {
        "cuda_oxide_rev": CUDA_OXIDE_REV,
        "cuda_toolkit_version": CUDA_TOOLKIT_VERSION,
        "llvm_major": LLVM_MAJOR,
        "rust_toolchain": RUST_TOOLCHAIN,
    }
    cargo_oxide = Path.home() / ".cargo/bin/cargo-oxide"
    installed_state = None
    if TOOLCHAIN_STATE.exists():
        installed_state = json.loads(TOOLCHAIN_STATE.read_text())
    if cargo_oxide.exists() and installed_state == expected_state:
        print("Pinned cargo-oxide is already installed", flush=True)
    else:
        run(
            [
                str(cargo),
                f"+{RUST_TOOLCHAIN}",
                "install",
                "--path",
                str(workspace / "crates/cargo-oxide"),
                "--locked",
                "--force",
            ],
            env=toolchain_env(),
        )
        TOOLCHAIN_STATE.parent.mkdir(parents=True, exist_ok=True)
        TOOLCHAIN_STATE.write_text(json.dumps(expected_state, sort_keys=True) + "\n")
    timings["cargo_oxide"] = time.monotonic() - install_started
    backend_started = time.monotonic()
    run(
        [str(cargo), f"+{RUST_TOOLCHAIN}", "oxide", "setup"],
        cwd=workspace,
        env=toolchain_env(),
    )
    timings["backend"] = time.monotonic() - backend_started
    return timings


def exercise(workspace: Path, command: list[str]) -> dict[str, object]:
    cargo = Path.home() / ".cargo/bin/cargo"
    if not cargo.exists() or not workspace.exists():
        raise RuntimeError("Run the setup command first")
    seconds = run(
        [str(cargo), f"+{RUST_TOOLCHAIN}", "oxide", *command],
        cwd=workspace,
        env=toolchain_env(),
    )
    return {"command": command, "seconds": seconds}


def run_project(project: Path, command: list[str]) -> dict[str, object]:
    cargo = Path.home() / ".cargo/bin/cargo"
    if not cargo.exists() or not project.is_dir():
        raise RuntimeError("Run setup first and ensure the Baux repository is present")
    seconds = run(
        [str(cargo), f"+{RUST_TOOLCHAIN}", "oxide", *command],
        cwd=project,
        env=toolchain_env(),
    )
    return {"command": command, "project": str(project), "seconds": seconds}


def run_sanitize(project: Path) -> dict[str, object]:
    repo = project.resolve().parent
    executable = repo / "target/release/baux-cuda"
    if not executable.is_file():
        raise RuntimeError("Run the baux command before the sanitizer")
    command = [
        "compute-sanitizer",
        "--tool",
        "memcheck",
        "--error-exitcode",
        "99",
        str(executable),
        "resident",
    ]
    seconds = run(command, cwd=project, env=toolchain_env())
    return {"command": command, "project": str(project), "seconds": seconds}


def run_python(project: Path) -> dict[str, object]:
    repo = project.resolve().parent
    rust = repo / "rust"
    check = repo / "admin/ops/cuda_python.py"
    if not rust.is_dir() or not check.is_file():
        raise RuntimeError("The CUDA project must be inside an Baux checkout")

    env = toolchain_env()
    env.update(
        {
            "BAUX_FAISS_UNAVAILABLE": "1",
            "PYO3_PYTHON": sys.executable,
            "RUSTUP_TOOLCHAIN": RUST_TOOLCHAIN,
        }
    )
    cargo = Path.home() / ".cargo/bin/cargo"
    build = [
        str(cargo),
        f"+{RUST_TOOLCHAIN}",
        "oxide",
        "build",
        "--arch",
        "sm_75",
        "--device-codegen-crate",
        "baux_cuda_device",
        "--",
        "-p",
        "baux-py",
        "--features",
        "cuda",
        "--release",
    ]
    build_seconds = run(build, cwd=repo, env=env)
    extension = repo / "target/release/libbaux_rust.so"
    check_command = [sys.executable, str(check), str(extension)]
    check_seconds = run(check_command, cwd=repo, env=env)
    return {
        "build": build,
        "build_seconds": build_seconds,
        "check": check_command,
        "check_seconds": check_seconds,
    }


def _runactions(action: str, project: Path, result: dict[str, object]) -> None:
    if action in {"baux", "all"}:
        result["baux"] = run_project(
            project, ["run", "--arch", "sm_75", "--", "parity"]
        )
    if action in {"resident", "all"}:
        result["resident"] = run_project(
            project, ["run", "--arch", "sm_75", "--", "resident"]
        )
    if action in {"sanitize", "all"}:
        if action == "sanitize":
            result["resident"] = run_project(
                project, ["run", "--arch", "sm_75", "--", "resident"]
            )
        result["sanitize"] = run_sanitize(project)
    if action in {"bench", "all"}:
        result["bench"] = run_project(
            project, ["run", "--arch", "sm_75", "--", "bench"]
        )
    if action in {"python", "all"}:
        result["python"] = run_python(project)


def main(action: str, workspace: Path, project: Path) -> None:
    result: dict[str, object] = {
        "cuda_oxide_rev": CUDA_OXIDE_REV,
        "cuda_toolkit_version": CUDA_TOOLKIT_VERSION,
        "rust_toolchain": RUST_TOOLCHAIN,
    }
    if action in {"setup", "all"}:
        result["setup"] = setup(workspace)
    result["runtime"] = fingerprint()
    if action in {"doctor", "all"}:
        result["doctor"] = exercise(workspace, ["doctor"])
    if action in {"vecadd", "all"}:
        result["vecadd"] = exercise(workspace, ["run", "vecadd"])
    _runactions(action, project, result)
    result["ok"] = True
    click.echo(json.dumps(result, indent=2))


for _decorator in (
    click.option(
        "--project",
        type=click.Path(file_okay=False, path_type=Path),
        default=DEFAULT_PROJECT,
        show_default=True,
    ),
    click.option(
        "--workspace",
        type=click.Path(file_okay=False, path_type=Path),
        default=DEFAULT_WORKSPACE,
        show_default=True,
    ),
    click.argument(
        "action",
        type=click.Choice(
            [
                "fingerprint",
                "setup",
                "doctor",
                "vecadd",
                "baux",
                "resident",
                "sanitize",
                "bench",
                "python",
                "all",
            ]
        ),
    ),
    click.command(help=__doc__),
):
    main = _decorator(main)


if __name__ == "__main__":
    main()
