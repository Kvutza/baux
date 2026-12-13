"""Modal NVIDIA CUDA Tile IR runner executing the `baux` Python library in-process.

Builds a content-addressed `baux_rust` CUDA Tile IR extension (`baux-py` with
`--features cuda`) plus PTX/TileIR spill audit on CPU, caches the Python package
in Volumes v2, and runs identical `baux.baux_rust.fbt.train_boep` / `baux.experimental`
calls on H100, H200, or B200 GPUs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

_PARENTS = Path(__file__).resolve().parents
ROOT = _PARENTS[2] if len(_PARENTS) > 2 else Path("/opt/baux")
_CUDA_PIN = (
    json.loads((ROOT / "admin/pins.json").read_text(encoding="utf-8"))["cuda_oxide"]
    if (ROOT / "admin/pins.json").is_file()
    else {"rev": "", "rust_toolchain": ""}
)
_CUDA_OXIDE_REV, _RUST_TOOLCHAIN = _CUDA_PIN["rev"], _CUDA_PIN["rust_toolchain"]

REMOTE, WORK, CACHE = Path("/opt/baux"), Path("/work"), Path("/cache")
BINS, CORPORA, RUNS, CUBINS = (
    Path("/bins"),
    Path("/corpora"),
    Path("/runs"),
    Path("/cubins"),
)
_BASE_PATH = (
    "/root/.cargo/bin:/usr/lib/llvm-21/bin:/usr/local/cuda/bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)

app = modal.App("baux-cuda-boep")
build_cache = modal.Volume.from_name(
    "baux-buck-cache-v2", create_if_missing=True, version=2
)
bin_vol = modal.Volume.from_name("baux-cuda-bins-v2", create_if_missing=True, version=2)
cubin_vol = modal.Volume.from_name("baux-cubins-v2", create_if_missing=True, version=2)
corpora_vol = modal.Volume.from_name("baux-corpora", create_if_missing=True)
runs_vol = modal.Volume.from_name("baux-runs-v2", create_if_missing=True, version=2)

build_image = (
    modal.Image.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04", add_python="3.12")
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
        "command -v tileiras || (apt-get update && "
        "apt-get install -y --no-install-recommends cuda-tileiras-13-3)",
        "tileiras --version && tileiras --list-versions",
        "curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key "
        "| gpg --dearmor -o /usr/share/keyrings/apt.llvm.org.gpg",
        "echo 'deb [signed-by=/usr/share/keyrings/apt.llvm.org.gpg] "
        "https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main' "
        "> /etc/apt/sources.list.d/llvm.list",
        "apt-get update && apt-get install -y --no-install-recommends "
        "clang-21 libclang-common-21-dev libclang-21-dev lld-21 llvm-21 llvm-21-dev",
        "curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs "
        "| sh -s -- -y --profile minimal --default-toolchain none",
        f"/root/.cargo/bin/rustup toolchain install {_RUST_TOOLCHAIN} "
        "--profile minimal --component rust-src "
        "--component rustc-dev --component llvm-tools",
        "mkdir -p /opt/cuda-oxide && curl -fsSL "
        f"https://github.com/NVlabs/cuda-oxide/archive/{_CUDA_OXIDE_REV}.tar.gz "
        "| tar -xz --strip-components=1 -C /opt/cuda-oxide",
        f"PATH={_BASE_PATH} LLVM_CONFIG_PATH=/usr/bin/llvm-config-21 "
        f"LIBCLANG_PATH=/usr/lib/llvm-21/lib "
        f"/root/.cargo/bin/cargo +{_RUST_TOOLCHAIN} install "
        "--path /opt/cuda-oxide/crates/cargo-oxide --locked --force",
        f"cd /opt/cuda-oxide && PATH={_BASE_PATH} "
        "LLVM_CONFIG_PATH=/usr/bin/llvm-config-21 "
        "LIBCLANG_PATH=/usr/lib/llvm-21/lib CUDA_OXIDE_LLC=/usr/bin/llc-21 "
        f"CUDA_HOME=/usr/local/cuda RUSTUP_TOOLCHAIN={_RUST_TOOLCHAIN} "
        "/root/.cargo/bin/cargo oxide setup",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "CUDA_PATH": "/usr/local/cuda",
            "CUDA_TOOLKIT_PATH": "/usr/local/cuda",
            "CUDA_OXIDE_LLC": "/usr/bin/llc-21",
            "CUDA_OXIDE_BACKEND": (
                "/opt/cuda-oxide/crates/rustc-codegen-cuda/target/"
                "x86_64-unknown-linux-gnu/debug/librustc_codegen_cuda.so"
            ),
            "LIBCLANG_PATH": "/usr/lib/llvm-21/lib",
            "LLVM_CONFIG_PATH": "/usr/bin/llvm-config-21",
            "RUSTUP_TOOLCHAIN": _RUST_TOOLCHAIN,
            "PATH": _BASE_PATH,
        }
    )
)
gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.3.0-runtime-ubuntu24.04", add_python="3.12"
    )
    .uv_pip_install("numpy==2.2.5", "click==8.5.0", "rich")
    .run_commands(
        "command -v tileiras || (apt-get update && "
        "apt-get install -y --no-install-recommends cuda-tileiras-13-3 && "
        "rm -rf /var/lib/apt/lists/*)",
        "tileiras --version && tileiras --list-versions",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "CUDA_TOOLKIT_PATH": "/usr/local/cuda",
            "PATH": (
                "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin"
            ),
        }
    )
)
corpus_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "tiktoken==0.12.0", "datasets==3.6.0", "numpy==2.2.5"
)
if modal.is_local():
    _OPS = str(ROOT / "admin/ops")
    if _OPS not in sys.path:
        sys.path.insert(0, _OPS)
    from cuda_digest import (
        ADMIN_ROOT_FILES,
        BUILD_ROOT_DIRS,
        BUILD_ROOT_FILES,
        SUBTREE_IGNORE,
    )

    for _name in BUILD_ROOT_DIRS:
        build_image = build_image.add_local_dir(
            ROOT / _name, str(REMOTE / _name), ignore=list(SUBTREE_IGNORE)
        )
    for _name in (*BUILD_ROOT_FILES, *ADMIN_ROOT_FILES):
        build_image = build_image.add_local_file(ROOT / _name, str(REMOTE / _name))
    build_image = (
        build_image.add_local_file(
            ROOT / "admin/ops/modal_audit.py", "/root/modal_audit.py"
        )
        .add_local_file(ROOT / "admin/ops/boep_build.py", "/root/boep_build.py")
        .add_local_file(ROOT / "admin/ops/cuda_env.py", "/root/cuda_env.py")
    )
    gpu_image = gpu_image.add_local_file(
        ROOT / "admin/ops/boep_gpu.py", "/root/boep_gpu.py"
    ).add_local_file(ROOT / "admin/ops/boep_pyapi.py", "/root/boep_pyapi.py")
    corpus_image = corpus_image.add_local_file(
        ROOT / "admin/ops/modal_corpus.py", "/root/modal_corpus.py"
    )

_NO_CORPUS = (
    "tile-parity",
    "py-parity",
    "tile-tune",
    "mhc-profile",
    "check",
    "audit",
)


def _volhas(vol: modal.Volume, directory: str, names: tuple[str, ...]) -> bool:
    try:
        present = {Path(entry.path).name for entry in vol.listdir(directory)}
    except Exception:
        return False
    return all(name in present for name in names)


def _stream(
    cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None
) -> str:
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    if (rc := proc.wait()) != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")
    return "".join(lines)


def _bundle(src_sha: str) -> Path:
    return BINS / f"baux-py312-cuda-{src_sha}"


def _auditpath(cuda_sha: str, sm: int) -> Path:
    return BINS / f"baux-cuda-audit-{cuda_sha}-sm{sm}.txt"


@app.function(
    image=build_image,
    cpu=16,
    memory=32768,
    scaledown_window=300,
    timeout=1800,
    volumes={str(CACHE): build_cache, str(BINS): bin_vol, str(CUBINS): cubin_vol},
)
def build_cuda(src_sha: str, cuda_sha: str, sm: int) -> str:
    """CPU-only native Buck2 build of pure-TileIR `baux_rust` and `baux-tile`."""
    bin_vol.reload()
    pkg_dir = _bundle(src_sha)
    audit_file = _auditpath(cuda_sha, sm)
    if pkg_dir.is_dir() and audit_file.is_file():
        return audit_file.read_text(encoding="utf-8")
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from boep_build import BuildPaths, build_bundle

    paths = BuildPaths(REMOTE, WORK, CACHE, CUBINS, pkg_dir, audit_file, sm)
    report = build_bundle(paths, _stream, build_cache.commit)
    bin_vol.commit()
    cubin_vol.commit()
    return report


@app.function(
    image=corpus_image,
    cpu=4,
    memory=16384,
    scaledown_window=2,
    timeout=3600,
    volumes={str(CORPORA): corpora_vol},
)
def prep_slowrun(corpus_key: str = "slowrun_gpt2_100m") -> dict[str, Any]:
    """Stream FineWeb sample-10BT and pack qlabs-eng/slowrun V=50,257 BAUXPTN1."""
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from modal_corpus import SLOWRUN_1B, pack_slowrun

    target = CORPORA / corpus_key
    manifest_path = target / "manifest.json"
    if manifest_path.is_file() and (target / "train.bauxptn").is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    train_toks = 1_001_000_000 if corpus_key == SLOWRUN_1B else 100_000_000
    manifest = pack_slowrun(target, train_tokens=train_toks, recipe_id=corpus_key)
    corpora_vol.commit()
    return manifest


@app.function(
    image=gpu_image,
    gpu="H100",
    cpu=8,
    scaledown_window=60,
    timeout=28800,
    volumes={
        str(BINS): bin_vol.with_mount_options(read_only=True),
        str(CUBINS): cubin_vol,
        str(CORPORA): corpora_vol.with_mount_options(read_only=True),
        str(RUNS): runs_vol,
    },
)
def run_gpu(cfg: dict[str, Any]) -> dict[str, Any]:
    """Slim GPU worker executing `import baux` directly against CUDA Tile IR."""
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from boep_gpu import RunVols, dispatch_gpu

    bin_vol.reload()

    vols = RunVols(
        cubins=CUBINS,
        corpora=CORPORA,
        runs=RUNS,
        reload_cubins=cubin_vol.reload,
        commit_cubins=cubin_vol.commit,
        commit_runs=runs_vol.commit,
    )
    return dispatch_gpu(cfg, _bundle(str(cfg["src_sha"])), vols, _stream)


def _ensure(
    corpus_key: str,
    src_sha: str,
    cuda_sha: str,
    action: str,
    sm: int,
) -> None:
    need_corpus = action not in _NO_CORPUS
    need_build = action != "prep-corpus"
    bundle_name = f"baux-py312-cuda-{src_sha}"
    audit_name = _auditpath(cuda_sha, sm).name
    need_pkg = need_build and not _volhas(bin_vol, "/", (bundle_name, audit_name))
    is_slowrun = corpus_key in ("slowrun_gpt2_100m", "slowrun_gpt2_1b")
    need_cor = (
        need_corpus
        and is_slowrun
        and not _volhas(
            corpora_vol,
            f"/{corpus_key}",
            ("train.bauxptn", "validation.bauxptn", "manifest.json"),
        )
    )
    pkg_call = build_cuda.spawn(src_sha, cuda_sha, sm) if need_pkg else None
    cor_call = prep_slowrun.spawn(corpus_key) if need_cor else None
    if need_build:
        state = "building on CPU" if need_pkg else "cache hit"
        print(f"Python CUDA package {state}: {bundle_name}.", flush=True)
    if is_slowrun and need_corpus:
        state = "materializing on CPU" if need_cor else "cache hit"
        print(f"Corpus {state}: {corpus_key}.", flush=True)
    if pkg_call is not None:
        pkg_call.get()
    if cor_call is not None:
        manifest = cor_call.get()
        print(f"Corpus ready: {manifest['splits']}", flush=True)


@app.local_entrypoint()
def main(
    action: str = "train",
    gpu: str = "H100",
    corpus: str = "fineweb-slowrun-100m-v1",
    rounds: int = 128,
    *,
    reps: int = 1,
    log_out: str = "",
    spec_json: str = "",
    result_json: str = "",
    extra: str = "",
) -> None:
    ops_dir = str(ROOT / "admin/ops")
    if ops_dir not in sys.path:
        sys.path.insert(0, ops_dir)
    from modal_spec import (
        build_jobs,
        gpu_sm,
        resolve_cfg,
        source_hashes,
        write_outputs,
    )

    base: dict[str, Any] = {
        "action": action,
        "gpu": gpu,
        "corpus": corpus,
        "arch": "mhc4",
        "mode": "newton-polar",
        "pull": "expect",
        "dtype": "bf16",
        "rounds": rounds,
        "reps": reps,
        "tokens": 4096,
        "val_interval": 64,
        "lr": 0.0015,
        "lr_embed": 0.0005,
        "ridge": 0.01,
        "decay": 0.01,
        "momentum": 0.9,
        "schedule": "wsd",
        "cold": 2,
        "kron_rank": 8,
        "polar_steps": 5,
        "tied_cap": 0.0,
        "ada_ns": False,
        "kacz_iters": 0,
        "kacz_vel": 0.0,
        "metric_gs": False,
        "secant": 0.0,
        "shortlist_k": 8,
        "bpt": 0.0,
        "skip_checks": False,
        "schedule_path": "",
    }
    cfg, corpus_key = resolve_cfg(base, spec_json, extra)
    src_sha, toml_sha = source_hashes(ROOT)
    sm = gpu_sm(str(cfg["gpu"]))
    _ensure(corpus_key, src_sha, toml_sha, str(cfg["action"]), sm)
    if cfg["action"] in ("audit", "prep-corpus"):
        return
    jobs = build_jobs(cfg, src_sha, corpus_key)
    worker = run_gpu.with_options(gpu=str(cfg["gpu"]))
    results = list(worker.map(jobs)) if len(jobs) > 1 else [worker.remote(jobs[0])]
    write_outputs(results, result_json, log_out)
