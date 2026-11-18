"""Modal NVIDIA CUDA Tile IR runner executing the `baux` Python library in-process.

Builds a content-addressed `baux_rust` CUDA Tile IR extension (`baux-py` with
`--features cuda`) plus PTX/TileIR spill audit on CPU, caches the Python package
in Volumes v2, and runs identical `baux.baux_rust.fbt.train_boep` / `baux.experimental`
calls on H100, H200, or B200 GPUs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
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
BUILD_IGNORED = sorted(
    {
        ".beads",
        ".buck2-tools",
        ".cache",
        ".git",
        ".jj",
        ".lake",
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
        "experiments",
        "forest",
        "lean",
        "notebooks",
        "ocaml",
        "performance",
        "research",
        "results",
        "target",
    }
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
    .uv_pip_install("numpy==2.2.5", "click==8.5.0")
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
    build_image = build_image.add_local_dir(
        ROOT, str(REMOTE), ignore=BUILD_IGNORED
    ).add_local_file(ROOT / "admin/ops/modal_audit.py", "/root/modal_audit.py")
    corpus_image = corpus_image.add_local_file(
        ROOT / "admin/ops/modal_corpus.py", "/root/modal_corpus.py"
    )


def _volhas(vol: modal.Volume, directory: str, names: tuple[str, ...]) -> bool:
    try:
        present = {Path(entry.path).name for entry in vol.listdir(directory)}
    except Exception:
        return False
    return all(name in present for name in names)


def _cudaenv() -> dict[str, str]:
    env = os.environ.copy()
    cuda_home = env.get("CUDA_HOME", "/usr/local/cuda")
    env.update(
        {
            "BUCK_ISOLATION_DIR": "cuda-py312",
            "BAUX_CUDA_ARCH": "sm_80",
            "CUDA_HOME": cuda_home,
            "CUDA_PATH": cuda_home,
            "CUDA_TOOLKIT_PATH": cuda_home,
            "CUDA_OXIDE_LLC": "/usr/bin/llc-21",
            "LIBCLANG_PATH": "/usr/lib/llvm-21/lib",
            "LLVM_CONFIG_PATH": "/usr/bin/llvm-config-21",
            "PYO3_PYTHON": sys.executable,
            "TILEIR_CACHE_DIR": str(CUBINS),
            "BUCK2_CACHE_DIR": str(CACHE / "re-cas"),
            "PATH": (
                f"/root/.cargo/bin:/usr/lib/llvm-21/bin:{cuda_home}/bin:"
                f"{env.get('PATH', '')}"
            ),
        }
    )
    return env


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


def _stagework() -> Path:
    """Sync `/opt/baux` into fast local NVMe `/work`, keeping warm `buck-out`."""
    WORK.mkdir(parents=True, exist_ok=True)
    keep = {"buck-out", ".buck2-tools"}
    seen: set[Path] = set()
    for root, dirs, files in os.walk(REMOTE):
        rel_dir = Path(root).relative_to(REMOTE)
        if rel_dir == Path("."):
            dirs[:] = [d for d in dirs if d not in keep]
        dst_dir = WORK / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            rel = rel_dir / name
            seen.add(rel)
            src = Path(root) / name
            dst = WORK / rel
            if (
                dst.is_file()
                and not dst.is_symlink()
                and dst.stat().st_size == src.stat().st_size
                and dst.read_bytes() == src.read_bytes()
            ):
                continue
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            shutil.copy2(src, dst)
    for root, dirs, files in os.walk(WORK, topdown=True):
        rel_dir = Path(root).relative_to(WORK)
        if rel_dir == Path("."):
            dirs[:] = [d for d in dirs if d not in keep]
        for name in files:
            rel = rel_dir / name
            if rel not in seen:
                (WORK / rel).unlink(missing_ok=True)
    tools_cache = CACHE / "buck2-tools"
    tools_cache.mkdir(parents=True, exist_ok=True)
    tools_link = WORK / ".buck2-tools"
    if not tools_link.is_symlink():
        if tools_link.exists():
            shutil.rmtree(tools_link)
        tools_link.symlink_to(tools_cache, target_is_directory=True)
    return WORK / "buck-out"


def _bundle(src_sha: str) -> Path:
    return BINS / f"baux-py312-cuda-{src_sha}"


def _auditpath(cuda_sha: str) -> Path:
    return BINS / f"baux-cuda-audit-{cuda_sha}.txt"


@app.function(
    image=build_image,
    cpu=16,
    memory=32768,
    scaledown_window=300,
    timeout=1800,
    volumes={str(CACHE): build_cache, str(BINS): bin_vol, str(CUBINS): cubin_vol},
)
def build_cuda(src_sha: str, cuda_sha: str) -> str:
    """CPU-only native Buck2 build of pure-TileIR `baux_rust` and `baux-tile`."""
    pkg_dir = _bundle(src_sha)
    audit_file = _auditpath(cuda_sha)
    if pkg_dir.is_dir() and audit_file.is_file():
        return audit_file.read_text(encoding="utf-8")

    env = _cudaenv()
    _stagework()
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
    try:
        out = _stream(cmd, WORK, env)
    finally:
        subprocess.run(["pkill", "-TERM", "bazel-remote"], check=False)
        build_cache.commit()
    lines = out.splitlines()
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

    if audit_file.is_file():
        report = audit_file.read_text(encoding="utf-8")
        print(f"Audit cache hit: {audit_file.name}", flush=True)
    else:
        report = _stream([str(built_bin), "tile-audit", "--sm", "90"], WORK, env)
        audit_file.write_text(report, encoding="utf-8")

    ext_suffix = (
        sysconfig.get_config_var("EXT_SUFFIX") or ".cpython-312-x86_64-linux-gnu.so"
    )
    tmp_dir = pkg_dir.with_suffix(".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(WORK / "python/baux", tmp_dir / "baux")
    shutil.copy2(built_so, tmp_dir / "baux" / f"baux_rust{ext_suffix}")
    shutil.copy2(built_bin, tmp_dir / "baux-tile")
    os.chmod(tmp_dir / "baux-tile", 0o700)
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    tmp_dir.replace(pkg_dir)
    bin_vol.commit()
    cubin_vol.commit()
    return report


@app.function(
    image=corpus_image,
    cpu=4,
    memory=16384,
    scaledown_window=2,
    timeout=1800,
    volumes={str(CORPORA): corpora_vol},
)
def prep_slowrun() -> dict[str, Any]:
    """Stream FineWeb sample-10BT and pack qlabs-eng/slowrun V=50,257 BAUXPTN1."""
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from modal_corpus import SLOWRUN_KEY, pack_slowrun

    target = CORPORA / SLOWRUN_KEY
    manifest_path = target / "manifest.json"
    if manifest_path.is_file() and (target / "train.bauxptn").is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = pack_slowrun(target)
    corpora_vol.commit()
    return manifest


def _pyparity(pkg_dir: Path) -> str:
    import numpy as np

    sys.path.insert(0, str(pkg_dir))
    import baux
    from baux import experimental as exp

    lines: list[str] = []
    idx = np.arange(65, dtype=np.uint32)
    toks = (((idx % 8) * 7 + 3) % 128)[:-1].copy()
    lbls = (((idx % 8) * 7 + 3) % 128)[1:].copy()
    model = exp.Mhc(
        layers=2,
        d_model=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ffn_width=64,
        experts=4,
        top_k=2,
        vocab=128,
        context=64,
        shortlist_k=8,
    )
    for mode in ("polar", "rmt-polar", "newton-polar", "kron-polar"):
        opt = exp.boep(mode=mode, lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
        sc = exp.init(model, opt, key=baux.key(7), steps=4, device="cpu")
        sg = exp.init(model, opt, key=baux.key(7), steps=4, device="cuda")
        lc0, lg0 = exp.loss(sc, toks, lbls), exp.loss(sg, toks, lbls)
        sc, _ = exp.step(sc, toks, lbls)
        sg, mg = exp.step(sg, toks, lbls)
        lc1, lg1 = exp.loss(sc, toks, lbls), exp.loss(sg, toks, lbls)
        diff = abs(lc1 - lg1)
        lines.append(
            f"py-parity {mode}: cpu={lc0:.4f}->{lc1:.4f} cuda={lg0:.4f}->{lg1:.4f} "
            f"diff={diff:.2e} step_wall_ms={mg.step_wall_ms:.2f}"
        )
        if not np.isfinite(lg1) or diff > 5e-3 or not (lg1 < lg0):
            raise RuntimeError(f"CUDA Tile IR parity failed for {mode}: {lines[-1]}")
    return "\n".join(lines) + "\n"


def _pytrain(pkg_dir: Path, corpus_dir: Path, cfg: dict[str, Any]) -> dict[str, float]:
    sys.path.insert(0, str(pkg_dir))
    from baux import baux_rust

    kwargs: dict[str, Any] = {
        "arch": str(cfg.get("arch", "mhc4")),
        "rounds": int(cfg["rounds"]),
        "tokens": int(cfg["tokens"]),
        "val_interval": int(cfg.get("val_interval", 64)),
        "save_interval": int(cfg.get("save_interval", 512)),
        "lr": float(cfg["lr"]),
        "lr_embed": float(cfg["lr_embed"]),
        "ridge": float(cfg["ridge"]),
        "decay": float(cfg.get("decay", 0.01)),
        "momentum": float(cfg.get("momentum", 0.9)),
        "schedule": str(cfg.get("schedule", "wsd")),
        "seed": int(cfg["seed"]) if cfg.get("seed") is not None else 42,
        "skip_preflight": bool(cfg.get("skip_checks", False)),
        "device": "cuda",
        "mode": str(cfg.get("mode", "newton-polar")),
        "dtype": str(cfg.get("dtype", "bf16")),
        "pull": str(cfg.get("pull", "expect")),
        "cold": int(cfg.get("cold", 2)),
        "kron_rank": int(cfg.get("kron_rank", 8)),
        "polar_steps": int(cfg.get("polar_steps", 5)),
        "tied_cap": float(cfg.get("tied_cap", 0.0)),
        "ada_ns": bool(cfg.get("ada_ns", False)),
        "kacz_iters": int(cfg.get("kacz_iters", 0)),
        "kacz_vel": float(cfg.get("kacz_vel", 0.0)),
        "metric_gs": bool(cfg.get("metric_gs", False)),
        "shortlist_k": int(cfg.get("shortlist_k", 8)),
    }
    for key, arg in (
        ("layers", "layers"),
        ("width", "width"),
        ("heads", "q_heads"),
        ("kv_heads", "kv_heads"),
        ("head_dim", "head_dim"),
        ("ff", "ff_dim"),
        ("experts", "experts"),
        ("top_k", "top_k"),
        ("save_path", "save_path"),
        ("load_path", "load_path"),
        ("schedule_path", "manifest_path"),
    ):
        val = cfg.get(key)
        if val not in (None, ""):
            kwargs[arg] = val
    return dict(baux_rust.fbt.train_boep(str(corpus_dir), **kwargs))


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
    import time

    os.environ["TILEIR_CACHE_DIR"] = str(CUBINS)
    cubin_vol.reload()
    before_cubins = sum(1 for _ in CUBINS.glob("*.cubin")) if CUBINS.is_dir() else 0
    started = time.monotonic()

    def _synccubins() -> str:
        after = sum(1 for _ in CUBINS.glob("*.cubin")) if CUBINS.is_dir() else 0
        added = max(0, after - before_cubins)
        if added > 0:
            cubin_vol.commit()
        elapsed = time.monotonic() - started
        line = (
            f"cubin-cache: before={before_cubins} added={added} wall_s={elapsed:.2f}\n"
        )
        print(line, end="", flush=True)
        return line

    pkg_dir = _bundle(str(cfg["src_sha"]))
    if not pkg_dir.is_dir():
        raise RuntimeError(f"Prebuilt Python CUDA bundle missing at {pkg_dir}")
    logs = [
        _stream(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"]
        )
    ]
    action = str(cfg["action"])
    if action == "tile-parity":
        logs.append(_stream([str(pkg_dir / "baux-tile"), "tile-parity"]))
        logs.append(_synccubins())
        return {"log": "".join(logs), "record": None}
    if action == "mhc-profile":
        logs.append(_stream([str(pkg_dir / "baux-tile"), "mhc-profile"]))
        logs.append(_synccubins())
        return {"log": "".join(logs), "record": None}
    if action == "py-parity":
        out = _pyparity(pkg_dir)
        print(out, end="", flush=True)
        logs.append(out)
        logs.append(_synccubins())
        return {"log": "".join(logs), "record": None}
    if action == "tile-tune":
        cmd = [str(pkg_dir / "baux-tile"), "tile-tune"]
        for key, flag in (
            ("budget", "--budget"),
            ("dtype", "--dtype"),
            ("m", "--m"),
            ("n", "--n"),
            ("k", "--k"),
        ):
            if cfg.get(key) not in (None, 0, ""):
                cmd.extend([flag, str(cfg[key])])
        logs.append(_stream(cmd))
        logs.append(_synccubins())
        return {"log": "".join(logs), "record": None}
    if not cfg.get("skip_checks"):
        out = _pyparity(pkg_dir)
        print(out, end="", flush=True)
        logs.append(out)
    if action == "check":
        logs.append(_synccubins())
        return {"log": "".join(logs), "record": None}

    corpus_dir, run_dir = CORPORA / str(cfg["corpus_key"]), RUNS / str(cfg["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    report = _pytrain(pkg_dir, corpus_dir, cfg)
    summary = json.dumps(report, sort_keys=True) + "\n"
    print(f"BOEP_PY_DONE: {summary}", end="", flush=True)
    logs.append(summary)
    logs.append(_synccubins())
    (run_dir / "train.log").write_text("".join(logs), encoding="utf-8")
    (run_dir / "metrics.json").write_text(summary, encoding="utf-8")
    runs_vol.commit()
    return {"log": "".join(logs), "record": report, "run_dir": str(run_dir)}


def _ensure(
    corpus_key: str, src_sha: str, cuda_sha: str, need_corpus: bool = True
) -> None:
    bundle_name = f"baux-py312-cuda-{src_sha}"
    audit_name = f"baux-cuda-audit-{cuda_sha}.txt"
    need_pkg = not _volhas(bin_vol, "/", (bundle_name, audit_name))
    need_cor = (
        need_corpus
        and corpus_key == "slowrun_gpt2_100m"
        and not _volhas(
            corpora_vol,
            f"/{corpus_key}",
            ("train.bauxptn", "validation.bauxptn", "manifest.json"),
        )
    )
    pkg_call = build_cuda.spawn(src_sha, cuda_sha) if need_pkg else None
    cor_call = prep_slowrun.spawn() if need_cor else None
    state = "building on CPU" if need_pkg else "cache hit"
    print(f"Python CUDA package {state}: {bundle_name}.", flush=True)
    if corpus_key == "slowrun_gpt2_100m":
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
    from modal_spec import build_jobs, resolve_cfg, source_hashes, write_outputs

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
        "shortlist_k": 8,
        "bpt": 0.0,
        "skip_checks": False,
        "schedule_path": "",
    }
    cfg, corpus_key = resolve_cfg(base, spec_json, extra)
    src_sha, toml_sha = source_hashes(ROOT)
    no_corpus = (
        "tile-parity",
        "py-parity",
        "tile-tune",
        "mhc-profile",
        "check",
        "audit",
    )
    _ensure(
        corpus_key,
        src_sha,
        toml_sha,
        need_corpus=cfg["action"] not in no_corpus,
    )
    if cfg["action"] == "audit":
        return
    jobs = build_jobs(cfg, src_sha, corpus_key)
    worker = run_gpu.with_options(gpu=str(cfg["gpu"]))
    results = list(worker.map(jobs)) if len(jobs) > 1 else [worker.remote(jobs[0])]
    write_outputs(results, result_json, log_out)
