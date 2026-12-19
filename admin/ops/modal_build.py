from __future__ import annotations

import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import modal

_parents = Path(__file__).resolve().parents
ROOT = _parents[2] if len(_parents) > 2 else Path("/opt/baux")
_OPS_DIR = str(ROOT / "admin" / "ops")
if _OPS_DIR not in sys.path:
    sys.path.insert(0, _OPS_DIR)

from cuda_env import (
    cuda_env,
    remove_path,
    run_cudabin,
    run_prebuilt,
    run_pyhermetic,
    stage_tilebin,
    start_recache,
    stop_recache,
    sync_tree,
)

_PINS = ROOT / "admin" / "pins.json"
_CUDA_PIN = (
    json.loads(_PINS.read_text(encoding="utf-8"))["cuda_oxide"]
    if _PINS.is_file()
    else {"rev": "", "rust_toolchain": ""}
)
_CUDA_OXIDE_REV = _CUDA_PIN["rev"]
_RUST_TOOLCHAIN = _CUDA_PIN["rust_toolchain"]
REMOTE = Path("/opt/baux")
WORK = Path("/work")
CACHE = Path("/cache")
BINS = Path("/bins")
CUBINS = Path("/cubins")
ARTIFACTS = Path("/artifacts")

app = modal.App("baux-cuda")
build_cache = modal.Volume.from_name(
    "baux-buck-cache-v2", create_if_missing=True, version=2
)
bin_vol = modal.Volume.from_name("baux-cuda-bins-v2", create_if_missing=True, version=2)
cubin_vol = modal.Volume.from_name("baux-cubins-v2", create_if_missing=True, version=2)
artifacts = modal.Volume.from_name("baux-artifacts", create_if_missing=True)

cuda_base = modal.Image.from_registry(
    "nvidia/cuda:13.3.0-devel-ubuntu24.04", add_python="3.14"
)
cuda_image = verify_image = cuda_base

# GPU parity runs only prebuilt `baux-tile` binaries: no rustc, LLVM, or Buck2.
runtime_image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.3.0-runtime-ubuntu24.04", add_python="3.14"
    )
    .run_commands(
        "command -v tileiras || (apt-get update && "
        "apt-get install -y --no-install-recommends cuda-tileiras-13-3 && "
        "rm -rf /var/lib/apt/lists/*)",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "PATH": "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:"
            "/usr/sbin:/usr/bin:/sbin:/bin",
        }
    )
)


# Containers import this module without the source tree: assemble images locally.
if modal.is_local():
    from cuda_cmds import oxide_commands

    cuda_base = (
        cuda_base.apt_install(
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
        .run_commands(*oxide_commands(_RUST_TOOLCHAIN, _CUDA_OXIDE_REV))
        .apt_install("patchelf")
        .uv_pip_install("auditwheel")
    )

    def _mountsrc(img: modal.Image) -> modal.Image:
        """Mount only the allowlisted Buck2 build roots into `REMOTE`."""
        from cuda_digest import (
            ADMIN_ROOT_FILES,
            BUILD_ROOT_DIRS,
            BUILD_ROOT_FILES,
            SUBTREE_IGNORE,
        )

        for name in BUILD_ROOT_DIRS:
            img = img.add_local_dir(
                ROOT / name, str(REMOTE / name), ignore=list(SUBTREE_IGNORE)
            )
        for name in (*BUILD_ROOT_FILES, *ADMIN_ROOT_FILES):
            img = img.add_local_file(ROOT / name, str(REMOTE / name))
        return img.add_local_file(ROOT / "admin/ops/cuda_env.py", "/root/cuda_env.py")

    cuda_image = _mountsrc(cuda_base)
    runtime_image = runtime_image.add_local_file(
        ROOT / "admin/ops/cuda_env.py", "/root/cuda_env.py"
    )
    # JAX reaches the resident posterior via DLPack; match the CUDA 13 wheel.
    verify_image = _mountsrc(
        cuda_base.uv_pip_install("jax[cuda13]", "torch")
        .uv_pip_install("libcuvs-cu13", extra_index_url="https://pypi.nvidia.com")
        .uv_pip_install(
            "botorch>=0.18.1,<0.19",
            "ax-platform>=1.3.1,<1.4",
            "certifi>=2026.10.19",
            "optuna>=5.0,<5.1",
            "pip>=26.2.2",
            "pytest",
        )
    )


def run(command: list[str], *, cwd: Path = WORK) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def prepare() -> subprocess.Popen | None:
    """Stage `/work` and start the RE cache; callers must `stop_recache` the handle."""
    sync_tree(REMOTE, WORK, {"buck-out", ".buck2-tools"})
    (CACHE / "buck2-tools").mkdir(parents=True, exist_ok=True)
    cargo = CACHE / "home" / ".cargo"
    cargo.mkdir(parents=True, exist_ok=True)
    if not (cargo / "bin" / "cargo-oxide").exists():
        shutil.copytree("/root/.cargo/bin", cargo / "bin", dirs_exist_ok=True)
    # Mutable compiler/linker outputs stay on local disk. Persist downloads and
    # completed wheel artifacts, not the linker's active output filesystem.
    if not (WORK / ".buck2-tools").is_symlink():
        remove_path(WORK / ".buck2-tools")
        (WORK / ".buck2-tools").symlink_to(
            CACHE / "buck2-tools", target_is_directory=True
        )
    proc = start_recache(CACHE)
    (WORK / ".buckconfig.local").write_text(
        "[buck2_re_client]\n"
        "engine_address = grpc://127.0.0.1:9092\n"
        "action_cache_address = grpc://127.0.0.1:9092\n"
        "cas_address = grpc://127.0.0.1:9092\n",
        encoding="utf-8",
    )
    return proc


def _cachedwheel(source: str) -> str | None:
    """Return the cached wheel for exactly `source`, never another digest's."""
    directory = ARTIFACTS / source
    existing = sorted(directory.glob("*.whl")) if directory.is_dir() else []
    if len(existing) == 1:
        return existing[0].relative_to(ARTIFACTS).as_posix()
    return None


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
    image=cuda_image,
    cpu=8,
    memory=16_384,
    scaledown_window=300,
    timeout=3_600,
    volumes={CACHE: build_cache, ARTIFACTS: artifacts},
)
def build(source: str) -> str:
    artifacts.reload()
    if cached := _cachedwheel(source):
        return cached
    proc = prepare()
    try:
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
            env=cuda_env(),
            text=True,
        ).strip()
    finally:
        stop_recache(proc)
        build_cache.commit()
    wheel = Path(output.splitlines()[-1])
    if not wheel.is_file():
        raise RuntimeError(f"wheel output does not exist: {wheel}")
    audited = _repairwheel(wheel)
    destination = ARTIFACTS / source / audited.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(audited, destination)
    artifacts.commit()
    return destination.relative_to(ARTIFACTS).as_posix()


@app.function(
    image=verify_image,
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
    env = cuda_env()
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


def digest() -> str:
    from cuda_digest import source_digest

    return source_digest(
        ROOT,
        {
            Path("BUCK"),
            Path(".buckconfig"),
            Path("admin/ops/cuda_cmds.py"),
            Path("admin/ops/cuda_digest.py"),
            Path("admin/ops/cuda_env.py"),
            Path("admin/ops/modal_build.py"),
        },
    )


def _emitresult(result: dict) -> None:
    print(json.dumps(result, indent=2))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])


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


def _tilepath(src_sha: str) -> Path:
    return BINS / f"baux-tile-{src_sha}"


def _auditmark(src_sha: str, sm: int) -> Path:
    return BINS / f"baux-tile-{src_sha}-sm{sm}.audit"


@app.function(
    image=cuda_image,
    cpu=16,
    memory=32_768,
    scaledown_window=300,
    timeout=3_600,
    volumes={CACHE: build_cache, BINS: bin_vol, CUBINS: cubin_vol},
)
def build_tile(src_sha: str, cuda_sha: str, sm: int = 90) -> str:
    """CPU-only build of `baux-tile`, staged into `/bins`, cubins pre-warmed."""
    bin_vol.reload()
    binary, mark = _tilepath(src_sha), _auditmark(src_sha, sm)
    if binary.is_file() and mark.is_file():
        return binary.name
    proc = prepare()
    env = cuda_env()
    try:
        if not binary.is_file():
            stage_tilebin(WORK, env, binary)
    finally:
        stop_recache(proc)
        build_cache.commit()
    cubin_vol.reload()
    subprocess.run(
        [str(binary), "tile-audit", "--sm", str(sm)], cwd=WORK, env=env, check=True
    )
    mark.write_text(cuda_sha, encoding="utf-8")
    bin_vol.commit()
    cubin_vol.commit()
    return binary.name


def _tilerun(src_sha: str, args: list[str], tails: tuple[int, int]) -> dict:
    bin_vol.reload()
    binary = _tilepath(src_sha)
    if not binary.is_file():
        raise RuntimeError(f"prebuilt baux-tile missing: {binary}")
    cubin_vol.reload()
    return run_prebuilt(binary, args, tails, CUBINS, cubin_vol.commit)


def _prebuilt(gpu: str) -> str:
    """Hash sources, build `baux-tile` on CPU unless cached, return the source SHA."""
    from modal_spec import gpu_sm, source_hashes

    src_sha, cuda_sha = source_hashes(ROOT)
    sm = gpu_sm(gpu)
    try:
        have = {Path(e.path).name for e in bin_vol.listdir("/")}
    except Exception:
        have = set()
    if _tilepath(src_sha).name not in have or _auditmark(src_sha, sm).name not in have:
        print(f"building baux-tile on CPU: {src_sha} sm{sm}", flush=True)
        build_tile.remote(src_sha, cuda_sha, sm)
    return src_sha


_GPUVOLS = {BINS: bin_vol.with_mount_options(read_only=True), CUBINS: cubin_vol}


@app.function(
    image=runtime_image,
    gpu="H100",
    cpu=4,
    memory=16_384,
    timeout=3_600,
    volumes=_GPUVOLS,
)
def topk_parity(src_sha: str) -> dict:
    """Run the prebuilt TileIR TopK parity suites on a real GPU."""
    return _tilerun(
        src_sha,
        ["tile-parity", "topk", "segment", "scan", "diff", "knn", "attns", "sparse"],
        (40, 12000),
    )


@app.local_entrypoint()
def topk(gpu: str = "H100") -> None:
    src_sha = _prebuilt(gpu)
    _emitresult(topk_parity.with_options(gpu=gpu).remote(src_sha))


@app.function(
    image=cuda_image,
    gpu="L4",
    cpu=8,
    memory=32_768,
    timeout=3_600,
    volumes={CACHE: build_cache},
)
def diffusion_golden() -> dict:
    """Build baux-cuda-bin and run the diffusion-check golden on a real GPU."""
    # NOTE: cuda-oxide anchor loading needs /proc/self/map_files, which Modal's
    # sandbox lacks; diffusion-check e2e only runs on hosts with full procfs.
    proc = prepare()
    try:
        return run_cudabin(
            WORK, ["diffusion-check"], extra_build=("--no-remote-cache",)
        )
    finally:
        stop_recache(proc)
        build_cache.commit()


@app.local_entrypoint()
def diffusion() -> None:
    _emitresult(diffusion_golden.remote())


@app.function(
    image=runtime_image,
    gpu="H100",
    cpu=4,
    memory=16_384,
    timeout=3_600,
    volumes=_GPUVOLS,
)
def full_parity(src_sha: str, suites: str = "") -> dict:
    """Run the prebuilt tile-parity suites (default: all) on a real GPU."""
    args = ["tile-parity", *suites.split(",")] if suites else ["tile-parity"]
    return _tilerun(src_sha, args, (80, 30000))


@app.local_entrypoint()
def full(suites: str = "", gpu: str = "H100") -> None:
    src_sha = _prebuilt(gpu)
    _emitresult(full_parity.with_options(gpu=gpu).remote(src_sha, suites))


@app.function(
    image=cuda_image,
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
    proc = prepare()
    try:
        return run_pyhermetic(WORK)
    finally:
        stop_recache(proc)
        build_cache.commit()


@app.local_entrypoint()
def pyhermetic() -> None:
    _emitresult(pyhermetic_parity.remote())
