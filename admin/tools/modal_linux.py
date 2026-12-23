"""Run Linux Charon LLBC lowering for Linux-only upstream ENN branches on Modal."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import modal

APP_NAME = "baux-enn-linux"
VOL_NAME = "baux-enn-linux-cache"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "build-essential",
        "ca-certificates",
        "curl",
        "gfortran",
        "git",
        "libopenblas-dev",
        "libssl-dev",
        "pkg-config",
        "python3-dev",
    )
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
        "/root/.cargo/bin/rustup toolchain install nightly-2026-08-28 "
        "--component rustc-dev --component llvm-tools --component rust-src",
    )
    .env(
        {
            "PATH": (
                "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin"
            ),
            "CARGO_HOME": "/cache/cargo",
            "GIT_LFS_SKIP_SMUDGE": "1",
        }
    )
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

CRATE_SPECS = [
    ("bpann", ("rust/crates/bpann", "crates/enn-core"), "bpann.llbc"),
    ("ennbo", ("rust/crates/ennbo", "crates/enn-optimize"), "ennbo.llbc"),
    ("enn_py", ("rust/crates/enn-py", "crates/enn-py"), "enn-py.llbc"),
]


def _cratedir(work: Path, krate: str, candidates: tuple[str, ...]) -> Path:
    for rel in candidates:
        path = work / rel
        if path.is_dir():
            return path
    raise RuntimeError(f"missing upstream crate {krate}: tried {', '.join(candidates)}")


def _run(
    cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None
) -> None:
    res = subprocess.run(
        cmd, cwd=cwd, env=env, check=False, text=True, capture_output=True
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def ensure_charon(charon_rev: str, patch_bytes: bytes) -> Path:
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()[:16]
    charon_dir = Path(f"/cache/charon-{charon_rev[:12]}-{patch_sha}")
    bin_path = charon_dir / "charon/target/release/charon"
    if bin_path.is_file():
        return bin_path

    tmp_root = Path(tempfile.gettempdir())
    src_dir = tmp_root / "charon-src"
    if src_dir.exists():
        _run(["rm", "-rf", str(src_dir)])
    _run(
        [
            "git",
            "clone",
            "--filter=blob:none",
            "https://github.com/AeneasVerif/charon.git",
            str(src_dir),
        ]
    )
    _run(["git", "checkout", "--force", charon_rev], cwd=src_dir)
    _run(["git", "submodule", "update", "--init", "--recursive"], cwd=src_dir)
    patch_file = tmp_root / "charon-callsite.patch"
    patch_file.write_bytes(patch_bytes)
    _run(["git", "apply", "--recount", str(patch_file)], cwd=src_dir)
    _run(["cargo", "build", "--release"], cwd=src_dir / "charon")
    if charon_dir.exists():
        _run(["rm", "-rf", str(charon_dir)])
    (charon_dir / "charon/target/release").mkdir(parents=True, exist_ok=True)
    for name in ("charon", "charon-driver"):
        src_bin = src_dir / "charon/target/release" / name
        if src_bin.is_file():
            _run(["cp", str(src_bin), str(charon_dir / "charon/target/release" / name)])
    vol.commit()
    return bin_path


def ensure_tree(url: str, rev: str, tree: str, harness_bytes: bytes) -> Path:
    repo = Path("/cache/enn.git")
    if not repo.exists():
        _run(["git", "clone", "--bare", "--filter=blob:none", url, str(repo)])
    _run(
        [
            "git",
            "-C",
            str(repo),
            "fetch",
            "--force",
            "origin",
            "+refs/heads/*:refs/heads/*",
        ]
    )
    actual = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", f"{rev}^{{tree}}"], text=True
    ).strip()
    if actual != tree:
        raise RuntimeError(f"tree mismatch for {rev}: expected {tree}, got {actual}")

    work = Path(tempfile.gettempdir()) / f"enn-{tree}"
    if work.exists():
        _run(["rm", "-rf", str(work)])
    work.mkdir(parents=True, exist_ok=True)
    tar_data = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "filter.lfs.smudge=",
            "-c",
            "filter.lfs.process=",
            "-c",
            "filter.lfs.required=false",
            "archive",
            rev,
        ]
    )
    tar_proc = subprocess.run(
        ["tar", "-xf", "-", "-C", str(work)], input=tar_data, check=False
    )
    if tar_proc.returncode != 0:
        raise RuntimeError("tar extraction failed")
    ennbo = _cratedir(work, "ennbo", CRATE_SPECS[1][1])
    (ennbo / "src/baux_extract.rs").write_bytes(harness_bytes)
    lib_rs = ennbo / "src/lib.rs"
    lib_rs.write_bytes(lib_rs.read_bytes() + b"\npub mod baux_extract;\n")
    return work


@app.function(
    image=image,
    volumes={"/cache": vol},
    cpu=8,
    memory=16384,
    timeout=1800,
)
def lower_branch(
    url: str,
    rev: str,
    tree: str,
    charon_rev: str,
    patch_bytes: bytes,
    harness_bytes: bytes,
) -> dict[str, bytes]:
    vol.reload()
    charon = ensure_charon(charon_rev, patch_bytes)
    work = ensure_tree(url, rev, tree, harness_bytes)
    target_dir = Path(f"/cache/trees/{tree}/target")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(tempfile.gettempdir()) / f"llbc-{tree}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, bytes] = {}
    for krate, candidates, fname in CRATE_SPECS:
        crate_dir = _cratedir(work, krate, candidates)
        dest = out_dir / fname
        env = dict(os.environ)
        env.pop("RUSTUP_TOOLCHAIN", None)
        env.pop("RUSTC", None)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        env["PYO3_USE_ABI3_FORWARD_COMPATIBILITY"] = "1"
        cmd = [
            str(charon),
            "cargo",
            "--preset=aeneas",
            "--rustc-arg=-Clinker=true",
        ]
        if krate == "ennbo":
            cmd.extend(["--opaque", "crate::exact"])
        cmd.extend(["--dest-file", str(dest), "--", "--locked", "--lib"])
        _run(cmd, cwd=crate_dir, env=env)
        results[fname] = dest.read_bytes()

    vol.commit()
    return results


@app.local_entrypoint()
def main(
    url: str,
    rev: str,
    tree: str,
    *,
    charon_rev: str,
    patch: str,
    harness: str,
    out: str,
) -> None:
    patch_bytes = Path(patch).read_bytes()
    harness_bytes = Path(harness).read_bytes()
    files = lower_branch.remote(url, rev, tree, charon_rev, patch_bytes, harness_bytes)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, data in files.items():
        (out_dir / fname).write_bytes(data)
    print(f"modal_enn_linux: wrote {len(files)} LLBC files to {out_dir}")
