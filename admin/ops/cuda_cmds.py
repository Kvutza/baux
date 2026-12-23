"""Image build commands for the CUDA Tile IR Modal toolchain."""

from __future__ import annotations


def oxide_commands(toolchain: str, rev: str) -> list[str]:
    """Install tileiras, LLVM 21, rustup `toolchain`, and cuda-oxide at `rev`."""
    return [
        "command -v tileiras || (apt-get update && "
        "apt-get install -y --no-install-recommends cuda-tileiras-13-3)",
        "curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key "
        "| gpg --dearmor -o /usr/share/keyrings/apt.llvm.org.gpg",
        "echo 'deb [signed-by=/usr/share/keyrings/apt.llvm.org.gpg] "
        "https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main' "
        "> /etc/apt/sources.list.d/llvm.list",
        "apt-get update && apt-get install -y --no-install-recommends "
        "clang-21 libclang-common-21-dev lld-21 llvm-21 llvm-21-dev",
        "curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs "
        "| sh -s -- -y --profile minimal --default-toolchain none",
        f"/root/.cargo/bin/rustup toolchain install {toolchain} "
        "--profile minimal --component rust-src --component rustc-dev "
        "--component llvm-tools",
        "mkdir -p /opt/cuda-oxide && curl -fsSL "
        f"https://github.com/NVlabs/cuda-oxide/archive/{rev}.tar.gz "
        "| tar -xz --strip-components=1 -C /opt/cuda-oxide",
        f"/root/.cargo/bin/cargo +{toolchain} install "
        "--path /opt/cuda-oxide/crates/cargo-oxide --locked --force",
        "cd /opt/cuda-oxide && "
        "PATH=/root/.cargo/bin:/usr/lib/llvm-21/bin:/usr/local/cuda/bin:$PATH "
        "LLVM_CONFIG_PATH=/usr/bin/llvm-config-21 "
        "LIBCLANG_PATH=/usr/lib/llvm-21/lib CUDA_OXIDE_LLC=/usr/bin/llc-21 "
        f"CUDA_HOME=/usr/local/cuda RUSTUP_TOOLCHAIN={toolchain} "
        "/root/.cargo/bin/cargo oxide setup",
    ]
