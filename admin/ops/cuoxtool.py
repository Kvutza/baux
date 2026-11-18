"""Pinned CUDA-Oxide toolchain shared by remote GPU checks."""

from __future__ import annotations

import json
from pathlib import Path

_CUDA = json.loads(
    (Path(__file__).resolve().parents[1] / "pins.json").read_text(encoding="utf-8")
)["cuda_oxide"]

CUDA_OXIDE_REV = _CUDA["rev"]
CUDA_TOOLKIT_VERSION = _CUDA["cuda_toolkit"]
CUDA_TOOLKIT_PACKAGE = _CUDA["cuda_package"]
LLVM_MAJOR = _CUDA["llvm_major"]
RUST_TOOLCHAIN = _CUDA["rust_toolchain"]
