"""Build and verify the Linux wheel set on Modal."""

from __future__ import annotations

import platform
import subprocess
import tempfile
from pathlib import Path

import modal

app = modal.App("baux-release-linux")
image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install(
        "binutils",
        "bzip2",
        "ca-certificates",
        "curl",
        "git",
        "gzip",
        "patchelf",
        "unzip",
        "xz-utils",
    )
    .uv_pip_install("auditwheel")
)


@app.function(image=image, cpu=8, memory=16384, timeout=3600)
def wheels(source: bytes) -> dict[str, bytes]:
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise RuntimeError("expected a native Linux x86_64 worker")
    with tempfile.TemporaryDirectory(prefix="baux-release-") as temp:
        root = Path(temp)
        checkout = root / "source"
        checkout.mkdir()
        subprocess.run(["tar", "-xzf", "-"], input=source, cwd=checkout, check=True)
        output = root / "wheels"
        subprocess.run(
            ["bash", "admin/tools/build-wheels", str(output)], cwd=checkout, check=True
        )
        return {wheel.name: wheel.read_bytes() for wheel in output.glob("*.whl")}


@app.local_entrypoint()
def build(source: str, output: str) -> None:
    destination = Path(output)
    for name, content in wheels.remote(Path(source).read_bytes()).items():
        if Path(name).name != name or not name.endswith("-manylinux_2_28_x86_64.whl"):
            raise ValueError(f"unexpected Modal build output: {name}")
        with (destination / name).open("xb") as stream:
            stream.write(content)
