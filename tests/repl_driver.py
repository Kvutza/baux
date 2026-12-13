"""Pyodide session runner, asset staging, and preset/snippet scanners."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TREES_DIR = REPO_ROOT / "forest" / "trees"
WASM_SO_NAME = "baux_rust.cpython-312-wasm32-emscripten.so"
WASM_SO_ARCNAME = f"baux/{WASM_SO_NAME}"
REQUIRED_PYODIDE_FILES = (
    "pyodide.js",
    "pyodide.asm.js",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
    "numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl",
)


def wasm_so() -> Path | None:
    env_val = os.environ.get("BAUX_WASM_SO", "").strip()
    if env_val:
        cand = Path(env_val) if Path(env_val).is_absolute() else REPO_ROOT / env_val
        return cand if cand.is_file() else None
    for cand in (
        REPO_ROOT / ".cache" / "baux" / "wasm" / WASM_SO_NAME,
        REPO_ROOT / "rust/target/wasm32-unknown-emscripten/release" / WASM_SO_NAME,
        REPO_ROOT / "rust/target/wasm32-unknown-emscripten/release/libbaux_rust.so",
    ):
        if cand.is_file():
            return cand
    buck_out = REPO_ROOT / "buck-out"
    if not buck_out.is_dir():
        return None
    exact = sorted(
        (p for p in buck_out.rglob(WASM_SO_NAME) if p.is_file()),
        key=lambda p: p.as_posix(),
    )
    if exact:
        return exact[0]
    tagged = sorted(
        (
            p
            for p in buck_out.rglob("*.so")
            if p.is_file() and "baux-py-wasm" in p.as_posix()
        ),
        key=lambda p: p.as_posix(),
    )
    return tagged[0] if tagged else None


def repl_assets(
    *, assets_dirs: list[Path], wasm_so: Path | None, zip_only: bool = True
) -> dict[str, Any]:
    cmd = [str(REPO_ROOT / "baux"), "pages", "repl-assets", "--json"]
    for assets_dir in assets_dirs:
        cmd.extend(["--assets-dir", str(assets_dir)])
    if wasm_so is not None:
        cmd.extend(["--wasm-so", str(wasm_so)])
    if zip_only:
        cmd.append("--zip-only")
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            (proc.stderr or proc.stdout or "baux pages repl-assets failed").strip()
        )
    return json.loads(proc.stdout)


def pyodide_dir() -> Path | None:
    for cand in (
        REPO_ROOT / "forest/output/assets/pyodide",
        REPO_ROOT / ".cache/baux/pyodide/v0.27.5",
    ):
        if cand.is_dir() and all(
            (cand / name).is_file() for name in REQUIRED_PYODIDE_FILES
        ):
            return cand
    return None


def oxcaml_js() -> Path | None:
    for cand in (
        REPO_ROOT / "forest/output/assets/oxcaml_eval.js",
        REPO_ROOT / "admin/ui/_build/default/oxcaml_eval.js",
    ):
        if cand.is_file():
            return cand
    return None


def zip_bytes(wasm_so: Path | None) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        stage = Path(tmpdir) / "assets"
        repl_assets(assets_dirs=[stage], wasm_so=wasm_so, zip_only=True)
        return (stage / "baux_py.zip").read_bytes()


def has_wasm(zip_path: Path) -> bool:
    if not zip_path.is_file():
        return False
    with zipfile.ZipFile(zip_path) as zf:
        return WASM_SO_ARCNAME in zf.namelist()


@dataclass
class PyodideRunResult:
    returncode: int
    stdout: str
    stderr: str


def _shutdownproc(proc: subprocess.Popen[str]) -> None:
    if proc.stdin:
        proc.stdin.close()
    proc.wait(timeout=10)


class PyodideSession:
    """Persistent Node 22 or Node v26.15.1+ + Pyodide v0.27.5 runner backed by compiled baux assets."""

    def __init__(
        self,
        *,
        pyodide_root: Path,
        oxcaml_js: Path,
        py_zip_path: Path,
        driver_js: Path,
        env_json: Path | None,
        harness: str,
    ) -> None:
        self.has_env_json = env_json is not None
        driver_js.write_text(harness, encoding="utf-8")
        env = os.environ.copy()
        env["BAUX_PYODIDE_DIR"] = str(pyodide_root)
        env["BAUX_OXCAML_JS"] = str(oxcaml_js)
        env["BAUX_PY_ZIP"] = str(py_zip_path)
        if env_json is not None and env_json.is_file():
            env["BAUX_ENV_JSON"] = str(env_json)
        self._proc = subprocess.Popen(
            ["node", str(driver_js)],
            cwd=REPO_ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None and self._proc.stdin is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                rc = self._proc.wait()
                raise RuntimeError(
                    f"Pyodide Node worker exited during startup (rc={rc}):\n{err}"
                )
            if line.strip() == "__BAUX_PYODIDE_READY__":
                break

    def run_python(self, code: str) -> PyodideRunResult:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps({"code": code}) + "\n")
        self._proc.stdin.flush()
        prefix = "__BAUX_PYODIDE_RESULT__:"
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                rc = self._proc.wait()
                return PyodideRunResult(
                    returncode=rc or 1,
                    stdout="",
                    stderr=f"Pyodide Node worker terminated unexpectedly:\n{err}",
                )
            if line.startswith(prefix):
                payload = json.loads(line[len(prefix) :])
                return PyodideRunResult(
                    returncode=0 if payload["ok"] else 1,
                    stdout=str(payload["stdout"]),
                    stderr=str(payload["stderr"]),
                )

    def close(self) -> None:
        if self._proc.poll() is not None:
            return
        try:
            _shutdownproc(self._proc)
        except Exception:
            self._proc.kill()
            self._proc.wait(timeout=5)


def _balanceend(text: str, cursor: int) -> tuple[int, int]:
    depth = 1
    while cursor < len(text) and depth > 0:
        ch = text[cursor]
        depth += (ch == "{") - (ch == "}")
        cursor += 1
    return cursor, depth


def _treesnippets(tree: Path) -> list[tuple[str, int, str]]:
    text = tree.read_text(encoding="utf-8")
    out: list[tuple[str, int, str]] = []
    pos, idx = 0, 0
    while (start := text.find("\\pre{\n", pos)) >= 0:
        cursor, depth = _balanceend(text, start + len("\\pre{\n"))
        if depth != 0:
            break
        code = text[start + len("\\pre{\n") : cursor - 1].rstrip()
        pos = cursor
        if (
            ("import baux" in code or "from baux" in code)
            and "..." not in code
            and "your_" not in code
            and "oxcaml_step" not in code
        ):
            out.append((tree.name, idx, code))
            idx += 1
    return out


def doc_snippets() -> list[tuple[str, int, str]]:
    snippets: list[tuple[str, int, str]] = []
    for tree in sorted(TREES_DIR.glob("*.tree")):
        snippets.extend(_treesnippets(tree))
    return snippets


def _loadpresets() -> dict[str, str]:
    tomllib = pytest.importorskip("tomllib")
    presets_toml = REPO_ROOT / "examples/repl/presets.toml"
    assert presets_toml.is_file(), f"presets.toml not found: {presets_toml}"
    with open(presets_toml, "rb") as fh:
        data = tomllib.load(fh)
    presets: dict[str, str] = {}
    for entry in data.get("presets", []):
        pid = entry["id"]
        py_file = REPO_ROOT / "examples/repl" / f"{pid}.py"
        assert py_file.is_file(), f"Missing Python script: {py_file}"
        presets[pid] = py_file.read_text(encoding="utf-8")
    assert len(presets) == 7, f"expected 7 presets, found {list(presets)}"
    return presets


def ml_presets() -> dict[str, str]:
    presets = _loadpresets()
    ml_path = REPO_ROOT / "admin/ui/py_presets.ml"
    gen_tool = REPO_ROOT / "admin/tools/gen-repl-presets"
    assert ml_path.is_file(), f"admin/ui/py_presets.ml not found: {ml_path}"
    assert gen_tool.is_file(), f"gen-repl-presets tool not found: {gen_tool}"
    proc = subprocess.run(
        [sys.executable, str(gen_tool), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"admin/ui/py_presets.ml sync check failed:\n{proc.stderr}\n{proc.stdout}"
    )
    ml_content = ml_path.read_text(encoding="utf-8")
    for pid in presets:
        assert f'id = "{pid}";' in ml_content, (
            f"Preset {pid} not found in admin/ui/py_presets.ml"
        )
    match = re.search(
        r"let presets\s*:\s*preset list\s*=\s*\[(.*?)\n  \]",
        ml_content,
        flags=re.DOTALL,
    )
    assert match, "presets block not found in admin/ui/py_presets.ml"
    for block in re.finditer(
        r'\{\s*id\s*=\s*"([^"]+)";\s*label\s*=.*?code\s*=\s*(.*?)\s*;\s*\}',
        match.group(1),
        flags=re.DOTALL,
    ):
        pid, raw_expr = block.group(1), block.group(2)
        parts = re.findall(r'"((?:\\.|[^"\\])*)"', raw_expr)
        code = "".join(bytes(pt, "utf-8").decode("unicode_escape") for pt in parts)
        assert pid in presets, f"Unexpected preset {pid} in py_presets.ml"
        assert presets[pid] == code, (
            f"Code mismatch for preset {pid} between .py and .ml"
        )
    return presets
