"""OxCaml 5.2.0+ox 56-function benchmark suite via modal CPython C-API bridge.

Bridges baux's unboxed ``float#`` and ``float64x2#`` NEON/SLEEF SIMD benchmark
kernels into Python using OxCaml's ``local`` and ``unique`` modes for
compile-time reference-count safety (Trangez, Jane Street Tech Blog, 2026):

- Python arguments enter OxCaml as ``Py_obj.t @ local`` borrowed references
  with zero ``Py_INCREF`` / ``Py_DECREF`` traffic and cannot escape stack scope.
- Fresh Python return values leave OxCaml as ``Py_obj.t @ unique`` single-owner
  references (``ob_refcnt == 1``) stolen directly by CPython on return.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import sysconfig
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike

from .oxcaml_js import _jsbridge, _JsOxcamlBridge


class _BenchExt(Protocol):
    def catalogue(self) -> Sequence[Mapping[str, object]]: ...
    def describe(self, name: str, dim: int = 0) -> Mapping[str, object]: ...
    def eval_one(self, name: str, point: np.ndarray) -> float: ...
    def eval_batch(
        self,
        name: str,
        points: np.ndarray,
        backend: str,
        workers: int,
        block_pairs: int,
    ) -> bytearray: ...
    def refcount_probe(self, obj: object) -> Mapping[str, int]: ...


_EXT: _BenchExt | None = None


def _findroot() -> Path:
    env_root = os.environ.get("BUILD_WORKSPACE_DIRECTORY", "").strip()
    candidates = [
        Path(env_root) if env_root else None,
        Path(__file__).resolve().parents[3],
        Path.cwd(),
        *Path.cwd().parents,
    ]
    for cand in candidates:
        if cand is not None and (cand / "ocaml" / "tool.sh").is_file():
            return cand.resolve()
    return Path(__file__).resolve().parents[3]


def _extsuffix() -> str:
    try:
        return sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    except (AttributeError, TypeError, ValueError):
        return ".so"


def _findso(ext_dir: Path, ext_sfx: str) -> Path:
    so_path = ext_dir / f"_baux_oxcaml{ext_sfx}"
    if so_path.is_file():
        return so_path
    candidates = sorted(ext_dir.glob("_baux_oxcaml*.so"))
    return candidates[0] if candidates else so_path


def _buildso(root: Path, ext_dir: Path, ext_sfx: str, so_path: Path) -> Path:
    tool = root / "ocaml" / "tool.sh"
    if not tool.is_file():
        raise RuntimeError(
            f"Missing compiled OxCaml extension at {so_path} and build script {tool}"
        )
    env = os.environ.copy()
    try:
        py_inc = sysconfig.get_path("include")
    except (AttributeError, TypeError, ValueError):
        py_inc = None
    if py_inc:
        env.setdefault("BAUX_PYTHON_INCLUDE", py_inc)
    env.setdefault("BAUX_PYTHON_EXT_SUFFIX", ext_sfx)
    subprocess.run(
        [str(tool), "pyext", str(ext_dir)],
        cwd=str(root),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return _findso(ext_dir, ext_sfx)


def _load() -> _BenchExt:
    global _EXT

    if sys.platform == "emscripten":
        js_bridge = _jsbridge()
        if js_bridge is not None:
            return js_bridge
        if "_pyodide_core" in sys.modules or "pyodide" in sys.modules:
            raise RuntimeError(
                "OxCaml JS bridge (globalThis.BauxOxcaml / _baux_oxcaml) is not loaded"
            )

    if _EXT is not None:
        return _EXT

    root = _findroot()
    override = os.environ.get("BAUX_OXCAML_DIR")
    ext_dir = Path(override) if override else (root / ".cache" / "baux" / "ocaml-pyext")
    ext_sfx = _extsuffix()
    so_path = _findso(ext_dir, ext_sfx)
    if not so_path.is_file():
        so_path = _buildso(root, ext_dir, ext_sfx, so_path)

    spec = importlib.util.spec_from_file_location("_baux_oxcaml", so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load extension spec from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ext = cast("_BenchExt", mod)
    _EXT = ext
    return ext


def catalogue() -> list[dict[str, object]]:
    """Return metadata dictionaries for all 56 OxCaml benchmark problems."""
    return [dict(item) for item in _load().catalogue()]


def describe(name: str, dim: int = 0) -> dict[str, object]:
    """Return bounds and dimension metadata for ``name`` at ``dim`` (0 = default)."""
    return dict(_load().describe(str(name), int(dim)))


def eval_one(name: str, point: ArrayLike) -> float:
    """Evaluate minimization objective ``f(point)`` via unboxed ``float#``."""
    arr = np.ascontiguousarray(point, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"eval_one expects a 1D coordinate vector, got shape {arr.shape}"
        )
    return float(_load().eval_one(name, arr))


def _batch(points: ArrayLike) -> np.ndarray:
    mat = (
        points
        if isinstance(points, np.ndarray)
        and points.ndim == 2
        and points.dtype == np.float64
        and points.flags.c_contiguous
        else np.ascontiguousarray(points, dtype=np.float64)
    )
    if mat.ndim != 2:
        raise ValueError(f"eval_batch expects a 2D (N, D) array, got shape {mat.shape}")
    return mat


def raw_batch(
    name: str,
    points: ArrayLike,
    *,
    backend: str = "simd",
    workers: int = 1,
    block_pairs: int = 128,
) -> bytearray:
    """Evaluate a 2D ``(N, D)`` batch and return the stolen ``@ unique`` bytearray."""
    mat = _batch(points)
    return _load().eval_batch(name, mat, backend, int(workers), int(block_pairs))


def eval_batch(
    name: str,
    points: ArrayLike,
    *,
    backend: str = "simd",
    workers: int = 1,
    block_pairs: int = 128,
) -> np.ndarray:
    """Evaluate minimization objective ``f(X)`` on ``(N, D)`` batch without copying."""
    mat = _batch(points)
    ext = _load()
    eval_array = getattr(ext, "eval_array", None)
    if callable(eval_array):
        return np.asarray(
            eval_array(
                name,
                mat,
                backend=backend,
                workers=int(workers),
                block_pairs=int(block_pairs),
            ),
            dtype=np.float64,
        )
    raw = ext.eval_batch(name, mat, backend, int(workers), int(block_pairs))
    return np.frombuffer(raw, dtype=np.float64)


def refcount_probe(obj: object) -> dict[str, int]:
    """Inspect ``@ local`` zero-INCREF borrow vs. ``with_release`` refcounting."""
    return dict(_load().refcount_probe(obj))


def problem(
    name: str,
    *,
    dim: int | None = None,
    negate: bool = True,
    backend: str = "simd",
    workers: int = 1,
) -> tuple[np.ndarray, Callable[[ArrayLike], float | np.ndarray]]:
    """Return ``(bounds, objective)`` for ``baux.init`` / ``ask`` / ``tell``.

    Because ``baux.tell`` maximizes rewards while benchmark formulas define minimization
    surfaces ``f(x)``, ``negate=True`` (the default) returns ``-f(x)``.
    """
    meta = describe(name, 0 if dim is None else int(dim))
    bounds = np.asarray(meta["bounds"], dtype=np.float64)
    target_dim = int(bounds.shape[0])

    def objective(x: ArrayLike) -> float | np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != target_dim:
                raise ValueError(
                    f"Expected 1D point of length {target_dim}, got shape {arr.shape}"
                )
            val = eval_one(name, arr)
            return -val if negate else val
        if arr.ndim == 2:
            if arr.shape[1] != target_dim:
                raise ValueError(
                    f"Expected 2D batch with D={target_dim}, got shape {arr.shape}"
                )
            vals = eval_batch(name, arr, backend=backend, workers=workers)
            return -vals if negate else vals
        raise ValueError(f"Expected 1D point or 2D batch, got shape {arr.shape}")

    return bounds, objective


__all__ = [
    "_JsOxcamlBridge",
    "_jsbridge",
    "catalogue",
    "describe",
    "eval_batch",
    "eval_one",
    "problem",
    "raw_batch",
    "refcount_probe",
]
