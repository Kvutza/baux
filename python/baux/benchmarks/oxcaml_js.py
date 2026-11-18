"""Zero-copy Pyodide / Web Worker adapter around ``globalThis.BauxOxcaml``."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Protocol

import numpy as np

type _JsFn = Callable[..., object]


class _JsProxy(Protocol):
    def getBuffer(self, kind: str) -> object: ...
    def destroy(self) -> None: ...


_JS_BRIDGE_CACHE: tuple[object, _JsOxcamlBridge] | None = None


def _ffi() -> tuple[
    Callable[[memoryview], _JsProxy] | None,
    Callable[[object], object] | None,
    type[BaseException] | None,
]:
    try:
        mod = importlib.import_module("pyodide.ffi")
        return mod.create_proxy, mod.to_js, mod.JsException
    except ImportError:
        return None, None, None


def _py(val: object) -> object:
    to_py = getattr(val, "to_py", None)
    return to_py() if callable(to_py) else val


def _asint(val: object) -> int:
    if isinstance(val, (int, float, str, np.integer)):
        return int(val)
    raise TypeError(f"Expected integer-like value, got {val!r}")


def _asfloat(val: object) -> float:
    if isinstance(val, (int, float, str, np.floating, np.integer)):
        return float(val)
    raise TypeError(f"Expected numeric value, got {val!r}")


def _floatpair(pair: object) -> tuple[float, float]:
    if not isinstance(pair, Sequence) or len(pair) < 2:
        raise TypeError(f"Expected 2-element bound pair, got {pair!r}")
    return (_asfloat(pair[0]), _asfloat(pair[1]))


def _parsepairs(raw: object) -> list[tuple[float, float]]:
    pairs = _py(raw)
    if not isinstance(pairs, Iterable):
        raise TypeError(f"Expected iterable of pairs, got {type(pairs).__name__}")
    return [_floatpair(pair) for pair in pairs]


_META_CONV: dict[str, Callable[[object], object]] = {
    **dict.fromkeys(("id", "label", "family", "rule", "source"), str),
    **dict.fromkeys(("dim", "dimension", "default_dim", "min_dim", "dim_step"), _asint),
    **dict.fromkeys(("bounds", "domain"), _parsepairs),
}


def _meta(raw: object) -> dict[str, object]:
    raw_py = _py(raw)
    if not isinstance(raw_py, Mapping):
        raise TypeError(f"Expected mapping metadata, got {type(raw_py).__name__}")
    meta: dict[str, object] = {str(k): v for k, v in raw_py.items()}
    for key, conv in _META_CONV.items():
        if key in meta and meta[key] is not None:
            meta[key] = conv(meta[key])
    if "scalable" in meta:
        meta["scalable"] = bool(meta["scalable"])
    return meta


def _mapexc(exc: Exception, js_exc: type[BaseException] | None) -> Exception:
    msg = str(exc)
    if "Unknown OxCaml benchmark" in msg:
        return KeyError(msg)
    if isinstance(exc, KeyError):
        return exc
    if isinstance(exc, ValueError) or (js_exc is not None and isinstance(exc, js_exc)):
        return ValueError(msg)
    return exc


def _release(buf: object, proxy: _JsProxy, mv: memoryview) -> None:
    if buf is not None:
        release = getattr(buf, "release", None)
        if callable(release):
            release()
    proxy.destroy()
    mv.release()


class _JsOxcamlBridge:
    """Zero-copy Pyodide / Web Worker adapter around ``globalThis.BauxOxcaml``."""

    def __init__(self, bridge: object) -> None:
        self._bridge = bridge

    def _fn(self, primary: str, fallback: str | None = None) -> _JsFn:
        fn = getattr(self._bridge, primary, None)
        if fn is None and fallback is not None:
            fn = getattr(self._bridge, fallback, None)
        if not callable(fn):
            raise RuntimeError(f"OxCaml JS bridge is missing method {primary!r}")
        return fn

    def _call(self, fn: _JsFn, *args: object) -> object:
        _, _, js_exc = _ffi()
        try:
            return fn(*args)
        except Exception as exc:
            mapped = _mapexc(exc, js_exc)
            if mapped is exc:
                raise
            raise mapped from exc

    def catalogue(self) -> list[dict[str, object]]:
        raw = _py(self._call(self._fn("catalogue")))
        if not isinstance(raw, Iterable):
            raise TypeError(f"Expected iterable catalogue, got {type(raw).__name__}")
        return [_meta(item) for item in raw]

    def describe(self, name: str, dim: int = 0) -> dict[str, object]:
        raw = self._call(self._fn("describe"), str(name), int(dim))
        return _meta(raw)

    def _evaloneproxy(
        self,
        fn: _JsFn,
        name: str,
        d: int,
        point: np.ndarray,
        create_proxy: Callable[[memoryview], _JsProxy],
    ) -> float:
        mv = memoryview(point)
        proxy = create_proxy(mv)
        buf: object = None
        try:
            buf = proxy.getBuffer("f64")
            return _asfloat(self._call(fn, str(name), d, getattr(buf, "data", None)))
        finally:
            _release(buf, proxy, mv)

    def eval_one(self, name: str, point: np.ndarray) -> float:
        d = int(point.shape[0])
        fn = self._fn("evalOne", "eval_one")
        create_proxy, to_js, _ = _ffi()
        if create_proxy is not None:
            return self._evaloneproxy(fn, name, d, point, create_proxy)
        arg: object = to_js(point) if to_js is not None else point
        return _asfloat(self._call(fn, str(name), d, arg))

    def _evalbatchproxy(
        self,
        fn: _JsFn,
        name: str,
        shape: tuple[int, int],
        flat: np.ndarray,
        out: np.ndarray,
        create_proxy: Callable[[memoryview], _JsProxy],
    ) -> None:
        n, d = shape
        in_mv, out_mv = memoryview(flat), memoryview(out)
        in_proxy, out_proxy = create_proxy(in_mv), create_proxy(out_mv)
        in_buf: object = None
        out_buf: object = None
        try:
            in_buf, out_buf = in_proxy.getBuffer("f64"), out_proxy.getBuffer("f64")
            self._call(
                fn,
                str(name),
                d,
                n,
                getattr(in_buf, "data", None),
                getattr(out_buf, "data", None),
            )
        finally:
            _release(out_buf, out_proxy, out_mv)
            _release(in_buf, in_proxy, in_mv)

    def eval_array(
        self,
        name: str,
        mat: np.ndarray,
        *,
        backend: str = "simd",
        workers: int = 1,
        block_pairs: int = 128,
    ) -> np.ndarray:
        del backend, workers, block_pairs
        n, d = int(mat.shape[0]), int(mat.shape[1])
        out = np.empty(n, dtype=np.float64)
        flat = mat.reshape(-1)
        fn = self._fn("evalBatch", "eval_batch")
        create_proxy, _, _ = _ffi()
        if create_proxy is not None:
            self._evalbatchproxy(fn, name, (n, d), flat, out, create_proxy)
            return out
        res = self._call(fn, str(name), d, n, flat, out)
        if res is not None and res is not out:
            arr = np.asarray(_py(res), dtype=np.float64)
            if arr.shape != (n,):
                raise ValueError(
                    f"evalBatch returned shape {arr.shape}, expected ({n},)"
                )
            out[:] = arr
        return out

    def eval_batch(
        self,
        name: str,
        points: np.ndarray,
        backend: str = "simd",
        workers: int = 1,
        block_pairs: int = 128,
    ) -> bytearray:
        out = self.eval_array(
            name,
            points,
            backend=backend,
            workers=workers,
            block_pairs=block_pairs,
        )
        return bytearray(out.tobytes())

    def refcount_probe(self, _obj: object) -> dict[str, int]:
        return {"local_borrow_delta": 0, "unique_steal": 1}


def _jsbridge() -> _JsOxcamlBridge | None:
    global _JS_BRIDGE_CACHE
    try:
        js = importlib.import_module("js")
    except ImportError:
        return None
    gt = getattr(js, "globalThis", None)
    raw = None
    for host in (js, gt):
        if host is None:
            continue
        for attr in ("_baux_oxcaml", "BauxOxcaml"):
            cand = getattr(host, attr, None)
            if cand is not None:
                raw = cand
                break
        if raw is not None:
            break
    if raw is None:
        return None
    if _JS_BRIDGE_CACHE is not None and _JS_BRIDGE_CACHE[0] is raw:
        return _JS_BRIDGE_CACHE[1]
    adapter = _JsOxcamlBridge(raw)
    _JS_BRIDGE_CACHE = (raw, adapter)
    return adapter
