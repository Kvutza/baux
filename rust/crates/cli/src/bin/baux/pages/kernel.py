"""Local native Python REPL kernel worker for `baux pages serve`."""

import ast
import code
import importlib.util
import io
import json
import os
import rlcompleter
import sys
import time
import traceback

_proto_fd = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_proto_fd, "w", encoding="utf-8", buffering=1)

try:
    import numpy as np
except ImportError:
    np = None

try:
    import baux
except ImportError:
    baux = None

from kernel_state import summarize_state


def make_ns():
    """Create a fresh interactive REPL namespace."""
    ns = {"__name__": "__main__"}
    if np is not None:
        ns["np"] = np
        ns["numpy"] = np
    if baux is not None:
        ns["baux"] = baux
    return ns


_REPL_NS = make_ns()
_CONSOLE = code.InteractiveConsole(locals=_REPL_NS)


def reset_namespace():
    """Reset the REPL namespace and interactive console."""
    global _REPL_NS, _CONSOLE
    _REPL_NS = make_ns()
    _CONSOLE = code.InteractiveConsole(locals=_REPL_NS)


def _fetchsafe(mod):
    """Fetch backend capability rows without hardware probing."""
    try:
        return mod.capabilities(probe=False)
    except Exception:  # noqa: BLE001
        return ()


def _fetchcaps():
    """Fetch backend capability rows from baux with probe fallback."""
    if baux is None or not hasattr(baux, "capabilities"):
        return ()
    try:
        return baux.capabilities(probe=True)
    except Exception:  # noqa: BLE001
        return _fetchsafe(baux)


def _applycap(caps, row):
    """Apply a single backend capability row to the caps dict."""
    name = getattr(row, "name", "")
    compiled = bool(getattr(row, "compiled", False))
    avail = getattr(row, "available", None)
    is_active = bool(avail) if avail is not None else compiled
    if name == "cpu":
        caps["cpu"] = is_active
    elif name == "metal":
        caps["metal_compiled"] = compiled
        caps["metal"] = bool(compiled and is_active)
    elif name == "cuda":
        caps["cuda_compiled"] = compiled
        caps["cuda"] = bool(compiled and is_active)
    elif name == "opencl":
        caps["opencl"] = bool(compiled and is_active)


def probe_caps():
    """Probe available local Python packages and baux hardware backends."""
    native_baux = (
        baux is not None and importlib.util.find_spec("baux.baux_rust") is not None
    )
    caps = {
        "native_baux": bool(native_baux),
        "cpu": False,
        "metal": False,
        "cuda": False,
        "opencl": False,
        "metal_compiled": False,
        "cuda_compiled": False,
        "torch": importlib.util.find_spec("torch") is not None,
        "jax": importlib.util.find_spec("jax") is not None,
        "flame": importlib.util.find_spec("flame") is not None,
        "baux_tune": os.environ.get("BAUX_HAS_TUNE") == "1",
    }
    for row in _fetchcaps():
        _applycap(caps, row)
    return caps


_CAPS_CACHE = probe_caps()


def _runast(src):
    """Parse and execute a Python script, printing any trailing expression value."""
    tree = ast.parse(src, filename="<local_native>", mode="exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = ast.Expression(body=tree.body.pop().value)
        if tree.body:
            exec(compile(tree, "<local_native>", "exec"), _REPL_NS)  # noqa: S102
        val = eval(compile(last_expr, "<local_native>", "eval"), _REPL_NS)  # noqa: S307
        if val is not None:
            print(repr(val))
    else:
        exec(compile(tree, "<local_native>", "exec"), _REPL_NS)  # noqa: S102


def exec_script(src, reset_ns=False):
    """Execute a Python script inside the REPL namespace."""
    if reset_ns:
        reset_namespace()
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = out_buf
    sys.stderr = err_buf
    t0 = time.perf_counter()
    ok = True
    try:
        _runast(src)
    except BaseException:  # noqa: BLE001
        ok = False
        traceback.print_exc(file=err_buf)
    finally:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        sys.stdout = old_out
        sys.stderr = old_err

    return {
        "ok": ok,
        "stdout": out_buf.getvalue(),
        "stderr": err_buf.getvalue(),
        "incomplete": False,
        "elapsed_ms": round(dt_ms, 2),
        "state": summarize_state(_REPL_NS),
        "mode": "local_native",
    }


def repl_push(line):
    """Push a single line to the interactive Python console."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = out_buf
    sys.stderr = err_buf
    t0 = time.perf_counter()
    ok = True
    incomplete = False
    try:
        incomplete = bool(_CONSOLE.push(line))
    except BaseException:  # noqa: BLE001
        ok = False
        traceback.print_exc(file=err_buf)
    finally:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        sys.stdout = old_out
        sys.stderr = old_err

    err_txt = err_buf.getvalue()
    if err_txt and not incomplete:
        ok = False
    return {
        "ok": ok,
        "stdout": out_buf.getvalue(),
        "stderr": err_txt,
        "incomplete": incomplete,
        "elapsed_ms": round(dt_ms, 2),
        "state": summarize_state(_REPL_NS),
        "mode": "local_native",
    }


def complete_prefix(prefix):
    """Return rlcompleter matches for a prefix in the REPL namespace."""
    comp = rlcompleter.Completer(_REPL_NS)
    matches = []
    seen = set()
    i = 0
    while i < 64:
        m = comp.complete(prefix, i)
        if m is None:
            break
        if m not in seen:
            seen.add(m)
            matches.append(m)
        i += 1
    return matches


def emit(payload):
    """Write a JSON protocol response line to the saved stdout descriptor."""
    _PROTO_OUT.write(json.dumps(payload) + "\n")
    _PROTO_OUT.flush()


def _dispatch(req):
    """Dispatch a single decoded JSON kernel request."""
    op = req.get("op", "")
    if op == "status":
        res = {
            "ok": True,
            "alive": True,
            "pid": os.getpid(),
            "capabilities": _CAPS_CACHE,
        }
    elif op == "exec":
        res = exec_script(
            str(req.get("code", "")),
            bool(req.get("resetNamespace", False)),
        )
    elif op == "repl":
        res = repl_push(str(req.get("code", "")))
    elif op == "complete":
        res = {"ok": True, "matches": complete_prefix(str(req.get("prefix", "")))}
    elif op == "reset":
        reset_namespace()
        res = {"ok": True, "state": None, "mode": "local_native"}
    else:
        res = {"ok": False, "error": f"unknown kernel op: {op}"}
    return res


def _handleline(raw):
    """Decode, execute, and emit the response for one protocol request line."""
    try:
        payload = _dispatch(json.loads(raw))
    except KeyboardInterrupt:
        payload = {
            "ok": False,
            "stdout": "",
            "stderr": "KeyboardInterrupt",
            "incomplete": False,
            "elapsed_ms": 0.0,
            "state": summarize_state(_REPL_NS),
            "mode": "local_native",
        }
    except Exception:  # noqa: BLE001
        payload = {
            "ok": False,
            "stdout": "",
            "stderr": traceback.format_exc(),
            "incomplete": False,
            "elapsed_ms": 0.0,
            "state": None,
            "mode": "local_native",
        }
    emit(payload)


while True:
    try:
        raw = sys.stdin.readline()
    except KeyboardInterrupt:
        continue
    if not raw:
        break
    raw = raw.strip()
    if raw:
        _handleline(raw)
