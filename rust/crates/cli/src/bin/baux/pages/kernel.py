"""Local native Python REPL kernel worker for `baux pages serve`."""

import ast
import code
import contextlib
import importlib.util
import io
import json
import math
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
    if baux is not None and hasattr(baux, "capabilities"):
        try:
            try:
                rows = baux.capabilities(probe=True)
            except Exception:  # noqa: BLE001
                rows = baux.capabilities(probe=False)
            for row in rows:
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
        except Exception:  # noqa: BLE001, S110
            pass
    return caps


_CAPS_CACHE = probe_caps()


def json_scalar(val):
    """Convert a scalar into a finite JSON-safe bool, int, float, or None."""
    if isinstance(val, (bool, int)):
        return int(val) if not isinstance(val, bool) else val
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def clean_floats(seq, limit=128):
    """Sanitize a 1D numeric sequence into rounded finite floats."""
    if np is None:
        return []
    out = []
    try:
        arr = np.asarray(seq, dtype=float).ravel().tolist()
    except (TypeError, ValueError):
        return out
    for v in arr[:limit]:
        fv = json_scalar(v)
        if fv is not None:
            out.append(round(fv, 6))
    return out


def clean_pairs(seq, limit=128):
    """Sanitize a 2D sequence of (x, y) pairs into rounded finite floats."""
    if np is None:
        return []
    out = []
    try:
        arr = np.asarray(seq, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return out
        for row in arr[:limit]:
            rx = json_scalar(row[0])
            ry = json_scalar(row[1])
            if rx is not None and ry is not None:
                out.append([round(rx, 5), round(ry, 5)])
    except (TypeError, ValueError):
        return out
    return out


def clean_curves(raw):
    """Sanitize a curve-comparison figure payload."""
    if not isinstance(raw, dict):
        return None
    raw_series = raw.get("series")
    if not isinstance(raw_series, (list, tuple)) or not raw_series:
        return None
    series_out = []
    for item in raw_series[:6]:
        if not isinstance(item, dict):
            continue
        ys = clean_floats(item.get("y", []), limit=160)
        if not ys:
            continue
        xs = clean_floats(item.get("x", []), limit=160)
        if len(xs) != len(ys):
            xs = list(range(1, len(ys) + 1))
        series_out.append(
            {
                "label": str(item.get("label", f"series {len(series_out) + 1}"))[:40],
                "x": xs,
                "y": ys,
                "dashed": bool(item.get("dashed", False)),
            }
        )
    if not series_out:
        return None
    return {
        "kind": "curves",
        "title": str(raw.get("title", "Comparison"))[:80],
        "subtitle": str(raw.get("subtitle", ""))[:120],
        "x_label": str(raw.get("x_label", "Evaluations"))[:40],
        "y_label": str(raw.get("y_label", "Objective"))[:40],
        "log_y": bool(raw.get("log_y", False)),
        "series": series_out,
    }


def extract_fig(raw):
    """Sanitize a structured figure payload from the REPL workspace."""
    if not isinstance(raw, dict):
        return None
    kind = str(raw.get("kind", ""))
    if kind == "curves":
        return clean_curves(raw)

    if kind == "tokamak":
        fg = raw.get("flux_grid") or {}
        nr = int(fg.get("nr", 0)) if isinstance(fg, dict) else 0
        nz = int(fg.get("nz", 0)) if isinstance(fg, dict) else 0
        if nr <= 1 or nz <= 1 or nr * nz > 2500:
            return None
        coils_out = []
        for c in (raw.get("coils") or [])[:40]:
            with contextlib.suppress(TypeError, ValueError):
                coils_out.append([round(float(x), 4) for x in c[:5]])
        raw_curves = raw.get("curves")
        curves_sub = clean_curves(raw_curves) if isinstance(raw_curves, dict) else None
        out = {
            "kind": "tokamak",
            "title": str(raw.get("title", "Tokamak Equilibrium"))[:80],
            "subtitle": str(raw.get("subtitle", ""))[:120],
            "r_range": clean_floats(raw.get("r_range", [0.4, 3.0]), limit=2),
            "z_range": clean_floats(raw.get("z_range", [-1.6, 1.6]), limit=2),
            "first_wall": clean_pairs(raw.get("first_wall", []), limit=128),
            "lcfs": clean_pairs(raw.get("lcfs", []), limit=128),
            "x_point": clean_floats(raw.get("x_point", []), limit=2),
            "coils": coils_out,
            "flux_grid": {
                "nr": nr,
                "nz": nz,
                "psi_init": clean_floats(fg.get("psi_init", []), limit=nr * nz),
                "psi_opt": clean_floats(fg.get("psi_opt", []), limit=nr * nz),
                "psi_init_target": json_scalar(fg.get("psi_init_target")),
                "psi_opt_target": json_scalar(fg.get("psi_opt_target")),
            },
        }
        if curves_sub is not None:
            out["curves"] = curves_sub
        return out

    if kind == "field2d":
        panels_out = []
        for p in (raw.get("panels") or [])[:2]:
            if not isinstance(p, dict):
                continue
            nx = int(p.get("nx", 0))
            nz = int(p.get("nz", 0))
            vals = clean_floats(p.get("vals", []), limit=1024)
            if nx >= 2 and nz >= 2 and len(vals) == nx * nz:
                panels_out.append(
                    {
                        "label": str(p.get("label", "field"))[:40],
                        "nx": nx,
                        "nz": nz,
                        "vals": vals,
                        "vmin": json_scalar(p.get("vmin")),
                        "vmax": json_scalar(p.get("vmax")),
                    }
                )
        if not panels_out:
            return None
        out = {
            "kind": "field2d",
            "title": str(raw.get("title", "2D Field"))[:80],
            "subtitle": str(raw.get("subtitle", ""))[:120],
            "panels": panels_out,
        }
        raw_curves = raw.get("curves")
        curves_sub = clean_curves(raw_curves) if isinstance(raw_curves, dict) else None
        if curves_sub is not None:
            out["curves"] = curves_sub
        return out

    if kind == "band1d":
        xg = clean_floats(raw.get("x_grid", []), limit=160)
        mu = clean_floats(raw.get("mu", []), limit=160)
        if not xg or len(xg) != len(mu):
            return None
        out = {
            "kind": "band1d",
            "title": str(raw.get("title", "Surrogate Fit & Uncertainty"))[:80],
            "subtitle": str(raw.get("subtitle", ""))[:120],
            "x_grid": xg,
            "y_true": clean_floats(raw.get("y_true", []), limit=160),
            "mu": mu,
            "lo_2se": clean_floats(raw.get("lo_2se", []), limit=160),
            "hi_2se": clean_floats(raw.get("hi_2se", []), limit=160),
            "mw_lo": clean_floats(raw.get("mw_lo", []), limit=160),
            "mw_hi": clean_floats(raw.get("mw_hi", []), limit=160),
            "train_x": clean_floats(raw.get("train_x", []), limit=128),
            "train_y": clean_floats(raw.get("train_y", []), limit=128),
        }
        raw_curves = raw.get("curves")
        curves_sub = clean_curves(raw_curves) if isinstance(raw_curves, dict) else None
        if curves_sub is not None:
            out["curves"] = curves_sub
        return out

    return None


def summarize_state(ns):
    """Extract a JSON-safe summary of active OptimizerState and figure objects."""
    opt = None
    opt_name = None
    all_opts = []
    seen_ids = set()
    opt_cls = getattr(baux, "OptimizerState", None) if baux is not None else None
    if opt_cls is not None:
        for k, v in ns.items():
            if k.startswith("_") or not isinstance(v, opt_cls):
                continue
            if int(getattr(v, "num_observations", 0)) <= 0 and k != "state":
                continue
            oid = id(v)
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            all_opts.append((k, v))
        if isinstance(ns.get("state"), opt_cls):
            opt = ns["state"]
            opt_name = "state"
        elif all_opts:
            opt_name, opt = all_opts[-1]
        else:
            for k in reversed(list(ns.keys())):
                if not k.startswith("_") and isinstance(ns[k], opt_cls):
                    opt = ns[k]
                    opt_name = k
                    break

    fig_out = extract_fig(ns.get("fig"))
    if opt is None and fig_out is None:
        return None

    summary = {"fig": fig_out}
    if opt is not None and np is not None:
        y_raw = getattr(opt, "y_obs", None)
        x_raw = getattr(opt, "x_obs", None)
        y_list = []
        best_trace = []
        recent_rows = []
        if y_raw is not None:
            ya = np.asarray(y_raw, dtype=float)
            if ya.ndim == 1:
                ya = ya[:, None]
            if ya.shape[0] > 0:
                prim = ya[:, 0] if ya.shape[1] == 1 else np.sum(ya, axis=1)
                running = -math.inf
                for v in prim.tolist():
                    fv = float(v)
                    running = max(running, fv)
                    y_list.append(fv if math.isfinite(fv) else None)
                    best_trace.append(running if math.isfinite(running) else None)
                if x_raw is not None:
                    xa = np.asarray(x_raw, dtype=float)
                    start = max(0, xa.shape[0] - 8)
                    for idx in range(start, xa.shape[0]):
                        row_x = [round(float(z), 4) for z in xa[idx, :6].tolist()]
                        best_val = best_trace[idx]
                        recent_rows.append(
                            {
                                "obs": idx + 1,
                                "y": round(float(prim[idx]), 6),
                                "x": row_x,
                                "best_so_far": (
                                    round(float(best_val), 6)
                                    if best_val is not None
                                    else None
                                ),
                            }
                        )

        best_x_val = getattr(opt, "best_x", None)
        best_x_list = None
        if best_x_val is not None:
            arr = np.asarray(best_x_val, dtype=float).ravel()
            best_x_list = [round(float(z), 5) for z in arr[:8].tolist()]

        best_params_repr = None
        bp = getattr(opt, "best_params", None)
        if bp is not None:
            try:
                best_params_repr = repr(bp)
                if len(best_params_repr) > 180:
                    best_params_repr = best_params_repr[:177] + "..."
            except Exception:  # noqa: BLE001
                best_params_repr = None

        summary.update(
            {
                "var": opt_name,
                "dim": int(opt.dim),
                "epoch": int(opt.epoch),
                "num_observations": int(opt.num_observations),
                "num_regions": int(opt.num_regions),
                "tr_length": json_scalar(opt.tr_length),
                "best_y": json_scalar(opt.best_y),
                "best_x": best_x_list,
                "best_params": best_params_repr,
                "pending_count": (
                    0 if opt.pending_ids is None else len(opt.pending_ids)
                ),
                "y_history": y_list[-128:],
                "best_history": best_trace[-128:],
                "recent": recent_rows,
            }
        )

    if fig_out is None and np is not None and len(all_opts) >= 2:
        auto_series = []
        for name, item in all_opts[:5]:
            ya = np.asarray(getattr(item, "y_obs", None), dtype=float)
            if ya.ndim == 1:
                ya = ya[:, None]
            if ya.shape[0] <= 0:
                continue
            prim = ya[:, 0] if ya.shape[1] == 1 else np.sum(ya, axis=1)
            running = -math.inf
            bt = []
            for v in prim.tolist():
                fv = float(v)
                running = max(running, fv)
                if math.isfinite(running):
                    bt.append(round(running, 6))
            if bt:
                auto_series.append(
                    {
                        "label": str(name)[:40],
                        "x": list(range(1, len(bt) + 1))[-128:],
                        "y": bt[-128:],
                        "dashed": False,
                    }
                )
        if len(auto_series) >= 2:
            summary["fig"] = {
                "kind": "curves",
                "title": "Cumulative Best Objective Comparison",
                "subtitle": "Auto-detected OptimizerState trajectories in workspace",
                "x_label": "Evaluations",
                "y_label": "Best Objective",
                "log_y": False,
                "series": auto_series,
            }

    return summary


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


while True:
    try:
        raw = sys.stdin.readline()
    except KeyboardInterrupt:
        continue
    if not raw:
        break
    raw = raw.strip()
    if not raw:
        continue
    try:
        req = json.loads(raw)
        op = req.get("op", "")
        if op == "status":
            emit(
                {
                    "ok": True,
                    "alive": True,
                    "pid": os.getpid(),
                    "capabilities": _CAPS_CACHE,
                }
            )
        elif op == "exec":
            code_src = str(req.get("code", ""))
            reset_ns = bool(req.get("resetNamespace", False))
            emit(exec_script(code_src, reset_ns))
        elif op == "repl":
            line_src = str(req.get("code", ""))
            emit(repl_push(line_src))
        elif op == "complete":
            prefix = str(req.get("prefix", ""))
            emit({"ok": True, "matches": complete_prefix(prefix)})
        elif op == "reset":
            reset_namespace()
            emit({"ok": True, "state": None, "mode": "local_native"})
        else:
            emit({"ok": False, "error": f"unknown kernel op: {op}"})
    except KeyboardInterrupt:
        emit(
            {
                "ok": False,
                "stdout": "",
                "stderr": "KeyboardInterrupt",
                "incomplete": False,
                "elapsed_ms": 0.0,
                "state": summarize_state(_REPL_NS),
                "mode": "local_native",
            }
        )
    except Exception:  # noqa: BLE001
        emit(
            {
                "ok": False,
                "stdout": "",
                "stderr": traceback.format_exc(),
                "incomplete": False,
                "elapsed_ms": 0.0,
                "state": None,
                "mode": "local_native",
            }
        )
