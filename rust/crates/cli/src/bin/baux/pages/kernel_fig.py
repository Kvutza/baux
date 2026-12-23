"""Figure payload sanitization for the local native REPL kernel worker."""

import contextlib
import math
import sys


def _numpy():
    """Return the already-loaded numpy module if present."""
    return sys.modules.get("numpy")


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
    np = _numpy()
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
    np = _numpy()
    if np is None:
        return []
    try:
        arr = np.asarray(seq, dtype=float)
    except (TypeError, ValueError):
        return []
    if arr.ndim != 2 or arr.shape[1] < 2:
        return []
    out = []
    for row in arr[:limit]:
        rx = json_scalar(row[0])
        ry = json_scalar(row[1])
        if rx is not None and ry is not None:
            out.append([round(rx, 5), round(ry, 5)])
    return out


def _cleanseries(item, index):
    """Sanitize a single curve series entry."""
    if not isinstance(item, dict):
        return None
    ys = clean_floats(item.get("y", []), limit=160)
    if not ys:
        return None
    xs = clean_floats(item.get("x", []), limit=160)
    if len(xs) != len(ys):
        xs = list(range(1, len(ys) + 1))
    return {
        "label": str(item.get("label", f"series {index}"))[:40],
        "x": xs,
        "y": ys,
        "dashed": bool(item.get("dashed", False)),
    }


def clean_curves(raw):
    """Sanitize a curve-comparison figure payload."""
    if not isinstance(raw, dict):
        return None
    raw_series = raw.get("series")
    if not isinstance(raw_series, (list, tuple)) or not raw_series:
        return None
    series_out = []
    for item in raw_series[:6]:
        cleaned = _cleanseries(item, len(series_out) + 1)
        if cleaned is not None:
            series_out.append(cleaned)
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


def _attachcurves(out, raw):
    """Attach optional sanitized sub-curves to a figure payload."""
    raw_curves = raw.get("curves")
    if isinstance(raw_curves, dict):
        curves_sub = clean_curves(raw_curves)
        if curves_sub is not None:
            out["curves"] = curves_sub
    return out


def _cleancoils(coils):
    """Sanitize tokamak coil parameter rows."""
    coils_out = []
    for coil in (coils or [])[:40]:
        with contextlib.suppress(TypeError, ValueError):
            coils_out.append([round(float(x), 4) for x in coil[:5]])
    return coils_out


def _cleanflux(fg):
    """Sanitize a tokamak flux_grid payload if dimensions are valid."""
    if not isinstance(fg, dict):
        return None
    nr = int(fg.get("nr", 0))
    nz = int(fg.get("nz", 0))
    if nr <= 1 or nz <= 1 or nr * nz > 2500:
        return None
    grid_limit = nr * nz
    return {
        "nr": nr,
        "nz": nz,
        "psi_init": clean_floats(fg.get("psi_init", []), limit=grid_limit),
        "psi_opt": clean_floats(fg.get("psi_opt", []), limit=grid_limit),
        "psi_init_target": json_scalar(fg.get("psi_init_target")),
        "psi_opt_target": json_scalar(fg.get("psi_opt_target")),
    }


def _cleantokamak(raw):
    """Sanitize a tokamak equilibrium figure payload."""
    flux_grid = _cleanflux(raw.get("flux_grid"))
    if flux_grid is None:
        return None
    out = {
        "kind": "tokamak",
        "title": str(raw.get("title", "Tokamak Equilibrium"))[:80],
        "subtitle": str(raw.get("subtitle", ""))[:120],
        "r_range": clean_floats(raw.get("r_range", [0.4, 3.0]), limit=2),
        "z_range": clean_floats(raw.get("z_range", [-1.6, 1.6]), limit=2),
        "first_wall": clean_pairs(raw.get("first_wall", []), limit=128),
        "lcfs": clean_pairs(raw.get("lcfs", []), limit=128),
        "x_point": clean_floats(raw.get("x_point", []), limit=2),
        "coils": _cleancoils(raw.get("coils")),
        "flux_grid": flux_grid,
    }
    return _attachcurves(out, raw)


def _cleanpanel(panel):
    """Sanitize one 2D field panel."""
    if not isinstance(panel, dict):
        return None
    nx = int(panel.get("nx", 0))
    nz = int(panel.get("nz", 0))
    vals = clean_floats(panel.get("vals", []), limit=1024)
    if nx < 2 or nz < 2 or len(vals) != nx * nz:
        return None
    return {
        "label": str(panel.get("label", "field"))[:40],
        "nx": nx,
        "nz": nz,
        "vals": vals,
        "vmin": json_scalar(panel.get("vmin")),
        "vmax": json_scalar(panel.get("vmax")),
    }


def _cleanfield2d(raw):
    """Sanitize a 2D field figure payload."""
    panels_out = []
    for panel in (raw.get("panels") or [])[:2]:
        cleaned = _cleanpanel(panel)
        if cleaned is not None:
            panels_out.append(cleaned)
    if not panels_out:
        return None
    out = {
        "kind": "field2d",
        "title": str(raw.get("title", "2D Field"))[:80],
        "subtitle": str(raw.get("subtitle", ""))[:120],
        "panels": panels_out,
    }
    return _attachcurves(out, raw)


def _cleanband1d(raw):
    """Sanitize a 1D surrogate uncertainty band figure payload."""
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
    return _attachcurves(out, raw)


_FIG_HANDLERS = {
    "curves": clean_curves,
    "tokamak": _cleantokamak,
    "field2d": _cleanfield2d,
    "band1d": _cleanband1d,
}


def extract_fig(raw):
    """Sanitize a structured figure payload from the REPL workspace."""
    if not isinstance(raw, dict):
        return None
    handler = _FIG_HANDLERS.get(str(raw.get("kind", "")))
    return handler(raw) if handler is not None else None
