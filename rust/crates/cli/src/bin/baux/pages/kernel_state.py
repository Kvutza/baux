"""REPL workspace state summarization for the local native kernel worker."""

import math
import sys

from kernel_fig import extract_fig, json_scalar


def _collectopts(ns, opt_cls):
    """Collect deduplicated active OptimizerState entries in namespace order."""
    all_opts = []
    seen_ids = set()
    for key, val in ns.items():
        if key.startswith("_") or not isinstance(val, opt_cls):
            continue
        if int(getattr(val, "num_observations", 0)) <= 0 and key != "state":
            continue
        oid = id(val)
        if oid in seen_ids:
            continue
        seen_ids.add(oid)
        all_opts.append((key, val))
    return all_opts


def _pickopt(ns, opt_cls, all_opts):
    """Select the primary OptimizerState variable name and object."""
    if isinstance(ns.get("state"), opt_cls):
        return "state", ns["state"]
    if all_opts:
        return all_opts[-1]
    for key in reversed(list(ns.keys())):
        if not key.startswith("_") and isinstance(ns[key], opt_cls):
            return key, ns[key]
    return None, None


def _primtrace(y_raw, np):
    """Extract primary objective trace and cumulative-best history."""
    if y_raw is None:
        return None, [], []
    ya = np.asarray(y_raw, dtype=float)
    if ya.ndim == 1:
        ya = ya[:, None]
    if ya.shape[0] <= 0:
        return None, [], []
    prim = ya[:, 0] if ya.shape[1] == 1 else np.sum(ya, axis=1)
    y_list = []
    best_trace = []
    running = -math.inf
    for val in prim.tolist():
        fv = float(val)
        running = max(running, fv)
        y_list.append(fv if math.isfinite(fv) else None)
        best_trace.append(running if math.isfinite(running) else None)
    return prim, y_list, best_trace


def _recentrows(x_raw, prim, best_trace, np):
    """Build the trailing observation rows for the inspector table."""
    if x_raw is None or prim is None:
        return []
    xa = np.asarray(x_raw, dtype=float)
    start = max(0, xa.shape[0] - 8)
    rows = []
    for idx in range(start, xa.shape[0]):
        row_x = [round(float(z), 4) for z in xa[idx, :6].tolist()]
        best_val = best_trace[idx]
        rows.append(
            {
                "obs": idx + 1,
                "y": round(float(prim[idx]), 6),
                "x": row_x,
                "best_so_far": (
                    round(float(best_val), 6) if best_val is not None else None
                ),
            }
        )
    return rows


def _bestx(opt, np):
    """Format best_x as a short list of rounded floats."""
    best_x_val = getattr(opt, "best_x", None)
    if best_x_val is None:
        return None
    arr = np.asarray(best_x_val, dtype=float).ravel()
    return [round(float(z), 5) for z in arr[:8].tolist()]


def _bestrepr(opt):
    """Return a bounded repr of best_params if available."""
    bp = getattr(opt, "best_params", None)
    if bp is None:
        return None
    try:
        text = repr(bp)
    except Exception:  # noqa: BLE001
        return None
    return text[:177] + "..." if len(text) > 180 else text


def _optsummary(opt_name, opt, np):
    """Build the JSON-safe summary payload for an OptimizerState."""
    prim, y_list, best_trace = _primtrace(getattr(opt, "y_obs", None), np)
    recent_rows = _recentrows(getattr(opt, "x_obs", None), prim, best_trace, np)
    return {
        "var": opt_name,
        "dim": int(opt.dim),
        "epoch": int(opt.epoch),
        "num_observations": int(opt.num_observations),
        "num_regions": int(opt.num_regions),
        "tr_length": json_scalar(opt.tr_length),
        "best_y": json_scalar(opt.best_y),
        "best_x": _bestx(opt, np),
        "best_params": _bestrepr(opt),
        "pending_count": 0 if opt.pending_ids is None else len(opt.pending_ids),
        "y_history": y_list[-128:],
        "best_history": best_trace[-128:],
        "recent": recent_rows,
    }


def _autocurve(name, item, np):
    """Build one cumulative-best trajectory curve for auto-comparison."""
    ya = np.asarray(getattr(item, "y_obs", None), dtype=float)
    if ya.ndim == 1:
        ya = ya[:, None]
    if ya.shape[0] <= 0:
        return None
    prim = ya[:, 0] if ya.shape[1] == 1 else np.sum(ya, axis=1)
    running = -math.inf
    bt = []
    for val in prim.tolist():
        running = max(running, float(val))
        if math.isfinite(running):
            bt.append(round(running, 6))
    if not bt:
        return None
    return {
        "label": str(name)[:40],
        "x": list(range(1, len(bt) + 1))[-128:],
        "y": bt[-128:],
        "dashed": False,
    }


def _autofig(all_opts, np):
    """Build an auto-detected multi-state comparison figure when >= 2 states exist."""
    auto_series = []
    for name, item in all_opts[:5]:
        entry = _autocurve(name, item, np)
        if entry is not None:
            auto_series.append(entry)
    if len(auto_series) < 2:
        return None
    return {
        "kind": "curves",
        "title": "Cumulative Best Objective Comparison",
        "subtitle": "Auto-detected OptimizerState trajectories in workspace",
        "x_label": "Evaluations",
        "y_label": "Best Objective",
        "log_y": False,
        "series": auto_series,
    }


def summarize_state(ns):
    """Extract a JSON-safe summary of active OptimizerState and figure objects."""
    baux = sys.modules.get("baux")
    np = sys.modules.get("numpy")
    opt_cls = getattr(baux, "OptimizerState", None) if baux is not None else None
    all_opts = _collectopts(ns, opt_cls) if opt_cls is not None else []
    opt_name, opt = (
        _pickopt(ns, opt_cls, all_opts) if opt_cls is not None else (None, None)
    )
    fig_out = extract_fig(ns.get("fig"))
    if opt is None and fig_out is None:
        return None
    summary = {"fig": fig_out}
    if opt is not None and np is not None:
        summary.update(_optsummary(opt_name, opt, np))
    if fig_out is None and np is not None and len(all_opts) >= 2:
        auto_fig = _autofig(all_opts, np)
        if auto_fig is not None:
            summary["fig"] = auto_fig
    return summary
