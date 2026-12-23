"""SQLite trajectory cache, fingerprinting, and report/SVG persistence."""

from __future__ import annotations

import functools
import hashlib
import json
import time
import types
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

try:
    import sqlite3 as _sqlite3
except ImportError:
    _sqlite3 = None

if TYPE_CHECKING:
    import sqlite3

import numpy as np

from ..config.encode import encode
from ..config.optimizer import OptimizerConfig
from .recipe import Arm
from .results import PairedReport
from .tasks import PythonTask


class _Hasher(Protocol):
    def update(self, data: bytes, /) -> None: ...


@dataclass(frozen=True)
class SeedMeta:
    """Recorded metrics and convergence trace for one local trajectory."""

    seed: int
    init_loss: float
    accepts: int
    elapsed_s: float
    losses: list[float]


@dataclass(frozen=True)
class TrajKey:
    """Identity tuple for caching a local study trajectory."""

    key: str
    env_id: str
    arm_id: str
    rep: int


_MEM_CACHE: dict[str, tuple[SeedMeta, bytes | None]] = {}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS py_traj_v2 (
    traj_key TEXT PRIMARY KEY,
    env_id TEXT NOT NULL,
    arm_id TEXT NOT NULL,
    rep INTEGER NOT NULL,
    completed INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    init_loss REAL NOT NULL,
    accepts INTEGER NOT NULL,
    elapsed_s REAL NOT NULL,
    best_losses TEXT NOT NULL,
    state_blob BLOB
);
"""


def _hashclosure(
    h: _Hasher,
    closure: tuple[types.CellType, ...],
    seen: set[int] | None = None,
) -> None:
    seen = set() if seen is None else seen
    for cell in closure:
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val)
            h.update(f"ndarray:{arr.dtype.str}:{arr.shape}:".encode() + arr.tobytes())
        elif isinstance(
            val, (type(None), bool, int, float, complex, str, bytes, np.generic)
        ):
            h.update(f"scalar:{type(val).__qualname__}:{val!r}".encode())
        elif isinstance(val, types.ModuleType):
            h.update(f"module:{val.__name__}".encode())
        elif isinstance(val, functools.partial) and id(val) not in seen:
            seen.add(id(val))
            h.update(b"partial\0")
            for bound in (val.func, val.args, val.keywords or {}):
                _hashclosure(h, (types.CellType(bound),), seen)
            seen.discard(id(val))
        elif callable(val) and isinstance(
            getattr(val, "__code__", None), types.CodeType
        ):
            h.update(b"callable\0")
            _hashcode(h, val.__code__, val, seen)
        elif callable(val):
            label = getattr(val, "__qualname__", None) or getattr(val, "__name__", None)
            if label:
                module = getattr(val, "__module__", "") or ""
                h.update(f"callable:{module}.{label}".encode())
            else:
                h.update(
                    f"obj:{type(val).__module__}.{type(val).__qualname__}".encode()
                )
        elif (
            isinstance(val, (tuple, list, dict, set, frozenset)) and id(val) not in seen
        ):
            seen.add(id(val))
            items = (
                sorted((f"{type(k).__qualname__}:{k!r}", v) for k, v in val.items())
                if isinstance(val, dict)
                else sorted(val, key=lambda x: f"{type(x).__qualname__}:{x!r}")
                if isinstance(val, (set, frozenset))
                else val
            )
            h.update(f"col:{type(val).__qualname__}:{len(items)}\0".encode())
            _hashclosure(h, tuple(types.CellType(x) for x in items), seen)
            seen.discard(id(val))
        else:
            h.update(f"obj:{type(val).__module__}.{type(val).__qualname__}".encode())
        h.update(b"\0")


def _hashcode(
    h: _Hasher,
    code: types.CodeType,
    target: object,
    seen: set[int] | None = None,
    globs: dict[str, object] | None = None,
) -> None:
    seen = set() if seen is None else seen
    if target is not None:
        if id(target) in seen:
            h.update(b"cycle\0")
            return
        seen.add(id(target))
    raw_g = getattr(target, "__globals__", None)
    globs = raw_g if isinstance(raw_g, dict) else globs
    h.update(code.co_code + b"\0")
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            h.update(b"code\0")
            _hashcode(h, const, None, seen, globs)
        else:
            h.update(repr(const).encode("utf-8"))
        h.update(b"\0")
    h.update(repr(code.co_names).encode("utf-8") + b"\0")
    if globs is not None:
        for name in sorted(set(code.co_names)):
            if name in globs:
                h.update(f"global:{name}=".encode())
                _hashclosure(h, (types.CellType(globs[name]),), seen)
    closure = getattr(target, "__closure__", None)
    if isinstance(closure, tuple):
        _hashclosure(h, closure, seen)
    if target is not None:
        for label in ("__defaults__", "__kwdefaults__"):
            h.update(label.encode() + b"\0")
            _hashclosure(h, (types.CellType(getattr(target, label, None)),), seen)
        state = getattr(target, "__dict__", None)
        if isinstance(state, dict):
            h.update(b"funcdict\0")
            _hashclosure(h, (types.CellType(state),), seen)


def fn_fingerprint(fn: Callable[..., object]) -> bytes:
    """Compute a deterministic digest of an in-process Python objective."""
    h = hashlib.sha256()
    ver = getattr(fn, "__baux_version__", None)
    if ver is not None:
        h.update(f"ver:{ver!r}\0".encode())
    if isinstance(fn, functools.partial):
        h.update(b"partial\0")
        _hashclosure(
            h,
            (
                types.CellType(fn.func),
                types.CellType(fn.args),
                types.CellType(fn.keywords or {}),
            ),
        )
        return h.digest()
    code = getattr(fn, "__code__", None)
    target: object = fn
    if code is None and callable(fn):
        target = type(fn).__call__
        code = getattr(target, "__code__", None)
        state = getattr(fn, "__dict__", None)
        if isinstance(state, dict):
            for k in sorted(state):
                h.update(f"attr:{k}={state[k]!r}\0".encode())
        slots = getattr(type(fn), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for s in sorted(slots):
            if hasattr(fn, s):
                h.update(f"slot:{s}={getattr(fn, s)!r}\0".encode())
    if isinstance(code, types.CodeType):
        _hashcode(h, code, target)
    else:
        h.update(f"{type(fn).__module__}.{type(fn).__qualname__}".encode())
    return h.digest()


def open_cache(cache_dir: Path) -> sqlite3.Connection | None:
    """Open or initialize the SQLite trajectory cache under `cache_dir`."""
    if _sqlite3 is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    conn = _sqlite3.connect(str(cache_dir / "py_study_v2.sqlite3"), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(_SCHEMA)
    return conn


def _optfacets(arm: Arm, eff_cfg: OptimizerConfig) -> bytes:
    opt = arm.opt
    facets = {
        "config": encode(eff_cfg),
        "algorithm": opt.algorithm,
        "distribution": opt.distribution,
        "candidates": opt.candidates,
        "arms": opt.arms,
        "pareto_scales": opt.pareto_scales,
        "surrogate": None if opt.surrogate is None else asdict(opt.surrogate),
        "restart": None if opt.restart is None else asdict(opt.restart),
        "morbo": None if opt.morbo is None else asdict(opt.morbo),
        "manifold": None if opt.manifold is None else asdict(opt.manifold),
    }
    return json.dumps(facets, sort_keys=True, default=repr).encode("utf-8")


def traj_key(
    pt: PythonTask,
    arm: Arm,
    eff_cfg: OptimizerConfig,
    rep: int,
    device: str,
    study_seed: int,
) -> str:
    """Compute a content-addressed cache key for one `(task, arm, rep)`."""
    h = hashlib.sha256(b"baux-py-traj-v3\0")
    h.update(pt.name.encode("utf-8") + b"\0")
    h.update(fn_fingerprint(pt.fn) + b"\0")
    h.update(np.ascontiguousarray(pt.bounds, dtype=np.float64).tobytes() + b"\0")
    h.update((b"max" if pt.maximize else b"min") + str(pt.num_arms).encode("utf-8"))
    h.update(b"\0" + _optfacets(arm, eff_cfg) + b"\0")
    h.update(f"{device}\0{study_seed}:{rep}".encode())
    return h.hexdigest()


def rep_seed(env_id: str, rep: int, study_seed: int) -> int:
    """Derive a deterministic 63-bit seed for one repetition."""
    digest = hashlib.sha256(
        f"baux-py-seed:{env_id}:{rep}:{study_seed}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def load_traj(
    conn: sqlite3.Connection | None, key: str
) -> tuple[SeedMeta, bytes | None] | None:
    """Load cached trajectory metadata and optional frozen checkpoint blob."""
    if conn is None:
        return _MEM_CACHE.get(key)
    row = conn.execute(
        "SELECT seed, init_loss, accepts, elapsed_s, best_losses, state_blob "
        "FROM py_traj_v2 WHERE traj_key=?",
        (key,),
    ).fetchone()
    if row is None:
        return None
    meta = SeedMeta(
        seed=int(row[0]),
        init_loss=float(row[1]),
        accepts=int(row[2]),
        elapsed_s=float(row[3]),
        losses=json.loads(row[4]),
    )
    return meta, row[5]


def save_traj(
    conn: sqlite3.Connection | None,
    ident: TrajKey,
    meta: SeedMeta,
    blob: bytes | None,
) -> None:
    """Persist trajectory metadata and optional checkpoint blob."""
    if conn is None:
        _MEM_CACHE[ident.key] = (
            SeedMeta(
                meta.seed,
                meta.init_loss,
                meta.accepts,
                meta.elapsed_s,
                list(meta.losses),
            ),
            blob,
        )
        return
    conn.execute(
        "INSERT OR REPLACE INTO py_traj_v2 "
        "(traj_key, env_id, arm_id, rep, completed, seed, init_loss, accepts, "
        "elapsed_s, best_losses, state_blob) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ident.key,
            ident.env_id,
            ident.arm_id,
            ident.rep,
            len(meta.losses),
            meta.seed,
            meta.init_loss,
            meta.accepts,
            meta.elapsed_s,
            json.dumps(meta.losses),
            blob,
        ),
    )
    conn.commit()


def rust_report(report: PairedReport) -> dict[str, object]:
    """Encode a `PairedReport` into the runner JSON schema."""
    return {
        "env_id": report.env_id,
        "horizon": report.horizon,
        "common_reps": list(report.common_reps),
        "max_paired_init_drift": report.init_drift,
        "baseline_cell_id": report.baseline_id,
        "arms": [
            {
                "cell_id": a.cell_id,
                "arm_id": a.arm_id,
                "baseline": a.baseline,
                "n_seeds": a.n_seeds,
                "init_mean": a.init_mean,
                "init_sem": a.init_sem,
                "loss_mean": a.loss_mean,
                "loss_sem": a.loss_sem,
                "loss_median": a.loss_median,
                "loss_iqr": a.loss_iqr,
                "best_seed_loss": a.best_loss,
                "delta_vs_base_mean": a.delta_mean,
                "delta_vs_base_sem": a.delta_sem,
                "wins": a.wins,
                "ties": a.ties,
                "losses": a.losses,
                "p_raw": a.p_raw,
                "p_holm": a.p_holm,
            }
            for a in report.arms
        ],
    }


def write_run(
    root: Path,
    env_id: str,
    frozen: Mapping[str, object],
    report: PairedReport,
    metas: list[tuple[str, Arm, dict[int, SeedMeta]]],
) -> Path:
    """Write `manifest.json`, `spec.json`, `report.json`, and `arms.json`."""
    slug = env_id.replace(":", "_").replace("/", "_")
    out_dir = (
        root / ".cache" / "baux" / "runs" / "py_study" / f"{slug}-{time.time_ns()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(frozen, indent=2, sort_keys=True) + "\n"
    (out_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    (out_dir / "spec.json").write_text(manifest_text, encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(rust_report(report), indent=2) + "\n", encoding="utf-8"
    )
    arms_json = [
        {
            "cell_id": cid,
            "arm_id": arm_obj.name,
            "baseline": arm_obj.baseline,
            "factors": [list(f) for f in arm_obj.factors],
            "traces": [
                {
                    "rep": rep,
                    "seed": m.seed,
                    "init_loss": m.init_loss,
                    "final_loss": m.losses[-1] if m.losses else 0.0,
                    "accepts": m.accepts,
                    "elapsed_s": m.elapsed_s,
                    "loss_curve": m.losses,
                }
                for rep, m in sorted(rep_map.items())
            ],
        }
        for cid, arm_obj, rep_map in metas
    ]
    (out_dir / "arms.json").write_text(
        json.dumps(arms_json, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def _svgseries(
    metas: list[tuple[str, Arm, dict[int, SeedMeta]]],
) -> list[tuple[str, np.ndarray]]:
    series: list[tuple[str, np.ndarray]] = []
    for _, arm_obj, rep_map in metas:
        curves = [
            np.asarray(m.losses, dtype=float) for m in rep_map.values() if m.losses
        ]
        if curves:
            min_len = min(len(c) for c in curves)
            series.append(
                (arm_obj.name, np.mean([c[:min_len] for c in curves], axis=0))
            )
    return series


def _svgcurve(
    idx: int, label: str, curve: np.ndarray, geom: tuple[int, float, float]
) -> tuple[str, str]:
    palette = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2")
    max_x, y_min, y_span = geom
    color = palette[idx % len(palette)]
    denom = max(max_x - 1, len(curve) - 1, 1)
    pts = [
        f"{64 + (step_i / denom) * 552:.2f},"
        f"{332 - ((float(val) - y_min) / y_span) * 296:.2f}"
        for step_i, val in enumerate(curve)
    ]
    poly = (
        f'<polyline fill="none" stroke="{color}" stroke-width="2" '
        f'points="{" ".join(pts)}"/>'
    )
    txt = (
        f'<text x="608" y="{54 + idx * 18}" text-anchor="end" '
        f'font-family="sans-serif" font-size="12" fill="{color}">{label}</text>'
    )
    return poly, txt


def write_svg(
    out_dir: Path,
    env_id: str,
    metas: list[tuple[str, Arm, dict[int, SeedMeta]]],
) -> str:
    """Emit a self-contained SVG convergence plot into `out_dir`."""
    series = _svgseries(metas)
    ys = np.concatenate([c for _, c in series]) if series else np.array([0.0, 1.0])
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    y_span = (y_max - y_min) if y_max > y_min else 1.0
    max_x = max((len(c) for _, c in series), default=2)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="380" '
        'viewBox="0 0 640 380">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="64" y="24" font-family="sans-serif" font-size="14" '
        f'font-weight="600" fill="#111827">{env_id} convergence</text>',
        '<rect x="64" y="36" width="552" height="296" fill="none" stroke="#d1d5db"/>',
    ]
    for idx, (label, curve) in enumerate(series):
        lines.extend(_svgcurve(idx, label, curve, (max_x, y_min, y_span)))
    lines.append("</svg>\n")
    svg_path = out_dir / "convergence.svg"
    svg_path.write_text("\n".join(lines), encoding="utf-8")
    return str(svg_path)
