"""GPU-side CUDA Tile IR parity, training, and action dispatch for Modal BO-EP."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TUNE_FLAGS: tuple[tuple[str, str], ...] = (
    ("budget", "--budget"),
    ("dtype", "--dtype"),
    ("m", "--m"),
    ("n", "--n"),
    ("k", "--k"),
)


@dataclass(frozen=True)
class ParityCase:
    label: str
    err_kind: str
    arch: Any
    opt: Any
    seed: int
    tol0: float
    tol1: float


@dataclass(frozen=True)
class RunVols:
    cubins: Path
    corpora: Path
    runs: Path
    reload_cubins: Callable[[], None]
    commit_cubins: Callable[[], None]
    commit_runs: Callable[[], None]


def _runcase(
    baux: Any,
    exp: Any,
    case: ParityCase,
    pair: tuple[Any, Any],
    lines: list[str],
) -> None:
    toks, lbls = pair
    sc = exp.init(case.arch, case.opt, key=baux.key(case.seed), steps=4, device="cpu")
    sg = exp.init(case.arch, case.opt, key=baux.key(case.seed), steps=4, device="cuda")
    lc0, lg0 = exp.loss(sc, toks, lbls), exp.loss(sg, toks, lbls)
    sc, _ = exp.step(sc, toks, lbls)
    sg, mg = exp.step(sg, toks, lbls)
    lc1, lg1 = exp.loss(sc, toks, lbls), exp.loss(sg, toks, lbls)
    d0, diff = abs(lc0 - lg0), abs(lc1 - lg1)
    lines.append(
        f"py-parity {case.label}: cpu={lc0:.4f}->{lc1:.4f} "
        f"cuda={lg0:.4f}->{lg1:.4f} d0={d0:.2e} d1={diff:.2e} "
        f"step_wall_ms={mg.step_wall_ms:.2f}"
    )
    if not math.isfinite(lg1) or d0 > case.tol0 or diff > case.tol1 or not (lg1 < lg0):
        raise RuntimeError(f"{case.err_kind} {case.label}:\n" + "\n".join(lines))


def _basiccases(exp: Any) -> list[ParityCase]:
    from baux import train as bt

    model = bt.Transformer(
        layers=2,
        width=64,
        q_heads=4,
        kv_heads=2,
        vocab=128,
        context=64,
        residual=bt.MhcResidual(),
        attention=bt.LocalWindowAttn(),
        ffn=bt.SharedMoe(experts=4, top_k=2, width=64),
        readout=bt.FullSoftmax(),
    )
    modes = (
        "polar",
        "strip-polar",
        "rmt-polar",
        "rel-faml",
        "newton-polar",
        "kron-polar",
        "poly-polar",
    )
    return [
        ParityCase(
            label=mode,
            err_kind="CUDA Tile IR parity failed for",
            arch=model,
            opt=exp.boep(
                mode=mode,
                lr=0.02,
                lr_embed=0.01,
                ridge=0.01,
                decay=0.0,
                dtype="f32",
                metric_gs=(mode == "rel-faml"),
                tied_cap=3.0 if mode == "rel-faml" else 0.0,
            ),
            seed=7,
            tol0=1e-3,
            tol1=1e-2,
        )
        for mode in modes
    ]


def _mhc5cases(exp: Any) -> list[ParityCase]:
    from baux import train as bt

    order = (0, 1, 2, 1, 2, 3, 4)
    m5e1 = bt.Transformer(
        layers=5,
        width=64,
        q_heads=4,
        kv_heads=2,
        vocab=128,
        context=64,
        residual=bt.MhcResidual(),
        attention=bt.LocalWindowAttn(),
        ffn=bt.SharedMoe(experts=1, top_k=1, width=64),
        layer_order=order,
        readout=bt.FullSoftmax(),
    )
    m5 = bt.Transformer(
        layers=5,
        width=64,
        q_heads=4,
        kv_heads=2,
        vocab=128,
        context=64,
        residual=bt.MhcResidual(),
        attention=bt.LocalWindowAttn(),
        ffn=bt.SharedMoe(experts=4, top_k=2, width=64),
        layer_order=order,
        readout=bt.FullSoftmax(),
    )
    m5s = bt.Transformer(
        layers=5,
        width=64,
        q_heads=4,
        kv_heads=2,
        vocab=128,
        context=64,
        residual=bt.MhcResidual(),
        attention=bt.QuestAttn(block_size=16, top_k=1, chunk_rows=16),
        ffn=bt.SharedMoe(experts=1, top_k=1, width=64),
        layer_order=order,
        readout=bt.FullSoftmax(),
    )
    specs = (
        ("mhc5e1", m5e1, "backprop", "bf16", 5e-3, 1e-2, "polar"),
        ("mhc5s", m5s, "backprop", "bf16", 5e-3, 1.5e-2, "polar"),
        ("mhc5", m5, "backprop", "f32", 1e-3, 1e-2, "polar"),
        ("mhc5", m5, "kacz", "f32", 1e-3, 1.5e-2, "polar"),
        ("mhc5", m5, "backprop", "bf16", 1e-2, 2.5e-2, "polar"),
        ("mhc5", m5, "kacz", "bf16", 1e-2, 2.5e-2, "rel-faml"),
    )
    return [
        ParityCase(
            label=f"{tag}-{mode}-{pull}-{dt}",
            err_kind="CUDA Tile IR 7-visit parity failed for",
            arch=arch,
            opt=exp.boep(
                mode=mode,
                pull=pull,
                lr=0.02,
                lr_embed=0.01,
                ridge=0.01,
                decay=0.0,
                dtype=dt,
                ada_ns=(tag == "mhc5s"),
                metric_gs=(mode == "rel-faml" or tag == "mhc5s"),
                tied_cap=3.0 if mode == "rel-faml" else 0.0,
                kacz_vel=0.25 if mode == "rel-faml" else 0.0,
            ),
            seed=11,
            tol0=tol0,
            tol1=tol1,
        )
        for tag, arch, pull, dt, tol0, tol1, mode in specs
    ]


def py_parity(pkg_dir: Path) -> str:
    """Verify CPU vs CUDA Tile IR loss and single-step parity across modes."""
    import numpy as np

    sys.path.insert(0, str(pkg_dir))
    import baux
    from baux import experimental as exp

    lines: list[str] = []
    idx = np.arange(65, dtype=np.uint32)
    seq = ((idx % 8) * 7 + 3) % 128
    pair = (seq[:-1].copy(), seq[1:].copy())
    for case in _basiccases(exp):
        _runcase(baux, exp, case, pair, lines)
    seq_m5 = (idx * 7 + 3) % 128
    pair_m5 = (seq_m5[:-1].copy(), seq_m5[1:].copy())
    for case in _mhc5cases(exp):
        _runcase(baux, exp, case, pair_m5, lines)
    return "\n".join(lines) + "\n"


def py_train(
    pkg_dir: Path,
    corpus_dir: Path,
    cfg: dict[str, Any],
    on_save: Callable[[], None] | None = None,
    run_dir: Path | None = None,
) -> dict[str, float]:
    from boep_pyapi import run_pytrain

    return run_pytrain(pkg_dir, corpus_dir, cfg, on_save=on_save, run_dir=run_dir)


def _countcubins(cubins: Path) -> int:
    return sum(1 for _ in cubins.glob("*.cubin")) if cubins.is_dir() else 0


def _synccubins(vols: RunVols, before: int, started: float) -> str:
    after = _countcubins(vols.cubins)
    added = max(0, after - before)
    if added > 0:
        vols.commit_cubins()
    elapsed = time.monotonic() - started
    line = f"cubin-cache: before={before} added={added} wall_s={elapsed:.2f}\n"
    print(line, end="", flush=True)
    return line


def _actparity(
    pkg_dir: Path, cfg: dict[str, Any], stream: Callable[..., str]
) -> list[str]:
    raw = str(cfg.get("extra") or cfg.get("suites") or "").replace(",", " ")
    return [stream([str(pkg_dir / "baux-tile"), "tile-parity", *raw.split()])]


def _actprofile(
    pkg_dir: Path, cfg: dict[str, Any], stream: Callable[..., str]
) -> list[str]:
    extra_str = str(cfg.get("extra", "")).strip()
    if extra_str:
        return [stream([str(pkg_dir / "baux-tile"), "mhc-profile", *extra_str.split()])]
    argvs = (
        [],
        ["--exact", "--polar", "--ada-ns", "--mgs"],
        ["--exact", "--rel-faml", "--mgs"],
    )
    return [stream([str(pkg_dir / "baux-tile"), "mhc-profile", *a]) for a in argvs]


def _actpyparity(
    pkg_dir: Path, _cfg: dict[str, Any], _stream: Callable[..., str]
) -> list[str]:
    out = py_parity(pkg_dir)
    print(out, end="", flush=True)
    return [out]


def _acttune(
    pkg_dir: Path, cfg: dict[str, Any], stream: Callable[..., str]
) -> list[str]:
    cmd = [str(pkg_dir / "baux-tile"), "tile-tune"]
    for key, flag in _TUNE_FLAGS:
        if cfg.get(key) not in (None, 0, ""):
            cmd.extend([flag, str(cfg[key])])
    return [stream(cmd)]


_ACTIONS: dict[str, Callable[..., list[str]]] = {
    "tile-parity": _actparity,
    "mhc-profile": _actprofile,
    "py-parity": _actpyparity,
    "tile-tune": _acttune,
}


def _runtrain(
    pkg_dir: Path,
    cfg: dict[str, Any],
    logs: list[str],
    vols: RunVols,
    sync: Callable[[], str],
) -> dict[str, Any]:
    corpus_dir = vols.corpora / str(cfg["corpus_key"])
    run_dir = vols.runs / str(cfg["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    report = py_train(
        pkg_dir, corpus_dir, cfg, on_save=vols.commit_runs, run_dir=run_dir
    )
    summary = json.dumps(report, sort_keys=True) + "\n"
    print(f"BOEP_PY_DONE: {summary}", end="", flush=True)
    logs.extend([summary, sync()])
    full_log = "".join(logs)
    (run_dir / "train.log").write_text(full_log, encoding="utf-8")
    (run_dir / "metrics.json").write_text(summary, encoding="utf-8")
    vols.commit_runs()
    return {"log": full_log, "record": report, "run_dir": str(run_dir)}


def dispatch_gpu(
    cfg: dict[str, Any],
    pkg_dir: Path,
    vols: RunVols,
    stream: Callable[..., str],
) -> dict[str, Any]:
    """Execute a BO-EP GPU action and sync newly compiled cubins."""
    os.environ["TILEIR_CACHE_DIR"] = str(vols.cubins)
    vols.reload_cubins()
    before = _countcubins(vols.cubins)
    started = time.monotonic()

    def _sync() -> str:
        return _synccubins(vols, before, started)

    if not pkg_dir.is_dir():
        raise RuntimeError(f"Prebuilt Python CUDA bundle missing at {pkg_dir}")
    logs = [
        stream(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"]
        )
    ]
    action = str(cfg["action"])
    if handler := _ACTIONS.get(action):
        logs.extend(handler(pkg_dir, cfg, stream))
        logs.append(_sync())
        return {"log": "".join(logs), "record": None}
    if not cfg.get("skip_checks"):
        logs.extend(_actpyparity(pkg_dir, cfg, stream))
    if action == "check":
        logs.append(_sync())
        return {"log": "".join(logs), "record": None}
    return _runtrain(pkg_dir, cfg, logs, vols, _sync)
