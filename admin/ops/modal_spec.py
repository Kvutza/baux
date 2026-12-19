"""Local config resolution, source hashing, and multi-seed summary for Modal BO-EP."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

MIN_CONTEXT = 32_768
SUPPORTED_GPUS = (
    "A100-80GB",
    "H100",
    "H100!",
    "H200",
    "B200",
    "B200+",
    "H100:8",
    "H200:8",
)
CORPORA_SPEC: dict[str, tuple[str, float]] = {
    "fineweb": ("d12b11ba98d8ae0bdb20", 4.459247),
    "fineweb-slowrun-100m-v1": ("d12b11ba98d8ae0bdb20", 4.459247),
    # GPT-2 BPE (V=50,257) FineWeb corpus presets; matches corpus.rs fallback.
    "slowrun_gpt2": ("slowrun_gpt2_100m", 4.440_516_257_215_304),
    "slowrun-gpt2-100m-v1": ("slowrun_gpt2_100m", 4.440_516_257_215_304),
    "slowrun_gpt2_1b": ("slowrun_gpt2_1b", 4.440_516_257_215_304),
    "slowrun-gpt2-1b-v1": ("slowrun_gpt2_1b", 4.440_516_257_215_304),
    "code": ("e5affc7074473b693c70", 2.975771),
    "swe": ("898276905a68b27bd748", 2.829672),
}


def gpu_sm(gpu: str) -> int:
    """Map a Modal GPU name to its CUDA compute capability as `sm` major*10+minor."""
    for prefix, sm in (("B200", 100), ("H100", 90), ("H200", 90), ("A100", 80)):
        if gpu.startswith(prefix):
            return sm
    if gpu == "L4" or gpu.startswith("L4:"):
        return 89
    raise ValueError(f"unknown GPU for sm mapping: {gpu}")


_SKIP_PARTS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        ".cache",
        ".git",
        ".jj",
        ".lake",
        "buck-out",
        "target",
    }
)


def _hashfiles(root: Path, base: str, h_src: Any, h_cuda: Any) -> None:
    top = root / base
    paths = [top] if top.is_file() else sorted(top.rglob("*"))
    for path in paths:
        relative = path.relative_to(root)
        if not path.is_file() or any(part in _SKIP_PARTS for part in relative.parts):
            continue
        if path.suffix == ".pyc":
            continue
        rel = str(relative).encode()
        data = path.read_bytes()
        h_src.update(rel + b"\0" + data)
        if base in ("rust/crates/baux/semantics", "rust/crates/cuda"):
            h_cuda.update(rel + b"\0" + data)


def source_hashes(root: Path) -> tuple[str, str]:
    """Content-address the CUDA Python package and separate semantics/CUDA audit key."""
    h_src, h_cuda = hashlib.sha256(), hashlib.sha256()
    for rel in (
        "BUCK",
        ".buckconfig",
        "admin/pins.json",
        "admin/buck2/cuda/cuda.bcfg",
        "admin/toolchains/rust.bzl",
        "admin/toolchains/cxx.bzl",
        "admin/buck2/reindeer_rules.bzl",
    ):
        data = (root / rel).read_bytes()
        h_src.update(rel.encode() + b"\0" + data)
        h_cuda.update(rel.encode() + b"\0" + data)
    for base in (
        "Cargo.toml",
        "Cargo.lock",
        "uv.lock",
        "admin/targets.bzl",
        "admin/buck2/cuda/defs.bzl",
        "admin/buck2/python.bzl",
        "admin/ops/boep_build.py",
        "admin/ops/boep_gpu.py",
        "admin/ops/cuda_cmds.py",
        "admin/ops/cuda_digest.py",
        "admin/ops/cuda_env.py",
        "admin/ops/cuda_wheel.py",
        "admin/ops/modal_boep.py",
        "admin/ops/modal_build.py",
        "admin/ops/modal_spec.py",
        "rust/crates/baux/semantics",
        "rust/crates/baux",
        "rust/crates/baux/artifact",
        "rust/crates/baux/neighbor-index",
        "rust/crates/baux-py",
        "rust/crates/cuda",
        "rust/crates/fbt",
        "python/baux",
    ):
        _hashfiles(root, base, h_src, h_cuda)
    return h_src.hexdigest()[:16], h_cuda.hexdigest()[:16]


def parse_extra(raw: str) -> dict[str, Any]:
    """Parse comma-separated `key=val` CLI overrides."""
    out: dict[str, Any] = {}
    for item in (p.strip() for p in raw.split(",") if p.strip()):
        k, _, v = item.partition("=")
        k, v = k.strip(), v.strip()
        out[k] = (
            float(v)
            if k
            in (
                "lr",
                "lr_embed",
                "ridge",
                "decay",
                "bpt",
                "momentum",
                "tied_cap",
                "kacz_vel",
                "secant",
            )
            else v.lower() in ("1", "true", "yes")
            if k
            in (
                "skip_checks",
                "ada_ns",
                "metric_gs",
            )
            else v
            if k
            in (
                "arch",
                "save_name",
                "schedule_path",
                "schedule",
                "mode",
                "pull",
                "dtype",
            )
            else int(v)
        )
    return out


def resolve_cfg(
    base: dict[str, Any], spec_json: str, extra: str
) -> tuple[dict[str, Any], str]:
    """Merge defaults, optional spec JSON, and `--extra` flags and validate."""
    cfg = dict(base)
    if spec_json:
        cfg.update(json.loads(Path(spec_json).read_text(encoding="utf-8")))
    cfg.update(parse_extra(extra))
    gpu, corpus = str(cfg["gpu"]), str(cfg["corpus"])
    if gpu not in SUPPORTED_GPUS or corpus not in CORPORA_SPEC:
        raise ValueError(f"Unsupported gpu={gpu!r} or corpus={corpus!r}")
    if int(cfg.get("tokens", MIN_CONTEXT)) < MIN_CONTEXT:
        raise ValueError(f"tokens must be >= {MIN_CONTEXT}, got {cfg.get('tokens')!r}")
    corpus_key, default_bpt = CORPORA_SPEC[corpus]
    if not cfg.get("bpt") and corpus_key not in (
        "slowrun_gpt2_100m",
        "slowrun_gpt2_1b",
    ):
        cfg["bpt"] = default_bpt
    if cfg["action"] == "calibrate" and not cfg.get("stop_round"):
        cfg["stop_round"] = 32
    return cfg, corpus_key


def build_jobs(
    cfg: dict[str, Any], src_sha: str, corpus_key: str
) -> list[dict[str, Any]]:
    """Expand `matrix` or `reps` into parallel GPU worker payloads."""
    stamp = f"{corpus_key}-r{cfg['rounds']}-{int(time.time())}"
    if isinstance(cfg.get("matrix"), list) and cfg["matrix"]:
        base = {k: v for k, v in cfg.items() if k != "matrix"}
        return [
            {
                **base,
                **item,
                "src_sha": src_sha,
                "corpus_key": corpus_key,
                "run_id": f"{stamp}-job{i}",
                "skip_checks": bool(item.get("skip_checks", base.get("skip_checks")))
                or (i > 0),
            }
            for i, item in enumerate(cfg["matrix"])
        ]
    n_reps = max(1, int(cfg["reps"]))
    base_seed = int(cfg.get("seed", 42))
    return [
        {
            **cfg,
            "src_sha": src_sha,
            "corpus_key": corpus_key,
            "run_id": f"{stamp}-rep{i}",
            "skip_checks": bool(cfg.get("skip_checks")) or (i > 0),
            **(
                {"seed": base_seed + i}
                if cfg["action"] in ("train", "ir-train") and n_reps > 1
                else {}
            ),
        }
        for i in range(n_reps)
    ]


def summarize_runs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate typed `BoepRunRecord` dicts into multi-seed mean/median/IQR."""
    if not records:
        return {"n": 0, "records": []}
    vals = sorted(float(r["final_val"]) for r in records)
    bpbs = sorted(float(r["final_bpb"]) for r in records)
    fours = sorted(float(r["final_four"]) for r in records)
    gains = sorted(float(r["ctx_gain"]) for r in records)
    ms_list = sorted(
        float(r.get("avg_ms", r.get("avg_step_wall_ms", 0.0))) for r in records
    )
    iqr = (
        (lambda xs: xs[-1] - xs[0])
        if len(vals) < 4
        else (
            lambda xs: (
                statistics.quantiles(xs, n=4)[2] - statistics.quantiles(xs, n=4)[0]
            )
        )
    )
    return {
        "n": len(records),
        "val_mean": statistics.fmean(vals),
        "val_median": statistics.median(vals),
        "val_iqr": iqr(vals),
        "bpb_mean": statistics.fmean(bpbs),
        "bpb_median": statistics.median(bpbs),
        "bpb_iqr": iqr(bpbs),
        "four_mean": statistics.fmean(fours),
        "four_median": statistics.median(fours),
        "four_iqr": iqr(fours),
        "ctx_gain_mean": statistics.fmean(gains),
        "avg_ms_mean": statistics.fmean(ms_list),
        "records": records,
    }


def write_outputs(
    results: list[dict[str, Any]], result_json: str, log_out: str
) -> None:
    """Print multi-seed summary and write typed JSON summary and raw logs."""
    records = [r["record"] for r in results if r.get("record") is not None]
    summary = summarize_runs(records)
    if records:
        print(
            f"BOEP_SUMMARY n={summary['n']} val={summary['val_mean']:.4f} "
            f"(med={summary['val_median']:.4f} iqr={summary['val_iqr']:.4f}) "
            f"four={summary['four_mean']:.4f} "
            f"(med={summary['four_median']:.4f} iqr={summary['four_iqr']:.4f}) "
            f"bpb={summary['bpb_mean']:.4f} "
            f"(med={summary['bpb_median']:.4f} iqr={summary['bpb_iqr']:.4f}) "
            f"ctx={summary['ctx_gain_mean']:+.3f} ms={summary['avg_ms_mean']:.1f}",
            flush=True,
        )
    if result_json:
        p = Path(result_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if log_out:
        p = Path(log_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "\n\n=== REP ===\n\n".join(r["log"] for r in results), encoding="utf-8"
        )
        print(f"Saved logs to {p}", flush=True)
