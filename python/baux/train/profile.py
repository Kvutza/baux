"""Hardware step profiles, Kineto/Perfetto trace export, and CUPTI profiling."""

from __future__ import annotations

import gzip
import importlib
import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_CAPS: dict[str, tuple[float, float]] = {
    "metal4": (3.6, 120.0),
    "cuda": (989.0, 3350.0),
    "cpu": (1.0, 100.0),
}


@dataclass(frozen=True)
class PlanInfo:
    """Active compiled or whole-program synthesized plan telemetry."""

    recipe: str
    launches: int
    scratch_bytes: int
    trials: int
    duplicates: int
    hint: bool


@dataclass(frozen=True)
class KernelSpan:
    """One hardware-timed kernel dispatch from `baux.train.profile`."""

    name: str
    spec_idx: int
    stream: int
    start_us: float
    dur_us: float
    flops: int
    min_bytes: int
    regs: int
    smem: int
    spills: int


def _aggrows(
    spans: tuple[KernelSpan, ...], peak_f: float, peak_b: float
) -> list[dict[str, float | int | str]]:
    by_spec: dict[
        tuple[int, int, int], tuple[str, int, float, float, float, int, int, int, int]
    ] = {}
    for s in spans:
        ms = s.dur_us / 1.0e3
        cf = s.flops / (peak_f * 1.0e9)
        mf = s.min_bytes / (peak_b * 1.0e6)
        key = (s.spec_idx, s.flops, s.min_bytes)
        prev = by_spec.get(key)
        if prev is None:
            by_spec[key] = (
                s.name,
                1,
                ms,
                cf,
                mf,
                s.flops,
                s.min_bytes,
                s.regs,
                s.spills,
            )
        else:
            by_spec[key] = (
                prev[0],
                prev[1] + 1,
                prev[2] + ms,
                prev[3] + cf,
                prev[4] + mf,
                prev[5],
                prev[6],
                max(prev[7], s.regs),
                max(prev[8], s.spills),
            )
    out: list[dict[str, float | int | str]] = []
    for idx, (nm, calls, ms, cf, mf, flops, mbytes, regs, spills) in by_spec.items():
        fl = max(cf, mf)
        eff = min(fl / ms, 1.0) if ms > 0.0 else 1.0
        out.append(
            {
                "spec_idx": idx[0],
                "kernel": nm,
                "calls": calls,
                "gpu_ms": ms,
                "compute_floor_ms": cf,
                "mem_floor_ms": mf,
                "floor_ms": fl,
                "headroom_ms": max(ms - fl, 0.0),
                "eff": eff,
                "tflops": (flops * calls / (ms * 1.0e9)) if ms > 0.0 else 0.0,
                "gb_s": (mbytes * calls / (ms * 1.0e6)) if ms > 0.0 else 0.0,
                "ai": (flops / mbytes) if mbytes > 0 else 0.0,
                "regs": regs,
                "spills": spills,
            }
        )
    out.sort(
        key=lambda r: (
            float(r["headroom_ms"]) + (1.0e3 if int(r["spills"]) > 0 else 0.0)
        ),
        reverse=True,
    )
    return out


def _richtable(title: str, rows: list[dict[str, float | int | str]]) -> str | None:
    try:
        r_con = importlib.import_module("rich.console")
        r_tbl = importlib.import_module("rich.table")
    except ImportError:
        return None
    tbl = r_tbl.Table(title=title)
    for col in ("kernel", "calls", "gpu_ms", "headroom", "eff", "tflops", "gb/s", "sp"):
        tbl.add_column(col, justify="left" if col == "kernel" else "right")
    for r in rows:
        tbl.add_row(
            str(r["kernel"]),
            str(r["calls"]),
            f"{float(r['gpu_ms']):.3f}",
            f"{float(r['headroom_ms']):.3f}",
            f"{100.0 * float(r['eff']):.0f}%",
            f"{float(r['tflops']):.2f}",
            f"{float(r['gb_s']):.1f}",
            str(r["spills"]),
        )
    buf = io.StringIO()
    r_con.Console(file=buf, force_terminal=False, width=104).print(tbl)
    return buf.getvalue().rstrip()


def _kinetodoc(prof: StepProfile) -> dict[str, object]:
    events: list[dict[str, object]] = [
        {
            "ph": "M",
            "pid": 0,
            "tid": 0,
            "name": "process_name",
            "args": {"name": "CPU"},
        },
        {
            "ph": "M",
            "pid": 1,
            "tid": 0,
            "name": "process_name",
            "args": {"name": f"GPU ({prof.target})"},
        },
    ]
    for eid, s in enumerate(prof.spans, start=1):
        c_ts = round(s.start_us, 3)
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": f"launch::{s.name}",
                "pid": 0,
                "tid": 0,
                "ts": c_ts,
                "dur": 1.0,
                "args": {"External id": eid, "spec_idx": s.spec_idx},
            }
        )
        events.append(
            {
                "ph": "s",
                "id": eid,
                "cat": "ac2g",
                "name": "ac2g",
                "pid": 0,
                "tid": 0,
                "ts": c_ts,
            }
        )
        events.append(
            {
                "ph": "f",
                "id": eid,
                "bp": "e",
                "cat": "ac2g",
                "name": "ac2g",
                "pid": 1,
                "tid": s.stream,
                "ts": c_ts,
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": s.name,
                "pid": 1,
                "tid": s.stream,
                "ts": c_ts,
                "dur": round(max(s.dur_us, 0.1), 3),
                "args": {
                    "External id": eid,
                    "stream": s.stream,
                    "spec_idx": s.spec_idx,
                    "flops": s.flops,
                    "min_bytes": s.min_bytes,
                    "registers per thread": s.regs,
                    "shared memory": s.smem,
                    "spill_bytes": s.spills,
                },
            }
        )
    return {
        "schemaVersion": 1,
        "deviceProperties": [{"id": 0, "name": prof.target}],
        "traceEvents": events,
    }


@dataclass(frozen=True)
class StepProfile:
    """Single-step GPU execution profile ready for Perfetto, HTA, and autotuning."""

    target: str
    wall_ms: float
    gpu_ms: float
    spans: tuple[KernelSpan, ...]
    peak_tflops: float = 0.0
    peak_gbs: float = 0.0

    def summary(
        self,
        *,
        peak_tflops: float | None = None,
        peak_gbs: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        """Aggregate kernels ranked by roofline headroom (`gpu_ms - floor_ms`)."""
        def_f, def_b = _CAPS.get(self.target, (3.6, 120.0))
        return _aggrows(
            self.spans,
            peak_tflops or self.peak_tflops or def_f,
            peak_gbs or self.peak_gbs or def_b,
        )

    def table(self, limit: int = 12) -> str:
        """Render top kernels using `rich` when available (plain fallback otherwise)."""
        rows = self.summary()[: max(int(limit), 1)]
        title = (
            f"BAUX StepProfile ({self.target}) "
            f"gpu={self.gpu_ms:.2f}ms wall={self.wall_ms:.2f}ms ({len(self.spans)} ops)"
        )
        if rendered := _richtable(title, rows):
            return rendered
        lines = [title]
        lines.extend(
            f"  {r['kernel']:<24} x{int(r['calls']):<4} "
            f"gpu={float(r['gpu_ms']):6.2f}ms gap={float(r['headroom_ms']):6.2f}ms "
            f"eff={100.0 * float(r['eff']):3.0f}% sp={int(r['spills'])}"
            for r in rows
        )
        return "\n".join(lines)

    def to_dataframe(self) -> object:
        """Return a `pandas.DataFrame` of per-kernel roofline rows."""
        pd = importlib.import_module("pandas")
        return pd.DataFrame(self.summary())

    def save_trace(self, path: str | Path) -> Path:
        """Export a Kineto-schema trace readable by Perfetto, HTA, and TensorBoard."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(_kinetodoc(self)).encode("utf-8")
        if dst.suffix == ".gz":
            dst.write_bytes(gzip.compress(raw))
        else:
            dst.write_bytes(raw)
        return dst


def from_raw(
    raw: tuple[
        str,
        float,
        float,
        int,
        int,
        list[tuple[str, int, int, float, float, int, int, int, int, int]],
    ],
) -> StepProfile:
    """Decode the raw PyO3 profile tuple into a typed `StepProfile`."""
    target, wall_ms, gpu_ms, peak_gflops, bw_gbs, spans = raw
    return StepProfile(
        target=str(target),
        wall_ms=float(wall_ms),
        gpu_ms=float(gpu_ms),
        spans=tuple(
            KernelSpan(
                name=str(n),
                spec_idx=int(si),
                stream=int(st),
                start_us=float(su),
                dur_us=float(du),
                flops=int(fl),
                min_bytes=int(mb),
                regs=int(rg),
                smem=int(sm),
                spills=int(sp),
            )
            for n, si, st, su, du, fl, mb, rg, sm, sp in spans
        ),
        peak_tflops=float(peak_gflops) / 1.0e3,
        peak_gbs=float(bw_gbs),
    )


def torch_profile[T](fn: Callable[[], T], trace_path: str | Path) -> T:
    """Wrap a BAUX call in `torch.profiler` (CUPTI) to export a native Kineto trace."""
    tp = importlib.import_module("torch.profiler")
    torch = importlib.import_module("torch")
    acts = [tp.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        acts.append(tp.ProfilerActivity.CUDA)
    dst = Path(trace_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tp.profile(activities=acts, record_shapes=False) as prof:
        out = fn()
    prof.export_chrome_trace(str(dst))
    return out
