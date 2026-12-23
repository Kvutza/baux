"""Tests for `baux.train.profile` and ecosystem-native `baux.train.open_run`."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import baux
import numpy as np
from baux import train as bt


class _FakeTracker:
    def __init__(self) -> None:
        self.events: list[tuple[int, dict[str, float]]] = []

    def log(self, metrics: dict[str, float], *, step: int) -> None:
        self.events.append((step, dict(metrics)))


def test_profile(tmp_path: Path) -> None:
    """Live Metal 4 / CPU `bt.profile` emits valid Kineto traces and headroom."""
    model = bt.Transformer(
        layers=2, width=64, q_heads=1, kv_heads=1, ffn=bt.SwiGlu(width=64), vocab=128
    )
    opt = bt.boep(mode="block_polar", lr=0.004, lr_embed=0.004, dtype="f32")
    state = bt.init(model, opt, key=baux.key(777), seq_len=64, steps=4, device="auto")
    toks = np.arange(64, dtype=np.uint32) % 128
    lbls = (toks + 1) % 128
    state, met, prof = bt.profile(state, toks, lbls)
    assert met.step == 1
    assert np.isfinite(met.loss)
    assert prof.target in ("metal4", "cuda", "cpu")
    if prof.target in ("metal4", "cuda"):
        assert len(prof.spans) > 0
        assert prof.gpu_ms > 0.0
    rows = prof.summary()
    if prof.spans:
        assert float(rows[0]["gpu_ms"]) >= 0.0
    assert "BAUX StepProfile" in prof.table(limit=5)
    trace_path = prof.save_trace(tmp_path / "step.pt.trace.json.gz")
    doc = json.loads(gzip.decompress(trace_path.read_bytes()).decode("utf-8"))
    assert doc["schemaVersion"] == 1
    if prof.spans:
        cats = {e.get("cat") for e in doc["traceEvents"] if "cat" in e}
        assert {"cpu_op", "kernel", "ac2g"} <= cats


def test_trackrun(tmp_path: Path) -> None:
    """`bt.open_run` writes `config.json`, `metrics.jsonl`, trace, and dispatches."""
    sink = _FakeTracker()
    cfg = {"mode": "block_polar", "lr": 0.0025, "rounds": 2}
    span = bt.KernelSpan("bgemm_64", 0, 0, 0.0, 250.0, 1_000_000, 4096, 32, 0, 0)
    prof = bt.StepProfile("metal4", 0.4, 0.25, (span,))
    with bt.open_run(
        "smoke", cfg, root=tmp_path, backends="local", tracker=sink
    ) as run:
        run.log({"train/loss": 4.2, "val/bpb": 1.8}, step=1)
        run.log_profile(prof, step=1)
        run_dir = run.run_dir
    cfg_doc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["config"]["mode"] == "block_polar"
    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert (run_dir / "profile.pt.trace.json.gz").is_file()
    assert (run_dir / "profile.json").is_file()
    assert len(sink.events) == 2
    assert sink.events[0][0] == 1
    assert sink.events[0][1]["train/loss"] == 4.2
