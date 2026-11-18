"""Live Metal 4 tests for the pure functional `baux.fbt` neural training API."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Literal

import baux
import numpy as np
import pytest
from baux import experimental as exp

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("baux.baux_rust") is None,
    reason="baux_rust extension unavailable",
)

METAL_ONLY = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="resident Metal 4 tests require macOS Apple Silicon",
)


def _pattern(
    seq_len: int, vocab: int, period: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(seq_len + 1, dtype=np.uint32)
    stream = ((idx % period) * 7 + 3) % vocab
    return stream[:-1].copy(), stream[1:].copy()


def test_schedules() -> None:
    cos = exp.cosine_decay()
    assert cos(1, 128) == pytest.approx(1.0, abs=1e-6)
    assert cos(129, 128) == pytest.approx(0.10, abs=1e-6)
    assert cos(0, 128) == pytest.approx(cos(1, 128), abs=1e-6)
    assert cos(1, 0) == pytest.approx(cos(1, 1), abs=1e-6)
    with pytest.raises(ValueError, match="must be >= 0"):
        cos(-1, 128)
    with pytest.raises(ValueError, match="must be >= 0"):
        cos(1, -128)

    w = exp.warmup_decay(warmup=0.03, decay=0.20)
    assert w(1, 512) < w(16, 512)
    assert w(256, 512) == pytest.approx(1.0, abs=1e-6)
    assert 0.05 < w(460, 512) < 0.5
    assert w(512, 512) == pytest.approx(0.0, abs=1e-6)

    q = exp.sqrt_decay(warmup=32, t0=512.0, decay=0.15)
    assert q(500, 2442) == pytest.approx(q(500, 24416), abs=1e-6)
    assert q(2442, 2442) == pytest.approx(0.0, abs=1e-6)

    g0 = exp.StepGuard()
    g1, s1 = g0.observe(10.0)
    assert s1 == pytest.approx(1.0)
    assert math.isnan(g0.ema_loss)
    assert g1.ema_loss == pytest.approx(10.0)

    g2, s2 = g1.observe(11.0)
    assert s2 == pytest.approx(1.0)
    assert g2.backoffs == 0

    g3, s3 = g2.observe(14.5)
    assert s3 == pytest.approx(0.5)
    assert g3.backoffs == 1
    assert g2.backoffs == 0

    g4, s4 = g3.observe(float("nan"))
    assert s4 == pytest.approx(0.0)
    assert g4.backoffs == 2


def test_config() -> None:
    opt = (
        exp.boep(
            mode="kron-polar",
            lr=0.003,
            ridge=0.04,
            kron_rank=16,
            tied_cap=3.0,
            ada_ns=True,
        )
        | exp.cosine_decay()
    )
    assert opt.mode == "kron-polar"
    assert opt.kron_rank == 16
    assert opt.tied_cap == pytest.approx(3.0)
    assert opt.ada_ns is True
    assert opt.schedule == exp.cosine_decay()

    m = exp.Transformer(
        layers=2, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )
    assert m.qkv_width == 256
    assert m.param_count > 0

    mhc = exp.Mhc(
        layers=2,
        d_model=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ffn_width=64,
        experts=4,
        top_k=2,
        vocab=128,
        context=64,
    )
    assert mhc.experts == 4 and mhc.top_k == 2

    with pytest.raises(ValueError, match="q_heads"):
        exp.Transformer(layers=2, width=128, q_heads=3, kv_heads=1)
    with pytest.raises(ValueError, match="mode"):
        exp.boep(mode="invalid")  # ty: ignore[invalid-argument-type]


@METAL_ONLY
@pytest.mark.parametrize(
    "mode", ["newton-polar", "kron-polar"], ids=["newton_polar", "kron_polar"]
)
def test_denseboep(mode: Literal["newton-polar", "kron-polar"], tmp_path: Path) -> None:
    model = exp.Transformer(
        layers=2, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )
    opt = exp.boep(
        mode=mode, lr=0.004, lr_embed=0.01, ridge=0.05, decay=0.0, kron_rank=8
    )
    toks, lbls = _pattern(seq_len=128, vocab=256, period=8)

    s0 = exp.init(model, opt, key=baux.key(42), seq_len=128, steps=32)
    assert isinstance(s0, exp.State)
    assert s0.param_count == model.param_count
    assert s0.layout == model.layout
    assert not s0.consumed
    assert exp.stats(s0).finite

    # Invalid token ID must fail cleanly without consuming s0.
    bad_toks = toks.copy()
    bad_toks[0] = 9999
    with pytest.raises(ValueError, match="out of range"):
        exp.step(s0, bad_toks, lbls)
    assert not s0.consumed

    init_nll = exp.loss(s0, toks, lbls)
    s1, m1 = exp.step(s0, toks, lbls)
    assert s0.consumed and not s1.consumed
    assert math.isfinite(m1.loss) and m1.step == 1

    # Consumed state must reject further reads or transitions immediately.
    with pytest.raises(ValueError, match="consumed"):
        exp.step(s0, toks, lbls)
    with pytest.raises(ValueError, match="consumed"):
        exp.loss(s0, toks, lbls)

    # Pure functional scan decreases NLL on repeating sequence.
    s2, trace = exp.scan(s1, [(toks, lbls)] * 11)
    assert len(trace) == 11
    assert s2.step == 12
    assert all(math.isfinite(m.loss) and m.step_wall_ms > 0.0 for m in trace)
    final_nll = exp.loss(s2, toks, lbls)
    assert final_nll < init_nll - 0.5
    assert exp.stats(s2).finite

    # SafeTensors save/load (file path and bytes) preserves digest and loss bit-for-bit.
    ckpt_path = exp.save(s2, tmp_path / "dense.safetensors")
    digest_trained = exp.digest(s2)
    fresh = exp.init(model, opt, key=baux.key(99), seq_len=128, steps=32)
    assert exp.digest(fresh) != digest_trained
    restored = exp.load(fresh, ckpt_path)
    assert fresh.consumed
    assert exp.digest(restored) == digest_trained
    assert exp.loss(restored, toks, lbls) == pytest.approx(final_nll, abs=1e-6)


@METAL_ONLY
def test_densemuon() -> None:
    model = exp.Transformer(
        layers=2, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )
    toks, lbls = _pattern(seq_len=128, vocab=256, period=8)

    s_boep = baux.init(
        model, exp.boep(lr=0.004, lr_embed=0.01), key=baux.key(7), seq_len=128, steps=16
    )
    s_muon = baux.init(
        model, exp.muon(lr=0.004, lr_embed=0.01), key=baux.key(7), seq_len=128, steps=16
    )
    assert baux.digest(s_boep) == baux.digest(s_muon)
    init_nll = exp.loss(s_boep, toks, lbls)
    assert exp.loss(s_muon, toks, lbls) == pytest.approx(init_nll, abs=1e-6)

    # Async submit / wait releasing GIL.
    pending = exp.submit(s_muon, toks, lbls)
    assert s_muon.consumed
    s_muon, m1 = pending.wait()
    assert math.isfinite(m1.loss) and m1.step == 1

    # Pipelined scan(prefetch=True) for both Muon and BO-EP.
    s_muon, muon_trace = baux.scan(s_muon, [(toks, lbls)] * 7, prefetch=True)
    s_boep, boep_trace = baux.scan(s_boep, [(toks, lbls)] * 8, prefetch=True)
    assert len(muon_trace) == 7 and len(boep_trace) == 8
    assert exp.loss(s_muon, toks, lbls) < init_nll - 0.5
    assert exp.loss(s_boep, toks, lbls) < init_nll - 0.5


@METAL_ONLY
def test_outerbo() -> None:
    model = exp.Transformer(
        layers=1, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=128
    )
    toks, lbls = _pattern(seq_len=128, vocab=128, period=6)

    space = baux.Space({"lr": baux.Log(1e-3, 1e-2), "ridge": baux.Log(1e-2, 2e-1)})
    bo = baux.init(space, baux.lhd(2) | baux.enn(k=2) | baux.ucb(), key=baux.key(11))
    for _ in range(3):
        bo, batch = baux.ask(bo, 1)
        hp = batch.params[0]
        assert isinstance(hp, dict)
        state = exp.init(
            model,
            exp.boep(lr=float(hp["lr"]), lr_embed=0.01, ridge=float(hp["ridge"])),
            key=baux.key(0),
            seq_len=128,
            steps=6,
        )
        state, _ = exp.scan(state, [(toks, lbls)] * 4)
        score = -exp.loss(state, toks, lbls)
        bo, _ = baux.tell(bo, batch, [score])

    assert bo.best_y is not None and math.isfinite(bo.best_y)
    assert isinstance(bo.best_params, dict)
    assert "lr" in bo.best_params and "ridge" in bo.best_params


@METAL_ONLY
@pytest.mark.parametrize(
    "mode", ["newton-polar", "kron-polar"], ids=["mhc4_newton", "mhc4_kron"]
)
def test_fbtboep(mode: Literal["newton-polar", "kron-polar"]) -> None:
    model = exp.Mhc(
        layers=2,
        d_model=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ffn_width=64,
        experts=4,
        top_k=2,
        vocab=256,
        context=64,
        shortlist_k=8,
    )
    opt = exp.boep(
        mode=mode,
        lr=0.02,
        lr_embed=0.05,
        ridge=0.01,
        decay=0.0,
    )
    toks, lbls = _pattern(seq_len=64, vocab=256, period=8)

    s0 = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
    assert s0.param_count > 0
    assert exp.stats(s0).finite

    nll0 = exp.loss(s0, toks, lbls)
    assert math.isfinite(nll0)

    s1, metrics = exp.step(s0, toks, lbls)
    assert s0.consumed
    assert math.isfinite(metrics.loss) and metrics.step == 1
    assert exp.stats(s1).finite

    nll1 = exp.loss(s1, toks, lbls)
    ablated_nll = exp.loss(s1, toks, lbls, zero="attention_output")
    assert math.isfinite(ablated_nll)

    blob = exp.dumps(s1)
    d1 = exp.digest(s1)
    s2 = exp.load(s1, blob)
    assert exp.digest(s2) == d1
    assert exp.loss(s2, toks, lbls) == pytest.approx(nll1, abs=1e-6)


@METAL_ONLY
def test_resume() -> None:
    """A checkpoint taken mid-training must reproduce the next step exactly.

    Two identical fresh states: step one, dump it, load the dump into the
    second, then step both on the same batch with no overrides. The
    loaded state must reproduce the live one as a value (same step
    counter, same weights after the next step); a weights-only
    checkpoint (fresh momentum / RMT basis / step seed) diverges.
    """
    model = exp.Mhc(
        layers=2,
        d_model=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ffn_width=64,
        experts=4,
        top_k=2,
        vocab=256,
        context=64,
        shortlist_k=8,
    )
    opt = exp.boep(mode="rmt-polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = _pattern(seq_len=64, vocab=256, period=8)

    live = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
    fresh = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
    live, _ = exp.step(live, toks, lbls)

    resumed = exp.load(fresh, exp.dumps(live))
    assert resumed.step == live.step
    assert exp.digest(resumed) == exp.digest(live)
    # Strong oracle: full checkpoint bytes (weights + optimizer state +
    # host metadata) reconstruct identically, not just the weight digest.
    assert exp.dumps(resumed) == exp.dumps(live)

    live, mlive = exp.step(live, toks, lbls)
    resumed, mresumed = exp.step(resumed, toks, lbls)
    assert resumed.step == live.step == mlive.step == mresumed.step
    assert exp.digest(resumed) == exp.digest(live)


@METAL_ONLY
def test_polarsteps() -> None:
    """Optimizer knobs accepted by `boep` must take effect on mHC4 init.

    `polar_steps=1` vs `5` (Muon) and `kron_rank=1` vs `8` (KronPolar)
    on identical fresh states must diverge after one step; dense-only
    knobs (`tied_cap`, `ada_ns`, `kacz_vel`, `metric_gs`) must be
    rejected instead of ignored.
    """
    model = exp.Mhc(
        layers=2,
        d_model=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ffn_width=64,
        experts=4,
        top_k=2,
        vocab=256,
        context=64,
        shortlist_k=8,
    )
    toks, lbls = _pattern(seq_len=64, vocab=256, period=8)

    def stepped(opt: exp.Optimizer) -> str:
        state = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
        state, _ = exp.step(state, toks, lbls)
        return exp.digest(state)

    def polopt(
        mode: Literal["polar", "kron-polar"] = "polar",
        polar_steps: int = 5,
        kron_rank: int = 8,
        tied_cap: float = 0.0,
        ada_ns: bool = False,
        kacz_vel: float = 0.0,
        metric_gs: bool = False,
    ) -> exp.Optimizer:
        return exp.boep(
            mode=mode,
            lr=0.02,
            lr_embed=0.05,
            ridge=0.01,
            decay=0.0,
            polar_steps=polar_steps,
            kron_rank=kron_rank,
            tied_cap=tied_cap,
            ada_ns=ada_ns,
            kacz_vel=kacz_vel,
            metric_gs=metric_gs,
        )

    five = stepped(polopt(polar_steps=5))
    one = stepped(polopt(polar_steps=1))
    assert one != five

    rank8 = stepped(polopt(mode="kron-polar", kron_rank=8))
    rank1 = stepped(polopt(mode="kron-polar", kron_rank=1))
    assert rank1 != rank8

    for opt in (
        polopt(tied_cap=0.5),
        polopt(ada_ns=True),
        polopt(kacz_vel=0.5),
        polopt(metric_gs=True),
    ):
        with pytest.raises(ValueError, match="Transformer"):
            exp.init(model, opt, key=baux.key(5), steps=8, device="metal")

    # Boundary: Polar Express has 5 polynomials; outside 1..=5 must fail
    # at construction instead of silently clamping to a different run.
    for bad in (0, 6, 99):
        with pytest.raises(ValueError, match="polar_steps"):
            polopt(polar_steps=bad)

    # Dense guard: the already-forwarding path must keep the same contract.
    dense = exp.Transformer(
        layers=1, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )

    def stepped_dense(opt: exp.Optimizer) -> str:
        state = exp.init(
            dense, opt, key=baux.key(5), seq_len=64, steps=8, device="metal"
        )
        state, _ = exp.step(state, toks, lbls)
        return exp.digest(state)

    assert stepped_dense(polopt(polar_steps=1)) != stepped_dense(polopt(polar_steps=5))


@METAL_ONLY
def test_kaczdef() -> None:
    """`kacz_iters=0` means the architecture default (2) on mHC4, not 1."""
    model = exp.Mhc(
        layers=2,
        d_model=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ffn_width=64,
        experts=4,
        top_k=2,
        vocab=256,
        context=64,
        shortlist_k=8,
    )
    toks, lbls = _pattern(seq_len=64, vocab=256, period=8)

    def stepped(opt: exp.Optimizer) -> str:
        state = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
        state, _ = exp.step(state, toks, lbls)
        return exp.digest(state)

    def kaczopt(iters: int) -> exp.Optimizer:
        return exp.boep(
            mode="polar",
            pull="kacz",
            lr=0.02,
            lr_embed=0.05,
            ridge=0.01,
            decay=0.0,
            kacz_iters=iters,
        )

    assert stepped(kaczopt(0)) == stepped(kaczopt(2))
    assert stepped(kaczopt(0)) != stepped(kaczopt(1))


@METAL_ONLY
def test_cold() -> None:
    """No `cold` warmup setting: dense first step is plain, deterministic."""
    import dataclasses
    import inspect

    assert "cold" not in {f.name for f in dataclasses.fields(exp.Optimizer)}
    assert "cold" not in inspect.signature(exp.boep).parameters

    dense = exp.Transformer(
        layers=1, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )
    opt = exp.boep(mode="polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = _pattern(seq_len=64, vocab=256, period=8)

    def stepped() -> str:
        state = exp.init(
            dense, opt, key=baux.key(5), seq_len=64, steps=8, device="metal"
        )
        state, _ = exp.step(state, toks, lbls)
        return exp.digest(state)

    assert stepped() == stepped()


@METAL_ONLY
def test_denseresume() -> None:
    """Dense checkpoint resume: full state (spike bases included) round-trips."""
    dense = exp.Transformer(
        layers=1, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )
    opt = exp.boep(mode="kron-polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = _pattern(seq_len=64, vocab=256, period=8)

    live = exp.init(dense, opt, key=baux.key(7), seq_len=64, steps=8, device="metal")
    live, _ = exp.step(live, toks, lbls)
    blob = exp.dumps(live)

    fresh = exp.init(dense, opt, key=baux.key(7), seq_len=64, steps=8, device="metal")
    resumed = exp.load(fresh, blob)
    assert resumed.step == live.step
    assert exp.dumps(resumed) == blob

    live, _ = exp.step(live, toks, lbls)
    resumed, _ = exp.step(resumed, toks, lbls)
    assert exp.digest(resumed) == exp.digest(live)


@METAL_ONLY
def test_manager(tmp_path: Path) -> None:
    """Composite manager: step folders, latest, rollback, retention."""
    dense = exp.Transformer(
        layers=1, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )
    mhc = exp.Mhc(
        layers=2,
        d_model=64,
        q_heads=4,
        kv_heads=2,
        head_dim=16,
        ffn_width=64,
        experts=4,
        top_k=2,
        vocab=256,
        context=64,
        shortlist_k=8,
    )
    dopt = exp.boep(mode="polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    mopt = exp.boep(mode="polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = _pattern(seq_len=64, vocab=256, period=8)
    root = tmp_path / "ckpts"

    def fresh() -> tuple[exp.State, exp.State]:
        text = exp.init(
            dense, dopt, key=baux.key(5), seq_len=64, steps=8, device="metal"
        )
        mhcs = exp.init(mhc, mopt, key=baux.key(6), steps=8, device="metal")
        return text, mhcs

    text, mhcs = fresh()
    text, _ = exp.step(text, toks, lbls)
    mhcs, _ = exp.step(mhcs, toks, lbls)
    exp.save_all({"text": text, "mhc": mhcs}, root)
    first = (exp.digest(text), exp.digest(mhcs))
    assert exp.checkpoints(root) == [1]

    text, _ = exp.step(text, toks, lbls)
    mhcs, _ = exp.step(mhcs, toks, lbls)
    exp.save_all({"text": text, "mhc": mhcs}, root)
    assert exp.latest_step(root) == 2

    t_text, t_mhcs = fresh()
    loaded = exp.load_all({"text": t_text, "mhc": t_mhcs}, root)
    assert loaded["text"].step == 2
    assert exp.digest(loaded["text"]) == exp.digest(text)
    assert exp.digest(loaded["mhc"]) == exp.digest(mhcs)

    assert exp.rollback(root, 1) == [2]
    assert exp.latest_step(root) == 1
    t_text, t_mhcs = fresh()
    loaded = exp.load_all({"text": t_text, "mhc": t_mhcs}, root)
    assert (exp.digest(loaded["text"]), exp.digest(loaded["mhc"])) == first

    # Tampered manifest inventory must be rejected on restore.
    import json

    manifest_path = root / "1" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["components"][0]["tensors"][0]["name"] = "tampered"
    manifest_path.write_text(json.dumps(manifest))
    t_text, t_mhcs = fresh()
    try:
        exp.load_all({"text": t_text, "mhc": t_mhcs}, root, step=1)
        raise AssertionError("tampered manifest was accepted")
    except ValueError as exc:
        assert "manifest inventory mismatch" in str(exc)

    loaded_text, _ = exp.step(loaded["text"], toks, lbls)
    loaded_mhcs, _ = exp.step(loaded["mhc"], toks, lbls)
    exp.save_all({"text": loaded_text, "mhc": loaded_mhcs}, root, keep=1)
    assert exp.checkpoints(root) == [2]
