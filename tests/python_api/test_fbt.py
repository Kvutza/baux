"""Live Metal 4 tests for the pure functional `baux.fbt` neural training API."""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import math
import sys
from pathlib import Path
from typing import Literal

import baux
import numpy as np
import pytest
from baux import experimental as exp

from tests.python_api.fbtcases import densemodel, denseone, pattern

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("baux.bx") is None,
    reason="bx extension unavailable",
)

METAL_ONLY = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="resident Metal 4 tests require macOS Apple Silicon",
)


def _checkbadtok(state: exp.State, toks: np.ndarray, lbls: np.ndarray) -> None:
    bad_toks = toks.copy()
    bad_toks[0] = 9999
    with pytest.raises(ValueError, match="out of range"):
        exp.step(state, bad_toks, lbls)
    assert not state.consumed


def _checkconsumed(state: exp.State, toks: np.ndarray, lbls: np.ndarray) -> None:
    with pytest.raises(ValueError, match="consumed"):
        exp.step(state, toks, lbls)
    with pytest.raises(ValueError, match="consumed"):
        exp.loss(state, toks, lbls)


def _checksave(
    model: exp.Transformer,
    opt: exp.Optimizer,
    state: exp.State,
    batch: tuple[np.ndarray, np.ndarray],
    final_nll: float,
    path: Path,
) -> None:
    toks, lbls = batch
    ckpt_path = exp.save(state, path)
    digest_trained = exp.digest(state)
    fresh = exp.init(model, opt, key=baux.key(99), seq_len=128, steps=32)
    assert exp.digest(fresh) != digest_trained
    restored = exp.load(fresh, ckpt_path)
    assert fresh.consumed
    assert exp.digest(restored) == digest_trained
    assert exp.loss(restored, toks, lbls) == pytest.approx(final_nll, abs=1e-6)


def test_cosinedecay() -> None:
    cos = exp.cosine_decay()
    assert cos(1, 128) == pytest.approx(1.0, abs=1e-6)
    assert cos(129, 128) == pytest.approx(0.10, abs=1e-6)
    assert cos(0, 128) == pytest.approx(cos(1, 128), abs=1e-6)
    assert cos(1, 0) == pytest.approx(cos(1, 1), abs=1e-6)
    with pytest.raises(ValueError, match="must be >= 0"):
        cos(-1, 128)
    with pytest.raises(ValueError, match="must be >= 0"):
        cos(1, -128)


def test_schedules() -> None:
    w = exp.warmup_decay(warmup=0.03, decay=0.20)
    assert w(1, 512) < w(16, 512)
    assert w(256, 512) == pytest.approx(1.0, abs=1e-6)
    assert 0.05 < w(460, 512) < 0.5
    assert w(512, 512) == pytest.approx(0.0, abs=1e-6)

    q = exp.sqrt_decay(warmup=32, t0=512.0, decay=0.15)
    assert q(500, 2442) == pytest.approx(q(500, 24416), abs=1e-6)
    assert q(2442, 2442) == pytest.approx(0.0, abs=1e-6)


def test_stepguard() -> None:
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
            mode="nystrom_polar",
            lr=0.003,
            ridge=0.04,
            kron_rank=16,
            tied_cap=3.0,
            ada_ns=True,
        )
        | exp.cosine_decay()
    )
    assert opt.mode == "nystrom_polar"
    assert opt.kron_rank == 16
    assert opt.tied_cap == pytest.approx(3.0)
    assert opt.ada_ns is True
    assert opt.schedule == exp.cosine_decay()

    m = densemodel()
    assert m.qkv_width == 256
    assert m.param_count > 0

    mhc = baux.train.Transformer(
        layers=2,
        width=64,
        q_heads=4,
        kv_heads=2,
        vocab=128,
        context=64,
        residual=baux.train.MhcResidual(),
        attention=baux.train.LocalWindowAttn(),
        ffn=baux.train.SharedMoe(experts=4, top_k=2, width=64),
        readout=baux.train.SampledSoftmax(negatives=8),
    )
    assert isinstance(mhc.ffn, baux.train.SharedMoe)
    assert mhc.ffn.experts == 4 and mhc.ffn.top_k == 2

    with pytest.raises(ValueError, match="q_heads"):
        exp.Transformer(layers=2, width=128, q_heads=3, kv_heads=1)
    with pytest.raises(ValueError, match="mode"):
        exp.boep(mode="invalid")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "mode", ["nystrom_left", "nystrom_polar"], ids=["newton_polar", "kron_polar"]
)
def test_denseboep(
    mode: Literal["nystrom_left", "nystrom_polar"], tmp_path: Path
) -> None:
    if sys.platform != "darwin":
        pytest.skip("resident Metal 4 tests require macOS Apple Silicon")
    model = densemodel()
    opt = exp.boep(
        mode=mode, lr=0.004, lr_embed=0.01, ridge=0.05, decay=0.0, kron_rank=8
    )
    toks, lbls = pattern(seq_len=128, vocab=256, period=8)

    s0 = exp.init(model, opt, key=baux.key(42), seq_len=128, steps=32)
    assert isinstance(s0, exp.State)
    assert s0.param_count == model.param_count
    assert s0.layout == model.layout
    assert not s0.consumed
    assert exp.stats(s0).finite

    # Invalid token ID must fail cleanly without consuming s0.
    _checkbadtok(s0, toks, lbls)

    init_nll = exp.loss(s0, toks, lbls)
    s1, m1 = exp.step(s0, toks, lbls)
    assert s0.consumed and not s1.consumed
    assert math.isfinite(m1.loss) and m1.step == 1

    # Consumed state must reject further reads or transitions immediately.
    _checkconsumed(s0, toks, lbls)

    # Pure functional scan decreases NLL on repeating sequence.
    s2, trace = exp.scan(s1, [(toks, lbls)] * 11)
    assert len(trace) == 11
    assert s2.step == 12
    assert all(math.isfinite(m.loss) and m.step_wall_ms > 0.0 for m in trace)
    final_nll = exp.loss(s2, toks, lbls)
    assert final_nll < init_nll - 0.5
    assert exp.stats(s2).finite

    # SafeTensors save/load preserves digest and loss bit-for-bit.
    _checksave(model, opt, s2, (toks, lbls), final_nll, tmp_path / "dense.safetensors")


@METAL_ONLY
def test_densemuon() -> None:
    model = densemodel()
    toks, lbls = pattern(seq_len=128, vocab=256, period=8)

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
    model = baux.train.Transformer(
        layers=1,
        width=128,
        q_heads=2,
        kv_heads=1,
        ffn=baux.train.SwiGlu(width=256),
        vocab=128,
    )
    toks, lbls = pattern(seq_len=128, vocab=128, period=6)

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
def test_cold() -> None:
    """No `cold` warmup setting: dense first step is plain, deterministic."""
    assert "cold" not in {f.name for f in dataclasses.fields(exp.Optimizer)}
    assert "cold" not in inspect.signature(exp.boep).parameters

    dense = denseone()
    opt = exp.boep(mode="polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

    s_a, _ = exp.step(
        exp.init(dense, opt, key=baux.key(5), seq_len=64, steps=8, device="metal"),
        toks,
        lbls,
    )
    s_b, _ = exp.step(
        exp.init(dense, opt, key=baux.key(5), seq_len=64, steps=8, device="metal"),
        toks,
        lbls,
    )
    assert exp.digest(s_a) == exp.digest(s_b)


def test_rejectfbt() -> None:
    """Passing experimental `Fbt` into `baux.train.init` must raise TypeError."""
    from typing import Any

    from baux.experimental.fbt import Fbt

    legacy: Any = Fbt(context=128, batch=1)
    with pytest.raises(TypeError, match="standalone JAX/StableHLO trace"):
        baux.train.init(legacy)


def test_transhd() -> None:
    """`Transformer` accepts non-64 even head dimensions."""
    m = baux.train.Transformer(
        layers=1,
        width=64,
        q_heads=2,
        kv_heads=1,
        ffn=baux.train.SwiGlu(width=128),
        vocab=64,
    )
    assert m.head_dim == 32
    assert m.qkv_width == 128


def test_badmodel(tmp_path: Path) -> None:
    """`boep_run._runheader` rejects unknown pretrain model strings."""
    from baux.experiment.boep_opts import BoepOpts
    from baux.experiment.boep_run import _runheader

    spec = baux.task.pretrain(model="fbt", recipe="slowrun", opt=baux.experiment.muon())
    with pytest.raises(ValueError, match="unsupported pretrain model"):
        _runheader(spec, BoepOpts(), {}, tmp_path)
