"""Live Metal 4 tests for mHC4 optimizer modes, knobs, and CPU/Metal parity."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Literal

import baux
import numpy as np
import pytest
from baux import experimental as exp

from tests.python_api.fbtcases import denseone, mhcmodel, pattern

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("baux.baux_rust") is None,
        reason="baux_rust extension unavailable",
    ),
    pytest.mark.skipif(
        sys.platform != "darwin",
        reason="resident Metal 4 tests require macOS Apple Silicon",
    ),
]


def _polopt(**overrides: Any) -> exp.Optimizer:
    params: dict[str, Any] = {
        "mode": "polar",
        "lr": 0.02,
        "lr_embed": 0.05,
        "ridge": 0.01,
        "decay": 0.0,
    }
    params.update(overrides)
    return exp.boep(**params)


def _mhcstep(
    model: exp.Mhc,
    opt: exp.Optimizer,
    toks: np.ndarray,
    lbls: np.ndarray,
    n: int = 1,
) -> str:
    state = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
    for _ in range(n):
        state, _ = exp.step(state, toks, lbls)
    return exp.digest(state)


def _stepdigest(
    model: exp.Transformer,
    opt: exp.Optimizer,
    toks: np.ndarray,
    lbls: np.ndarray,
) -> str:
    state = exp.init(model, opt, key=baux.key(5), seq_len=64, steps=8, device="metal")
    state, _ = exp.step(state, toks, lbls)
    return exp.digest(state)


def _checkparity(
    model: exp.Mhc,
    opt: exp.Optimizer,
    toks: np.ndarray,
    lbls: np.ndarray,
) -> None:
    sc = exp.init(model, opt, key=baux.key(7), steps=8, device="cpu")
    sm = exp.init(model, opt, key=baux.key(7), steps=8, device="metal")
    lc0, lm0 = exp.loss(sc, toks, lbls), exp.loss(sm, toks, lbls)
    for _ in range(2):
        sc, _ = exp.step(sc, toks, lbls)
        sm, _ = exp.step(sm, toks, lbls)
    lc1, lm1 = exp.loss(sc, toks, lbls), exp.loss(sm, toks, lbls)
    assert abs(lc0 - lm0) < 1e-3
    assert abs(lc1 - lm1) < 2.5e-2
    assert lm1 < lm0
    fresh = exp.init(model, opt, key=baux.key(7), steps=8, device="metal")
    resumed = exp.load(fresh, exp.dumps(sm))
    assert exp.dumps(resumed) == exp.dumps(sm)


@pytest.mark.parametrize(
    "mode",
    ["newton-polar", "kron-polar", "strip-polar"],
    ids=["mhc4_newton", "mhc4_kron", "mhc4_strip"],
)
def test_fbtboep(mode: Literal["newton-polar", "kron-polar", "strip-polar"]) -> None:
    model = mhcmodel()
    opt = _polopt(mode=mode)
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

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


def test_polarsteps() -> None:
    """Polar steps, kron rank, and metric/cap/NS knobs must diverge on mHC4."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

    five = _mhcstep(model, _polopt(polar_steps=5), toks, lbls)
    one = _mhcstep(model, _polopt(polar_steps=1), toks, lbls)
    assert one != five

    rank8 = _mhcstep(model, _polopt(mode="kron-polar", kron_rank=8), toks, lbls)
    rank1 = _mhcstep(model, _polopt(mode="kron-polar", kron_rank=1), toks, lbls)
    assert rank1 != rank8

    for opt in (
        _polopt(tied_cap=3.0),
        _polopt(ada_ns=True),
        _polopt(metric_gs=True),
        _polopt(mode="rel-faml", metric_gs=True, tied_cap=3.0),
        _polopt(mode="strip-polar", strip_width=16, metric_gs=True, tied_cap=3.0),
    ):
        assert _mhcstep(model, opt, toks, lbls) != five


def test_stripkacz() -> None:
    """Strip width, Kaczmarz velocity, and secant knobs take effect on mHC4."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

    sp16 = _mhcstep(
        model, _polopt(mode="strip-polar", strip_width=16, kron_rank=8), toks, lbls
    )
    assert sp16 == _mhcstep(
        model, _polopt(mode="strip-polar", strip_width=16, kron_rank=16), toks, lbls
    )
    assert sp16 != _mhcstep(
        model, _polopt(mode="strip-polar", strip_width=32, kron_rank=8), toks, lbls
    )

    kbase = _mhcstep(model, _polopt(pull="kacz"), toks, lbls, n=2)
    assert _mhcstep(model, _polopt(pull="kacz", kacz_vel=0.25), toks, lbls, n=2) != (
        kbase
    )

    rbase = _mhcstep(
        model, _polopt(mode="rel-faml", metric_gs=True, secant=0.0), toks, lbls, n=2
    )
    assert (
        _mhcstep(
            model,
            _polopt(mode="rel-faml", metric_gs=True, secant=0.25),
            toks,
            lbls,
            n=2,
        )
        != rbase
    )


def test_cpuparity() -> None:
    """Metal vs CPU parity and exact checkpoint roundtrip for rel-faml/strip-polar."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

    rf_opt = _polopt(
        mode="rel-faml",
        pull="kacz",
        metric_gs=True,
        tied_cap=3.0,
        kacz_vel=0.25,
        secant=0.25,
    )
    _checkparity(model, rf_opt, toks, lbls)

    sp_opt = _polopt(
        mode="strip-polar",
        pull="kacz",
        strip_width=16,
        metric_gs=True,
        tied_cap=3.0,
        kacz_vel=0.25,
    )
    _checkparity(model, sp_opt, toks, lbls)


def test_knobbounds() -> None:
    """Boundary rejection for polar_steps/strip_width and dense polar_steps guard."""
    for bad in (0, 6, 99):
        with pytest.raises(ValueError, match="polar_steps"):
            _polopt(polar_steps=bad)
    for bad in (3, 33):
        with pytest.raises(ValueError, match="strip_width"):
            _polopt(strip_width=bad)
    # `0` selects automatic `O(log D)` sizing instead of raising.
    assert _polopt(kron_rank=0).kron_rank == 0
    assert _polopt(strip_width=0).strip_width == 0

    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    dense = denseone()
    assert _stepdigest(dense, _polopt(polar_steps=1), toks, lbls) != _stepdigest(
        dense, _polopt(polar_steps=5), toks, lbls
    )


def test_kaczdef() -> None:
    """`kacz_iters=0` means the architecture default (2) on mHC4, not 1."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

    assert _mhcstep(model, _polopt(pull="kacz", kacz_iters=0), toks, lbls) == _mhcstep(
        model, _polopt(pull="kacz", kacz_iters=2), toks, lbls
    )
    assert _mhcstep(model, _polopt(pull="kacz", kacz_iters=0), toks, lbls) != _mhcstep(
        model, _polopt(pull="kacz", kacz_iters=1), toks, lbls
    )


def test_recipes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Separate/Fuse/Sink/Auto recipes preserve loss and replay synthesis hints."""
    with pytest.raises(ValueError, match="recipe"):
        _polopt(recipe="bogus")

    dense = denseone()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    opt = _polopt(mode="mnd-diag", dtype="f32")

    s_sep = exp.init(
        dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="separate"
    )
    s_fuse = exp.init(
        dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="fuse"
    )
    s_sink = exp.init(
        dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="sink"
    )
    assert s_sep.launches >= s_fuse.launches >= s_sink.launches > 0
    assert s_sep.scratch_bytes >= s_sink.scratch_bytes > 0
    assert s_sep.seed == s_fuse.seed == s_sink.seed
    assert s_sep.digest() == s_fuse.digest() == s_sink.digest()
    assert (s_sep.recipe, s_fuse.recipe, s_sink.recipe) == ("separate", "fuse", "sink")

    _, m_sep = exp.step(s_sep, toks, lbls)
    _, m_sink = exp.step(s_sink, toks, lbls)
    assert abs(m_sep.loss - m_sink.loss) < 1e-3

    hist = tmp_path / "synth.jsonl"
    monkeypatch.setenv("BAUX_SYNTH_HISTORY", str(hist))
    s_auto1 = exp.init(
        dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="auto"
    )
    assert s_auto1.plan_info.trials >= 1 and hist.is_file()
    s_auto2 = exp.init(
        dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="auto"
    )
    assert s_auto2.plan_info.hint is True
    _, m_auto = exp.step(s_auto2, toks, lbls)
    assert abs(m_sep.loss - m_auto.loss) < 5e-3
