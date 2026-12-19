"""Live Metal 4 tests for mHC4 optimizer modes, knobs, and CPU/Metal parity."""

from __future__ import annotations

import importlib.util
import json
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
        importlib.util.find_spec("baux.bx") is None,
        reason="bx extension unavailable",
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
    model: exp.Transformer,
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
    model: exp.Transformer,
    opt: exp.Optimizer,
    toks: np.ndarray,
    lbls: np.ndarray,
    tol: float = 2.5e-2,
) -> None:
    sc = exp.init(model, opt, key=baux.key(7), steps=8, device="cpu")
    sm = exp.init(model, opt, key=baux.key(7), steps=8, device="metal")
    lc0, lm0 = exp.loss(sc, toks, lbls), exp.loss(sm, toks, lbls)
    for _ in range(2):
        sc, _ = exp.step(sc, toks, lbls)
        sm, _ = exp.step(sm, toks, lbls)
    lc1, lm1 = exp.loss(sc, toks, lbls), exp.loss(sm, toks, lbls)
    assert abs(lc0 - lm0) < 1e-3
    assert abs(lc1 - lm1) < tol
    assert lm1 < lm0
    fresh = exp.init(model, opt, key=baux.key(7), steps=8, device="metal")
    resumed = exp.load(fresh, exp.dumps(sm))
    assert exp.dumps(resumed) == exp.dumps(sm)


@pytest.mark.parametrize(
    "mode",
    ["nystrom_left", "nystrom_polar", "hadamard_polar"],
    ids=["mhc4_newton", "mhc4_kron", "mhc4_strip"],
)
def test_fbtboep(
    mode: Literal["nystrom_left", "nystrom_polar", "hadamard_polar"],
) -> None:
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

    rank8 = _mhcstep(model, _polopt(mode="nystrom_polar", kron_rank=8), toks, lbls)
    rank1 = _mhcstep(model, _polopt(mode="nystrom_polar", kron_rank=1), toks, lbls)
    assert rank1 != rank8

    for opt in (
        _polopt(tied_cap=3.0),
        _polopt(ada_ns=True),
        _polopt(metric_gs=True),
        _polopt(mode="secant_spiked", metric_gs=True, tied_cap=3.0),
        _polopt(mode="hadamard_polar", strip_width=16, metric_gs=True, tied_cap=3.0),
    ):
        assert _mhcstep(model, opt, toks, lbls) != five


def test_stripkacz() -> None:
    """Strip width, Kaczmarz velocity, and secant knobs take effect on mHC4."""
    model = mhcmodel()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

    sp16 = _mhcstep(
        model, _polopt(mode="hadamard_polar", strip_width=16, kron_rank=8), toks, lbls
    )
    assert sp16 == _mhcstep(
        model, _polopt(mode="hadamard_polar", strip_width=16, kron_rank=16), toks, lbls
    )
    assert sp16 != _mhcstep(
        model, _polopt(mode="hadamard_polar", strip_width=32, kron_rank=8), toks, lbls
    )

    kbase = _mhcstep(model, _polopt(pull="kacz"), toks, lbls, n=2)
    assert _mhcstep(model, _polopt(pull="kacz", kacz_vel=0.25), toks, lbls, n=2) != (
        kbase
    )

    rbase = _mhcstep(
        model,
        _polopt(mode="secant_spiked", metric_gs=True, secant=0.0),
        toks,
        lbls,
        n=2,
    )
    assert (
        _mhcstep(
            model,
            _polopt(mode="secant_spiked", metric_gs=True, secant=0.25),
            toks,
            lbls,
            n=2,
        )
        != rbase
    )


def test_cpuparity() -> None:
    """Metal vs CPU parity and exact checkpoint roundtrip for rel-faml/strip-polar."""
    model = baux.train.Transformer(
        layers=1,
        width=32,
        q_heads=2,
        kv_heads=1,
        vocab=128,
        context=32,
        residual=baux.train.MhcResidual(),
        attention=baux.train.LocalWindowAttn(block_size=16, top_k=2),
        ffn=baux.train.SharedMoe(experts=4, top_k=2, width=32),
        readout=baux.train.SampledSoftmax(negatives=8),
    )
    toks, lbls = pattern(seq_len=32, vocab=128, period=8)

    rf_f32 = _polopt(
        mode="secant_spiked",
        pull="kacz",
        dtype="f32",
        metric_gs=True,
        tied_cap=3.0,
        kacz_vel=0.25,
        secant=0.25,
    )
    _checkparity(model, rf_f32, toks, lbls, tol=1e-3)

    rf_opt = _polopt(
        mode="secant_spiked",
        pull="kacz",
        metric_gs=True,
        tied_cap=3.0,
        kacz_vel=0.25,
        secant=0.25,
    )
    # BF16 top-2 MoE routing can flip a single token boundary across CPU/Metal
    # (median 8-seed diff 1.5e-3; seed 7 flips once to 2.95e-2; f32 is 3.2e-5).
    _checkparity(model, rf_opt, toks, lbls, tol=5e-2)

    sp_opt = _polopt(
        mode="hadamard_polar",
        pull="kacz",
        strip_width=16,
        metric_gs=True,
        tied_cap=3.0,
        kacz_vel=0.25,
    )
    _checkparity(model, sp_opt, toks, lbls)

    # Larger shape where h_bf=Bf16 exercises BF16 shortlist Kaczmarz h_dt.
    big = mhcmodel()
    btoks, blbls = pattern(seq_len=64, vocab=256, period=8)
    _checkparity(big, _polopt(mode="polar", pull="kacz", dtype="bf16"), btoks, blbls)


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


def test_recipes() -> None:
    """Separate/Fuse/Sink recipes preserve launches, scratch, digest, and loss."""
    with pytest.raises(ValueError, match="recipe"):
        _polopt(recipe="bogus")

    dense = denseone()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    opt = _polopt(mode="equil_diag", dtype="f32")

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


@pytest.mark.slow
def test_autorecipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Live Metal ABBA recipe='auto' preserves loss and replays synthesis hints."""
    dense = denseone()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    opt = _polopt(mode="equil_diag", dtype="f32")

    s_sep = exp.init(
        dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="separate"
    )
    _, m_sep = exp.step(s_sep, toks, lbls)

    hist = tmp_path / "synth.jsonl"
    monkeypatch.setenv("BAUX_SYNTH_HISTORY", str(hist))
    s_auto1 = exp.init(
        dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="auto"
    )
    assert s_auto1.plan_info.trials >= 1 and hist.is_file()
    entries = [json.loads(line) for line in hist.read_text().splitlines() if line]
    approved = any(entry["approved"] for entry in entries)
    if approved:
        s_auto2 = exp.init(
            dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="auto"
        )
        assert s_auto2.plan_info.hint is True
    else:
        # Live timing can leave Separate as incumbent on a ~1.4 ms model;
        # replay one real entry marked approved so hint=True stays covered.
        seeded = next(entry for entry in entries if entry["rejection"] is None)
        replay = tmp_path / "replay.jsonl"
        replay.write_text(json.dumps({**seeded, "approved": True}) + "\n")
        monkeypatch.setenv("BAUX_SYNTH_HISTORY", str(replay))
        s_auto2 = exp.init(
            dense, opt, key=baux.key(9), seq_len=64, device="metal", recipe="auto"
        )
        assert s_auto2.plan_info.hint is True
    _, m_auto = exp.step(s_auto2, toks, lbls)
    assert abs(m_sep.loss - m_auto.loss) < 5e-3


def test_trainapi() -> None:
    """Canonical `baux.train` / `bx.train` namespace, CLI, and exact eval NLL."""
    from baux import bx
    from baux.train import cli as train_cli
    from baux.train import optim as train_opt

    assert baux.train.boep is exp.boep
    assert hasattr(bx, "train")
    assert callable(bx.train.train_boep)
    assert callable(bx.fbt.train_boep)
    cli_params = {p.name: p for p in train_cli._cmd.params}
    assert set(getattr(cli_params["mode"].type, "choices", ())) == set(
        train_opt.OPT_MODES
    )
    assert set(getattr(cli_params["expert_opt"].type, "choices", ())) == set(
        train_opt.EXPERT_OPTS
    )
    assert set(getattr(cli_params["embed_opt"].type, "choices", ())) == set(
        train_opt.EMBED_OPTS
    )
    assert set(getattr(cli_params["norm_opt"].type, "choices", ())) == set(
        train_opt.NORM_OPTS
    )

    toks, lbls = pattern(seq_len=32, vocab=64, period=8)
    exact_m = baux.train.Transformer(
        layers=1,
        width=16,
        q_heads=4,
        kv_heads=2,
        vocab=64,
        context=32,
        residual=baux.train.MhcResidual(),
        attention=baux.train.LocalWindowAttn(block_size=16, top_k=2),
        ffn=baux.train.SharedMoe(experts=2, top_k=1, width=8),
        readout=baux.train.FullSoftmax(),
    )
    short_m = baux.train.Transformer(
        layers=1,
        width=16,
        q_heads=4,
        kv_heads=2,
        vocab=64,
        context=32,
        residual=baux.train.MhcResidual(),
        attention=baux.train.LocalWindowAttn(block_size=16, top_k=2),
        ffn=baux.train.SharedMoe(experts=2, top_k=1, width=8),
        readout=baux.train.SampledSoftmax(negatives=8),
    )
    opt = _polopt(mode="polar", dtype="f32")
    s_ex = baux.train.init(exact_m, opt, seed=41, steps=4, device="cpu")
    s_sh = baux.train.init(short_m, opt, seed=41, steps=4, device="cpu")
    assert baux.train.loss(s_sh, toks, lbls) == pytest.approx(
        baux.train.loss(s_ex, toks, lbls), abs=1e-5
    )


def test_grouppolicy() -> None:
    """Explicit parameter-group policies eliminate silent fallbacks and overrides."""
    model = mhcmodel()
    s_mnd = baux.train.init(
        model,
        _polopt(mode="equil_polar", dtype="f32"),
        key=baux.key(3),
        steps=4,
        device="cpu",
    )
    assert s_mnd.group_policy == ("equil_polar", "equil_polar", "adam", "adam")

    with pytest.raises(ValueError, match="batched MoE experts"):
        baux.train.init(
            model,
            _polopt(mode="nystrom_left", expert_opt="match", dtype="f32"),
            key=baux.key(3),
            steps=4,
            device="cpu",
        )

    s_pol = baux.train.init(
        model,
        _polopt(mode="nystrom_left", expert_opt="polar", dtype="f32"),
        key=baux.key(3),
        steps=4,
        device="cpu",
    )
    assert s_pol.group_policy == ("nystrom_left", "polar", "adam", "adam")

    s_pa = baux.train.init(
        model,
        _polopt(
            mode="block_polar",
            embed_opt="adam",
            norm_opt="adam",
            dtype="f32",
        ),
        key=baux.key(3),
        steps=4,
        device="cpu",
    )
    assert s_pa.group_policy == ("block_polar", "block_polar", "adam", "adam")

    with pytest.raises(ValueError, match="unsupported on dense"):
        baux.train.init(
            denseone(),
            _polopt(mode="polar", pull="eki", dtype="f32"),
            key=baux.key(3),
            seq_len=64,
            steps=4,
            device="cpu",
        )


def test_creditpolicy() -> None:
    """Machine-computed credit_policy exposes exact mechanisms and coverage."""
    from baux.experiment.boep_opts import BoepOpts

    assert baux.train.boep().pull == "backprop"
    with pytest.raises(ValueError, match="unsupported pull"):
        baux.train.boep(pull="expect")  # ty: ignore[invalid-argument-type]
    assert baux.train.muon().pull == "backprop"
    assert BoepOpts().pull == "backprop"
    with pytest.raises(ValueError, match="unsupported boep pull"):
        BoepOpts(pull="expect")  # ty: ignore[invalid-argument-type]

    # Dense Transformer: backprop is truly W^T, kacz is 100% weight-transport-free.
    d_bp = baux.train.init(
        denseone(),
        _polopt(mode="polar", pull="backprop", dtype="f32"),
        key=baux.key(7),
        seq_len=32,
        steps=4,
        device="cpu",
    )
    cp_dbp = d_bp.credit_policy
    assert isinstance(cp_dbp, baux.train.CreditPolicy)
    assert cp_dbp.pull == "backprop"
    assert cp_dbp.qkv == "backprop"
    assert cp_dbp.out == "backprop"
    assert cp_dbp.shared == "backprop"
    assert cp_dbp.readout == "backprop"
    assert cp_dbp.routed_moe == "none"
    assert cp_dbp.mhc_site == "none"
    assert cp_dbp.wt_gemms > 0
    assert cp_dbp.zero_wt_params == 0
    assert cp_dbp.zero_wt_coverage == pytest.approx(0.0)

    d_kz = baux.train.init(
        denseone(),
        _polopt(mode="polar", pull="kacz", dtype="f32"),
        key=baux.key(7),
        seq_len=32,
        steps=4,
        device="cpu",
    )
    cp_dkz = d_kz.credit_policy
    assert cp_dkz.pull == "kacz"
    assert cp_dkz.qkv == "kacz"
    assert cp_dkz.out == "kacz"
    assert cp_dkz.shared == "kacz"
    assert cp_dkz.readout == "kacz"
    assert cp_dkz.wt_gemms == 0
    assert cp_dkz.zero_wt_params == cp_dkz.matrix_params
    assert cp_dkz.zero_wt_coverage == pytest.approx(1.0)

    # mHC4 (single-chunk and streaming): backprop, kacz, and derivative-free eki.
    model = mhcmodel()
    m_bp = baux.train.init(
        model,
        _polopt(mode="polar", pull="backprop", dtype="f32"),
        key=baux.key(11),
        steps=4,
        device="cpu",
    )
    cp_mbp = m_bp.credit_policy
    assert cp_mbp.pull == "backprop"
    assert cp_mbp.routed_moe == "backprop"
    assert cp_mbp.readout == "backprop"
    assert cp_mbp.mhc_site == "backprop"
    assert cp_mbp.wt_gemms > 0
    assert cp_mbp.zero_wt_coverage == pytest.approx(0.0)

    smodel = baux.train.Transformer(
        layers=2,
        width=16,
        q_heads=4,
        kv_heads=2,
        vocab=32,
        context=32,
        residual=baux.train.MhcResidual(),
        attention=baux.train.QuestAttn(block_size=16, top_k=1, chunk_rows=16),
        ffn=baux.train.SharedMoe(experts=4, top_k=2, width=8),
        readout=baux.train.FullSoftmax(),
    )
    m_kz = baux.train.init(
        smodel,
        _polopt(mode="polar", pull="kacz", dtype="f32"),
        key=baux.key(11),
        steps=4,
        device="cpu",
    )
    cp_mkz = m_kz.credit_policy
    assert cp_mkz.pull == "kacz"
    assert cp_mkz.qkv == "kacz"
    assert cp_mkz.out == "kacz"
    assert cp_mkz.shared == "kacz"
    assert cp_mkz.router == "kacz"
    assert cp_mkz.routed_moe == "kacz"
    assert cp_mkz.readout == "kacz"
    assert cp_mkz.swiglu == "stein"
    assert cp_mkz.mhc_site == "kacz+deriv"
    assert cp_mkz.wt_gemms == 0
    assert cp_mkz.zero_wt_params == cp_mkz.matrix_params
    assert cp_mkz.zero_wt_coverage == pytest.approx(1.0)
    # Streaming Kacz checkpoint roundtrip checks batched Kaczmarz and ro_kacz.
    blob = baux.train.dumps(m_kz)
    m_kz2 = baux.train.load(m_kz, blob)
    assert m_kz2.credit_policy == cp_mkz

    m_nat = baux.train.init(
        smodel,
        _polopt(
            mode="block_polar", pull="eki", dtype="f32", strip_width=4, kron_rank=4
        ),
        key=baux.key(11),
        steps=4,
        device="cpu",
    )
    cp_nat = m_nat.credit_policy
    assert cp_nat.pull == "eki"
    assert cp_nat.qkv == "eki"
    assert cp_nat.routed_moe == "eki"
    assert cp_nat.readout == "eki"
    assert cp_nat.attention == "eki"
    assert cp_nat.swiglu == "eki"
    assert cp_nat.norms == "eki"
    assert cp_nat.mhc_site == "eki"
    assert cp_nat.wt_gemms == 0
    assert cp_nat.deriv_kernels == 0
    assert cp_nat.zero_wt_coverage == pytest.approx(1.0)
    assert cp_nat.zero_deriv_coverage == pytest.approx(1.0)
