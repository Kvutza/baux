"""Live Metal 4 checkpoint resume, rollback, tamper, and retention tests."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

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


def _freshpair(
    dense: exp.Transformer, mhc: exp.Transformer, opt: exp.Optimizer
) -> dict[str, exp.State]:
    text = exp.init(dense, opt, key=baux.key(5), seq_len=64, steps=8, device="metal")
    mhcs = exp.init(mhc, opt, key=baux.key(6), steps=8, device="metal")
    return {"text": text, "mhc": mhcs}


def _steppair(
    states: dict[str, exp.State], toks: np.ndarray, lbls: np.ndarray
) -> dict[str, exp.State]:
    text, _ = exp.step(states["text"], toks, lbls)
    mhcs, _ = exp.step(states["mhc"], toks, lbls)
    return {"text": text, "mhc": mhcs}


def _pairdigest(states: dict[str, exp.State]) -> tuple[str, str]:
    return exp.digest(states["text"]), exp.digest(states["mhc"])


def _tamperreject(
    dense: exp.Transformer, mhc: exp.Transformer, opt: exp.Optimizer, root: Path
) -> None:
    manifest_path = root / "1" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["components"][0]["tensors"][0]["name"] = "tampered"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest inventory mismatch"):
        exp.load_all(_freshpair(dense, mhc, opt), root, step=1)


def test_resume() -> None:
    """A checkpoint taken mid-training must reproduce the next step exactly.

    Two identical fresh states: step one, dump it, load the dump into the
    second, then step both on the same batch with no overrides. The
    loaded state must reproduce the live one as a value (same step
    counter, same weights after the next step); a weights-only
    checkpoint (fresh momentum / RMT basis / step seed) diverges.
    """
    model = mhcmodel()
    opt = exp.boep(mode="spiked_polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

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


@pytest.mark.parametrize(
    "mode",
    [
        "polar",
        "hadamard_polar",
        "block_polar",
        "spiked_polar",
        "secant_spiked",
        "nystrom_left",
        "nystrom_polar",
        "equil_polar",
        "equil_diag",
        "col_scale",
    ],
)
def test_modesresume(mode: Any) -> None:
    """Every mHC4-supported optimizer mode round-trips bit-identically."""
    model = mhcmodel()
    opt = exp.boep(mode=mode, lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

    live = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
    fresh = exp.init(model, opt, key=baux.key(5), steps=8, device="metal")
    live, _ = exp.step(live, toks, lbls)
    blob = exp.dumps(live)

    resumed = exp.load(fresh, blob)
    assert resumed.step == live.step
    assert exp.dumps(resumed) == blob

    live, mlive = exp.step(live, toks, lbls)
    resumed, mresumed = exp.step(resumed, toks, lbls)
    assert exp.digest(resumed) == exp.digest(live)
    assert mresumed.loss == mlive.loss


def test_krondiagresume() -> None:
    """kron-diag is rejected on MoE and round-trips bit-identically on dense."""
    opt = exp.boep(mode="nystrom_diag", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    with pytest.raises(ValueError, match="unsupported for MoE"):
        exp.init(mhcmodel(), opt, key=baux.key(5), steps=8, device="metal")
    dense = denseone()
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    live = exp.init(dense, opt, key=baux.key(5), seq_len=64, steps=8, device="metal")
    fresh = exp.init(dense, opt, key=baux.key(5), seq_len=64, steps=8, device="metal")
    live, _ = exp.step(live, toks, lbls)
    blob = exp.dumps(live)
    resumed = exp.load(fresh, blob)
    assert resumed.step == live.step
    assert exp.dumps(resumed) == blob


def test_denseresume() -> None:
    """Dense checkpoint resume: full state (spike bases included) round-trips."""
    dense = denseone()
    opt = exp.boep(mode="nystrom_polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)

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


def test_ckptstore(tmp_path: Path) -> None:
    """Composite checkpoint store: step folders, latest, rollback, retention."""
    dense, mhc = denseone(), mhcmodel()
    opt = exp.boep(mode="polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
    toks, lbls = pattern(seq_len=64, vocab=256, period=8)
    root = tmp_path / "ckpts"

    states = _steppair(_freshpair(dense, mhc, opt), toks, lbls)
    exp.save_all(states, root)
    first = _pairdigest(states)
    assert exp.checkpoints(root) == [1]

    states = _steppair(states, toks, lbls)
    exp.save_all(states, root)
    assert exp.latest_step(root) == 2

    loaded = exp.load_all(_freshpair(dense, mhc, opt), root)
    assert loaded["text"].step == 2
    assert _pairdigest(loaded) == _pairdigest(states)

    assert exp.rollback(root, 1) == [2]
    assert exp.latest_step(root) == 1
    loaded = exp.load_all(_freshpair(dense, mhc, opt), root)
    assert _pairdigest(loaded) == first

    _tamperreject(dense, mhc, opt, root)

    advanced = _steppair(loaded, toks, lbls)
    exp.save_all(advanced, root, keep=1)
    assert exp.checkpoints(root) == [2]


def _stripexec(blob: bytes) -> bytes:
    hlen = int.from_bytes(blob[:8], "little")
    hdr = json.loads(blob[8 : 8 + hlen])
    hdr["__metadata__"].pop("exec_step", None)
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    return len(new_hdr).to_bytes(8, "little") + new_hdr + blob[8 + hlen :]


@pytest.mark.parametrize("credit", ["backprop", "kacz", "eki"])
@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_creditresume(credit: Any, device: Any) -> None:
    """Every credit mode reproduces full post-step state across resume."""
    from baux import train as bt

    configs = [(4, 4)] if credit == "eki" else [(4, 4), (8, 4)]
    for ctx, cr in configs:
        attn = (
            bt.QuestAttn(block_size=4, top_k=1, chunk_rows=cr)
            if cr < ctx
            else bt.LocalWindowAttn(block_size=4, top_k=1, chunk_rows=cr)
        )
        model = bt.Transformer(
            layers=1,
            width=16,
            q_heads=4,
            kv_heads=2,
            vocab=8,
            context=ctx,
            residual=bt.MhcResidual(),
            attention=attn,
            ffn=bt.SharedMoe(experts=2, top_k=1, width=16),
            readout=bt.FullSoftmax(),
        )
        opt = bt.boep(
            mode="block_polar",
            pull=credit,
            dtype="f32",
            kacz_rows=2,
            kacz_iters=1,
            lr=2.0e-4,
            lr_embed=2.0e-4,
            decay=0.0,
            recipe="fuse",
        )
        toks = np.arange(ctx, dtype=np.uint32) % 8
        lbls = (toks + 1) % 8
        cfg = bt.CompileConfig(dtype="f32", recipe="fuse")
        s0 = bt.init(
            model, opt, cfg, key=baux.key(81357), seq_len=ctx, steps=3, device=device
        )
        s1, _ = bt.step(s0, toks, lbls, lr_scale=1.0)
        blob = bt.dumps(s1)
        f1 = bt.init(
            model, opt, cfg, key=baux.key(81357), seq_len=ctx, steps=3, device=device
        )
        r1 = bt.load(f1, blob)
        c2, mc = bt.step(s1, toks, lbls, lr_scale=1.0)
        r2, mr = bt.step(r1, toks, lbls, lr_scale=1.0)
        assert mc.loss == mr.loss and bt.dumps(c2) == bt.dumps(r2)
        f_old = bt.init(
            model, opt, cfg, key=baux.key(81357), seq_len=ctx, steps=3, device=device
        )
        r_old = bt.load(f_old, _stripexec(blob))
        ro2, _ = bt.step(r_old, toks, lbls, lr_scale=1.0)
        assert bt.dumps(c2) == bt.dumps(ro2)
