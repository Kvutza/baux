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
        importlib.util.find_spec("baux.baux_rust") is None,
        reason="baux_rust extension unavailable",
    ),
    pytest.mark.skipif(
        sys.platform != "darwin",
        reason="resident Metal 4 tests require macOS Apple Silicon",
    ),
]


def _freshpair(
    dense: exp.Transformer, mhc: exp.Mhc, opt: exp.Optimizer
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
    dense: exp.Transformer, mhc: exp.Mhc, opt: exp.Optimizer, root: Path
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
    opt = exp.boep(mode="rmt-polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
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
        "strip-polar",
        "poly-polar",
        "rmt-polar",
        "rel-faml",
        "newton-polar",
        "kron-polar",
        "mnd-polar",
        "mnd-diag",
        "kron-diag",
        "polya",
    ],
)
def test_modesresume(mode: Any) -> None:
    """Every optimizer mode round-trips its full state bit-identically."""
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


def test_denseresume() -> None:
    """Dense checkpoint resume: full state (spike bases included) round-trips."""
    dense = denseone()
    opt = exp.boep(mode="kron-polar", lr=0.02, lr_embed=0.05, ridge=0.01, decay=0.0)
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
