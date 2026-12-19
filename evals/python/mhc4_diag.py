"""M1-M4 structural diagnostics CLI on real mHC4 checkpoints and FineWeb text."""

from __future__ import annotations

import json
import time
from pathlib import Path

import click
import numpy as np
from diag.io import load_st, load_window
from diag.mhc import mhc_eval
from diag.probes import run_m1, run_m2
from diag.pullback import run_m3
from diag.spectral import run_m4, run_polar


def metal_parity(
    ckpt: Path, w_map: dict[str, np.ndarray], t0s: np.ndarray, l0s: np.ndarray
) -> float:
    """Evaluate checkpoint window 0 on live Metal BF16 for parity verification."""
    import baux.train as bt

    mdl = bt.Transformer(
        layers=5,
        width=512,
        q_heads=8,
        kv_heads=1,
        vocab=w_map["embedding_readout"].shape[0],
        context=32_768,
        residual=bt.MhcResidual(),
        attention=bt.LocalWindowAttn(block_size=64, top_k=8),
        ffn=bt.SharedMoe(experts=64, top_k=3, width=256),
        layer_order=(0, 1, 2, 1, 2, 3, 4),
        readout=bt.FullSoftmax(),
    )
    opt = bt.boep(
        mode="nystrom_left", pull="backprop", dtype="bf16", lr=0.0025, lr_embed=0.004
    )
    st = bt.load(
        bt.init(mdl, opt, seed=1125022939, seq_len=32_768, steps=128, device="metal"),
        ckpt,
    )
    return float(bt.loss(st, t0s, l0s))


def try_parity(
    ckpt: Path,
    w_map: dict[str, np.ndarray],
    t0s: np.ndarray,
    l0s: np.ndarray,
    nll0: float,
) -> float:
    """Run live Metal BF16 parity check when available and print NLL difference."""
    try:
        m_nll = metal_parity(ckpt, w_map, t0s, l0s)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"[diag] metal parity skipped: {exc}", flush=True)
        return float("nan")
    diff = abs(nll0 - m_nll)
    print(f"[diag] PARITY: numpy={nll0:.5f} vs metal={m_nll:.5f} (diff={diff:.5f})")
    return m_nll


def full_diag(
    ckpt: Path,
    meta: dict[str, str],
    w_map: dict[str, np.ndarray],
    corpus: Path,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Execute full M1-M4 structural diagnostics on windows 0, 1, and 2."""
    t0s, l0s = load_window(corpus, 0)
    t1s, l1s = load_window(corpus, 1)
    tev, lev = load_window(corpus, 2)
    nll0, rec0, aux0 = mhc_eval(w_map, t0s, l0s, need_bwd=True)
    nll1, rec1, _ = mhc_eval(w_map, t1s, l1s, need_bwd=True)
    return dict(
        checkpoint=str(ckpt),
        meta=meta,
        nll_win0_numpy=nll0,
        nll_win0_metal=try_parity(ckpt, w_map, t0s, l0s, nll0),
        nll_win1_numpy=nll1,
        m1=run_m1(rec0, rng),
        m2=run_m2(rec0, rec1, rng),
        m3=run_m3(w_map, rec0, aux0, rng),
        m4=run_m4(w_map, rec0, tev, lev),
    )


def run_diag(ckpt: Path, out: Path, corpus: Path, mode: str) -> None:
    """Load checkpoint, run requested diagnostic mode, and write JSON report."""
    t0 = time.time()
    meta, w_map = load_st(ckpt)
    print(f"[diag] loaded {ckpt.name}: {len(w_map)} tensors, meta={meta}", flush=True)
    rng = np.random.default_rng(20261215)
    if mode == "polar":
        t0s, l0s = load_window(corpus, 0)
        tev, lev = load_window(corpus, 2)
        _, rec0, _ = mhc_eval(w_map, t0s, l0s, need_bwd=True)
        payload: dict[str, object] = run_polar(w_map, rec0, tev, lev, rng)
    else:
        payload = full_diag(ckpt, meta, w_map, corpus, rng)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[diag] wrote {out} ({time.time() - t0:.1f}s)", flush=True)


cli = click.Command(
    "mhc4_diag",
    callback=run_diag,
    help="Run M1-M4 structural diagnostics on an mHC4 checkpoint.",
    params=[
        click.Option(
            ["--ckpt"], type=click.Path(exists=True, path_type=Path), required=True
        ),
        click.Option(["--out"], type=click.Path(path_type=Path), required=True),
        click.Option(
            ["--corpus"],
            type=click.Path(exists=True, path_type=Path),
            default=Path(".cache/baux/corpora/slowrun_gpt2_100m/validation.bauxptn"),
        ),
        click.Option(["--mode"], type=click.Choice(["full", "polar"]), default="full"),
    ],
)

if __name__ == "__main__":
    cli()
