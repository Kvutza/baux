"""Pure public `baux.train` Python API runner for Modal H100/H200/B200 training."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_MAGIC = b"BAUXPTN1"
_HEADER = 24
_VAL_SEED = 0x5641_4C5F_5345_4544
# Minimum fixed held-out evaluation budget: effects of interest are ~0.01 nats,
# which a single 4K window cannot resolve.
_VAL_TOKENS = 1_048_576

_OPT_FIELDS: tuple[tuple[str, type, Any], ...] = (
    ("mode", str, "poly-polar"),
    ("lr", float, 0.0025),
    ("lr_embed", float, 0.004),
    ("ridge", float, 0.05),
    ("decay", float, 0.01),
    ("momentum", float, 0.95),
    ("pull", str, "backprop"),
    ("dtype", str, "bf16"),
    ("kron_rank", int, 0),
    ("strip_width", int, 0),
    ("polar_steps", int, 5),
    ("tied_cap", float, 0.0),
    ("ada_ns", bool, False),
    ("kacz_iters", int, 0),
    ("kacz_vel", float, 0.0),
    ("metric_gs", bool, False),
    ("secant", float, 0.0),
)

_MHC_FIELDS: tuple[tuple[str, str, int], ...] = (
    ("layers", "layers", 5),
    ("width", "d_model", 512),
    ("heads", "q_heads", 8),
    ("kv_heads", "kv_heads", 1),
    ("head_dim", "head_dim", 64),
    ("ff", "ffn_width", 256),
    ("experts", "experts", 64),
    ("top_k", "top_k", 3),
    ("shortlist_k", "shortlist_k", 8),
)


@dataclass(frozen=True)
class _RunCtx:
    bt: Any
    run: Any
    train_arr: np.ndarray
    val0: tuple[np.ndarray, np.ndarray]
    seq: int
    rounds: int
    chk: int
    save_int: int
    save_path: str | None
    keep: int
    skip: int
    prof_step: int
    bpt: float
    on_save: Callable[[], None] | None


def _openptn(path: Path) -> tuple[np.ndarray, int]:
    raw_hdr = path.read_bytes()[:_HEADER]
    if len(raw_hdr) < _HEADER or raw_hdr[:8] != _MAGIC:
        raise ValueError(f"invalid BAUXPTN1 header in {path}")
    vocab, ctx, seqs, _flags = struct.unpack("<IIII", raw_hdr[8:_HEADER])
    elems = int(ctx) * int(seqs)
    size = path.stat().st_size
    if size == _HEADER + elems * 4:
        dtype = "<u4"
    elif size == _HEADER + elems * 2:
        dtype = "<u2"
    else:
        raise ValueError(
            f"unexpected BAUXPTN1 size {size} for {elems} tokens in {path}"
        )
    arr = np.memmap(path, dtype=dtype, mode="r", offset=_HEADER, shape=(elems,))
    return arr, int(vocab)


def _readbpt(corpus_dir: Path, raw_vocab: int) -> float:
    man = corpus_dir / "manifest.json"
    if man.is_file():
        doc = json.loads(man.read_text(encoding="utf-8"))
        for cand in (
            doc.get("recipe", {}).get("bytes_per_token"),
            doc.get("bytes_per_token"),
        ):
            if isinstance(cand, (int, float)) and math.isfinite(cand) and cand > 0:
                return float(cand)
    return 4.440_516_257_215_304 if raw_vocab == 50_257 else 4.30


def _winbatch(arr: np.ndarray, seq: int, idx: int) -> tuple[np.ndarray, np.ndarray]:
    span = len(arr) - seq - 1
    off = (idx * seq) % span if span > 0 else 0
    toks = np.ascontiguousarray(arr[off : off + seq], dtype=np.uint32)
    lbls = np.ascontiguousarray(arr[off + 1 : off + seq + 1], dtype=np.uint32)
    return toks, lbls


def _tobpb(nll: float, bpt: float) -> float:
    return nll / (math.log(2.0) * max(bpt, 1e-6))


def _makesched(bt: Any, name: str) -> Any:
    if name == "cosine":
        return bt.cosine_decay()
    if name == "wsqd":
        return bt.sqrt_decay()
    return bt.warmup_decay()


def _makeopt(bt: Any, cfg: dict[str, Any]) -> Any:
    sched = _makesched(bt, str(cfg.get("schedule", "wsd")))
    kw = {k: cast(cfg.get(k, d)) for k, cast, d in _OPT_FIELDS}
    if kw["mode"] == "polar" and kw["pull"] in ("backprop", "expect"):
        muon_keys = (
            "lr",
            "lr_embed",
            "decay",
            "momentum",
            "dtype",
            "polar_steps",
            "tied_cap",
            "ada_ns",
        )
        return bt.muon(**{k: kw[k] for k in muon_keys}, schedule=sched)
    kw["kacz_rows"] = max(int(cfg.get("kacz_rows") or 16), 1)
    return bt.boep(**kw, schedule=sched)


def _makemodel(bt: Any, cfg: dict[str, Any], raw_vocab: int, seq: int) -> Any:
    vocab = ((raw_vocab + 127) // 128) * 128
    if str(cfg.get("arch", "mhc4")) == "dense":
        width = int(cfg.get("width") or 512)
        return bt.Transformer(
            layers=int(cfg.get("layers") or 4),
            width=width,
            q_heads=int(cfg.get("heads") or max(width // 64, 1)),
            kv_heads=int(cfg.get("kv_heads") or 1),
            ffn=bt.SwiGlu(width=int(cfg.get("ff") or width)),
            vocab=vocab,
        )
    kw = {
        dst: int(cfg[src]) if cfg.get(src) is not None else default
        for src, dst, default in _MHC_FIELDS
    }
    chunk = cfg.get("chunk_rows")
    chunk_rows = (
        int(chunk)
        if chunk is not None
        else (32_768 if seq > 65_536 and seq % 32_768 == 0 else seq)
    )
    layers = kw["layers"]
    attn = (
        bt.QuestAttn(chunk_rows=chunk_rows)
        if chunk_rows < seq
        else bt.LocalWindowAttn(chunk_rows=chunk_rows)
    )
    readout = (
        bt.SampledSoftmax(negatives=kw["shortlist_k"])
        if kw["shortlist_k"] > 0
        else bt.FullSoftmax()
    )
    return bt.Transformer(
        layers=layers,
        width=kw["d_model"],
        q_heads=kw["q_heads"],
        kv_heads=kw["kv_heads"],
        vocab=vocab,
        context=seq,
        residual=bt.MhcResidual(),
        attention=attn,
        ffn=bt.SharedMoe(
            experts=kw["experts"],
            top_k=kw["top_k"],
            width=kw["ffn_width"],
        ),
        layer_order=(0, 1, 2, 1, 2, 3, 4) if layers == 5 else None,
        readout=readout,
    )


def _batches(
    arr: np.ndarray, seq: int, start: int, end: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for idx in range(start, end):
        yield _winbatch(arr, seq, idx)


def _valcount(val_len: int, seq: int) -> int:
    """Fixed held-out window count covering at least `_VAL_TOKENS` tokens."""
    span = max(val_len - seq - 1, 0)
    fit = max(1, span // max(seq, 1))
    want = max(4, math.ceil(_VAL_TOKENS / max(seq, 1)))
    return min(want, fit)


def _valscore(
    bt: Any,
    state: Any,
    val_wins: list[tuple[np.ndarray, np.ndarray]],
    shuf_tok: np.ndarray,
    bpt: float,
    arch: str,
) -> dict[str, float]:
    losses = [bt.loss(state, t, lbl) for t, lbl in val_wins]
    mean = sum(losses) / len(losses)
    val0 = losses[0]
    v_tok, v_lbl = val_wins[0]
    final_shuf = bt.loss(state, shuf_tok, v_lbl)
    attn_nll = bt.loss(state, v_tok, v_lbl, zero="attention_output")
    out = {
        "final_val": mean,
        "final_val0": val0,
        "final_bpb": _tobpb(mean, bpt),
        "final_four": sum(losses[:4]) / min(len(losses), 4),
        "final_shuf": final_shuf,
        "ctx_gain": final_shuf - val0,
        "attn_ko": attn_nll - val0,
        "val_windows": float(len(losses)),
        "val_tokens": float(len(losses) * int(v_tok.size)),
    }
    if arch == "mhc4":
        moe_nll = bt.loss(state, v_tok, v_lbl, zero="expert_down")
        out["moe_ko"] = moe_nll - val0
    return out


def _logchk(rc: _RunCtx, state: Any, last: Any) -> None:
    vl = rc.bt.loss(state, rc.val0[0], rc.val0[1])
    tok_s = (rc.seq * 1.0e3 / last.step_wall_ms) if last.step_wall_ms > 0.0 else 0.0
    rc.run.log(
        {
            "train/loss": last.loss,
            "train/lr_scale": last.lr_scale,
            "train/tokens": float(int(state.step) * rc.seq),
            "val/loss": vl,
            "val/bpb": _tobpb(vl, rc.bpt),
            "perf/step_ms": last.step_wall_ms,
            "perf/tok_s": tok_s,
            "opt/backoffs": float(last.backoffs),
        },
        step=int(state.step),
    )


def _stepwin(rc: _RunCtx, state: Any, cur: int, nxt: int) -> tuple[Any, list[Any]]:
    trace: list[Any] = []
    if cur < rc.prof_step <= nxt:
        if cur < rc.prof_step - 1:
            state, pre = rc.bt.scan(
                state,
                _batches(rc.train_arr, rc.seq, cur, rc.prof_step - 1),
                prefetch=True,
            )
            trace.extend(pre)
        ptok, plbl = _winbatch(rc.train_arr, rc.seq, rc.prof_step - 1)
        state, met, prof = rc.bt.profile(state, ptok, plbl)
        rc.run.log_profile(prof, step=int(state.step))
        trace.append(met)
        if rc.prof_step < nxt:
            state, post = rc.bt.scan(
                state, _batches(rc.train_arr, rc.seq, rc.prof_step, nxt), prefetch=True
            )
            trace.extend(post)
        return state, trace
    state, chunk = rc.bt.scan(
        state, _batches(rc.train_arr, rc.seq, cur, nxt), prefetch=True
    )
    return state, list(chunk)


def _runloop(rc: _RunCtx, state: Any) -> tuple[Any, float, float]:
    t0 = time.monotonic()
    sum_ms, timed = 0.0, 0
    cur = int(state.step)
    while cur < rc.rounds:
        nxt = min(((cur // rc.chk) + 1) * rc.chk, rc.rounds)
        if rc.save_path and rc.save_int > 0:
            nxt = min(nxt, ((cur // rc.save_int) + 1) * rc.save_int)
        state, trace = _stepwin(rc, state, cur, nxt)
        for met in trace:
            if met.step > rc.skip and met.step != rc.prof_step:
                sum_ms += met.step_wall_ms
                timed += 1
        cur = int(state.step)
        if cur % rc.chk == 0 or cur == rc.rounds:
            _logchk(rc, state, trace[-1])
        if rc.save_path and (
            (rc.save_int > 0 and cur % rc.save_int == 0) or cur == rc.rounds
        ):
            rc.bt.save(state, rc.save_path, keep=rc.keep)
            rc.run.flush()
            if rc.on_save is not None:
                rc.on_save()
    elapsed = time.monotonic() - t0
    return state, (sum_ms / timed if timed > 0 else 0.0), elapsed


def _initstate(baux: Any, bt: Any, cfg: dict[str, Any], raw_vocab: int) -> Any:
    seq = int(cfg.get("seq_len", cfg["tokens"]))
    rounds = int(cfg["rounds"])
    seed_raw = cfg.get("seed")
    root_seed = (
        int(seed_raw)
        if seed_raw is not None
        else int.from_bytes(os.urandom(8), "little")
    )
    k_init, _ = baux.key(root_seed).split()
    model = _makemodel(bt, cfg, raw_vocab, seq)
    opt = _makeopt(bt, cfg)
    state = bt.init(
        model,
        opt,
        key=k_init,
        seq_len=seq,
        steps=max(rounds, 1),
        device=str(cfg.get("device", "cuda")),
        manifest=(cfg.get("manifest_path") or None),
    )
    if load_path := cfg.get("load_path"):
        state = bt.load(state, load_path)
    return state


def _buildctx(
    bt: Any,
    run: Any,
    train_arr: np.ndarray,
    val0: tuple[np.ndarray, np.ndarray],
    cfg: dict[str, Any],
    bpt: float,
    *,
    on_save: Callable[[], None] | None,
) -> _RunCtx:
    rounds = int(cfg["rounds"])
    skip = int(cfg.get("skip_batches", cfg.get("cold", 2)))
    want_prof = cfg.get("profile", True) is not False and rounds > 0
    prof_step = min(max(skip + 1, 1), rounds) if want_prof else 0
    return _RunCtx(
        bt=bt,
        run=run,
        train_arr=train_arr,
        val0=val0,
        seq=int(cfg.get("seq_len", cfg["tokens"])),
        rounds=rounds,
        chk=max(int(cfg.get("check_interval", cfg.get("val_interval", 64))), 1),
        save_int=int(cfg.get("save_interval", 512)),
        save_path=cfg.get("save_path"),
        keep=int(cfg.get("keep_checkpoints", 2)),
        skip=skip,
        prof_step=prof_step,
        bpt=bpt,
        on_save=on_save,
    )


def _finishrun(
    rc: _RunCtx,
    state: Any,
    val_wins: list[tuple[np.ndarray, np.ndarray]],
    shuf_tok: np.ndarray,
    arch: str,
    *,
    init_val: float,
    avg_ms: float,
    elapsed: float,
) -> dict[str, float]:
    out = _valscore(rc.bt, state, val_wins, shuf_tok, rc.bpt, arch)
    out.update(initial_val=init_val, avg_step_wall_ms=avg_ms, elapsed_secs=elapsed)
    final_log = {
        "val/loss": out["final_val"],
        "val/bpb": out["final_bpb"],
        "val/ctx_gain": out["ctx_gain"],
        "opt/attn_ko": out["attn_ko"],
        "perf/avg_step_ms": avg_ms,
    }
    if "moe_ko" in out:
        final_log["opt/moe_ko"] = out["moe_ko"]
    rc.run.log(final_log, step=int(state.step))
    return out


def _openval(
    corpus_dir: Path, seq: int
) -> tuple[np.ndarray, int, list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    train_arr, raw_vocab = _openptn(corpus_dir / "train.bauxptn")
    val_path = corpus_dir / "validation.bauxptn"
    val_arr, _ = _openptn(
        val_path if val_path.is_file() else corpus_dir / "train.bauxptn"
    )
    val_wins = [_winbatch(val_arr, seq, w) for w in range(_valcount(len(val_arr), seq))]
    shuf_tok = val_wins[0][0].copy()
    np.random.default_rng(_VAL_SEED).shuffle(shuf_tok)
    return train_arr, raw_vocab, val_wins, shuf_tok


def run_pytrain(
    pkg_dir: Path,
    corpus_dir: Path,
    cfg: dict[str, Any],
    on_save: Callable[[], None] | None = None,
    run_dir: Path | None = None,
) -> dict[str, float]:
    """Train strictly through the public `baux` / `baux.train` Python API."""
    if str(pkg_dir) not in sys.path:
        sys.path.insert(0, str(pkg_dir))
    import baux
    from baux import train as bt

    seq = int(cfg.get("seq_len", cfg["tokens"]))
    train_arr, raw_vocab, val_wins, shuf_tok = _openval(corpus_dir, seq)
    bpt = _readbpt(corpus_dir, raw_vocab)
    state = _initstate(baux, bt, cfg, raw_vocab)
    init_val = bt.loss(state, val_wins[0][0], val_wins[0][1])
    if not math.isfinite(init_val):
        raise RuntimeError(f"preflight initial_val non-finite: {init_val}")
    r_name = run_dir.name if run_dir is not None else str(cfg.get("run_id", "local"))
    r_root = run_dir.parent if run_dir is not None else Path(".cache/baux/runs")
    with bt.open_run(
        r_name, cfg, root=r_root, backends=cfg.get("track", "auto")
    ) as run:
        run.log({"val/loss": init_val, "val/bpb": _tobpb(init_val, bpt)}, step=0)
        rc = _buildctx(bt, run, train_arr, val_wins[0], cfg, bpt, on_save=on_save)
        state, avg_ms, elapsed = _runloop(rc, state)
        return _finishrun(
            rc,
            state,
            val_wins,
            shuf_tok,
            str(cfg.get("arch", "mhc4")),
            init_val=init_val,
            avg_ms=avg_ms,
            elapsed=elapsed,
        )
