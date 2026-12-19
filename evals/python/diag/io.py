"""Corpus/checkpoint IO and primitive mHC4 math ops."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import numpy as np

RMS_EPS = 1.0e-5


def load_window(
    path: Path, seq_idx: int = 0, window: int = 32_768
) -> tuple[np.ndarray, np.ndarray]:
    """Load one `(tokens, labels)` window from a `BAUXPTN1` corpus file."""
    with path.open("rb") as f:
        hdr = f.read(24)
        if hdr[:8] != b"BAUXPTN1":
            raise ValueError(f"unexpected magic {hdr[:8]!r}")
        _vocab, seq_len, n_seq, _flags = struct.unpack("<4I", hdr[8:24])
        f.seek(0, os.SEEK_END)
        total = n_seq * seq_len
        elem_bytes = (f.tell() - 24) // total
        dtype = np.uint16 if elem_bytes == 2 else np.uint32
        start = seq_idx * window
        if start + window + 1 > total:
            raise ValueError(
                f"window {seq_idx} ({window} tokens) exceeds corpus length {total}"
            )
        f.seek(24 + start * elem_bytes)
        raw = np.frombuffer(f.read((window + 1) * elem_bytes), dtype=dtype).astype(
            np.uint32
        )
    return raw[:window], raw[1 : window + 1]


def load_st(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Read an F32 SafeTensors checkpoint without external dependencies."""
    raw = path.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    meta = header.pop("__metadata__", {})
    base = 8 + hlen
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        s, e = info["data_offsets"]
        arr = np.frombuffer(raw[base + s : base + e], dtype=np.float32)
        tensors[name] = arr.reshape(tuple(info["shape"])).copy()
    return meta, tensors


def sig_fn(x: np.ndarray) -> np.ndarray:
    """Compute numerically clipped logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def silu_fn(x: np.ndarray) -> np.ndarray:
    """Compute SiLU activation `x * sigmoid(x)`."""
    return x * sig_fn(x)


def silu_grad(x: np.ndarray) -> np.ndarray:
    """Compute exact derivative of SiLU."""
    s = sig_fn(x)
    return s * (1.0 + x * (1.0 - s))


def rms_fwd(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply RMSNorm forward pass and return `(y, rstd)`."""
    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)
    return (x * rstd) * w, rstd


def rms_bwd(
    x: np.ndarray, w: np.ndarray, rstd: np.ndarray, dy: np.ndarray
) -> np.ndarray:
    """Compute RMSNorm input gradient."""
    dyw = dy * w
    dot = np.mean(dyw * x, axis=-1, keepdims=True)
    return rstd * (dyw - x * (dot * (rstd * rstd)))


def yarn_rope(
    seq: int, hd: int, base: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute RoPE cosine and sine tables."""
    pos = np.arange(seq, dtype=np.float64)[:, None]
    pair = (np.arange(hd, dtype=np.float64) // 2)[None, :]
    ang = pos * np.exp((-2.0 * pair / float(hd)) * math.log(base))
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rot_apply(
    x: np.ndarray, rcos: np.ndarray, rsin: np.ndarray, inv: bool = False
) -> np.ndarray:
    """Apply forward or inverse rotary embedding to paired channels."""
    xe, xo = x[..., 0::2], x[..., 1::2]
    c, s = rcos[..., 0::2], (-rsin[..., 0::2] if inv else rsin[..., 0::2])
    out = np.empty_like(x)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xo * c + xe * s
    return out


def pisa_blocks(seq: int, bs: int = 64, sel_k: int = 8) -> list[list[int]]:
    """Build causal PISA block-sparse key-block index lists."""
    qb_n = (seq + bs - 1) // bs
    sel_k = min(sel_k, qb_n)
    out: list[list[int]] = []
    for qb in range(qb_n):
        chosen = [qb]
        if qb > 0 and len(chosen) < sel_k:
            chosen.append(0)
        b = qb
        while b > 0 and len(chosen) < sel_k:
            b -= 1
            if b not in chosen:
                chosen.append(b)
        chosen.sort()
        out.append(chosen)
    return out
