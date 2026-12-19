"""Shared synthetic token stream and tiny model specs for `baux.fbt` tests."""

from __future__ import annotations

import numpy as np
from baux import train as bt


def pattern(seq_len: int, vocab: int, period: int = 8) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(seq_len + 1, dtype=np.uint32)
    stream = ((idx % period) * 7 + 3) % vocab
    return stream[:-1].copy(), stream[1:].copy()


def densemodel() -> bt.Transformer:
    return bt.Transformer(
        layers=2,
        width=128,
        q_heads=2,
        kv_heads=1,
        ffn=bt.SwiGlu(width=256),
        vocab=256,
    )


def denseone() -> bt.Transformer:
    return bt.Transformer(
        layers=1,
        width=128,
        q_heads=2,
        kv_heads=1,
        ffn=bt.SwiGlu(width=256),
        vocab=256,
    )


def mhcmodel() -> bt.Transformer:
    return bt.Transformer(
        layers=2,
        width=64,
        q_heads=4,
        kv_heads=2,
        vocab=256,
        context=64,
        residual=bt.MhcResidual(),
        attention=bt.LocalWindowAttn(),
        ffn=bt.SharedMoe(experts=4, top_k=2, width=64),
        readout=bt.SampledSoftmax(negatives=8),
    )
