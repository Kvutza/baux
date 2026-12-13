"""Shared synthetic token stream and tiny model specs for `baux.fbt` tests."""

from __future__ import annotations

import numpy as np
from baux import experimental as exp


def pattern(seq_len: int, vocab: int, period: int = 8) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(seq_len + 1, dtype=np.uint32)
    stream = ((idx % period) * 7 + 3) % vocab
    return stream[:-1].copy(), stream[1:].copy()


def densemodel() -> exp.Transformer:
    return exp.Transformer(
        layers=2, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )


def denseone() -> exp.Transformer:
    return exp.Transformer(
        layers=1, width=128, q_heads=2, kv_heads=1, ff_width=256, vocab=256
    )


def mhcmodel() -> exp.Mhc:
    return exp.Mhc(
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
