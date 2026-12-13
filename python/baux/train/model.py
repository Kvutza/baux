"""Declarative pure-value neural model specifications (`Transformer`, `Mhc`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

_LayoutEntry = tuple[str, int, tuple[int, ...]]


class _FbtModel(Protocol):
    @property
    def context(self) -> int: ...


@dataclass(frozen=True)
class Transformer:
    """Declarative Pre-LN SwiGLU RoPE Transformer architecture."""

    layers: int = 4
    width: int = 256
    q_heads: int = 4
    kv_heads: int = 2
    ff_width: int = 512
    vocab: int = 2048

    def __post_init__(self) -> None:
        for name in ("layers", "width", "q_heads", "kv_heads", "ff_width", "vocab"):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(
                    f"Transformer.{name} must be a positive int, got {val!r}"
                )
        if self.q_heads * 64 != self.width:
            expected = self.q_heads * 64
            raise ValueError(
                f"Transformer.width={self.width} must equal q_heads * 64 ({expected})"
            )
        if self.q_heads % self.kv_heads != 0:
            raise ValueError(
                f"Transformer.q_heads={self.q_heads} must be divisible by "
                f"kv_heads={self.kv_heads}"
            )

    @property
    def qkv_width(self) -> int:
        """Combined QKV projection output width."""
        return (self.q_heads + 2 * self.kv_heads) * 64

    @property
    def layout(self) -> tuple[_LayoutEntry, ...]:
        """Canonical `(name, offset, shape)` parameter layout."""
        d = self.width
        qkv_w = self.qkv_width
        ff = self.ff_width
        cursor = 0
        entries: list[_LayoutEntry] = []

        def add(name: str, shape: tuple[int, ...]) -> None:
            nonlocal cursor
            entries.append((name, cursor, shape))
            size = 1
            for dim in shape:
                size *= dim
            cursor += size

        add("embedding_readout", (self.vocab, d))
        for layer in range(self.layers):
            add(f"l{layer}.att_norm", (d,))
            add(f"l{layer}.qkv", (d, qkv_w))
            add(f"l{layer}.out", (d, d))
            add(f"l{layer}.ffn_norm", (d,))
            add(f"l{layer}.gate_up", (d, ff * 2))
            add(f"l{layer}.down", (ff, d))
        add("final_norm", (d,))
        return tuple(entries)

    @property
    def param_count(self) -> int:
        """Total parameter count."""
        _, off, shape = self.layout[-1]
        tail = 1
        for dim in shape:
            tail *= dim
        return off + tail


@dataclass(frozen=True)
class Mhc:
    """Declarative `mHC4` + `PISA` block-sparse attention + routed SwiGLU MoE."""

    layers: int = 5
    d_model: int = 512
    q_heads: int = 8
    kv_heads: int = 1
    head_dim: int = 64
    ffn_width: int = 256
    experts: int = 64
    top_k: int = 3
    vocab: int = 262_144
    context: int = 4096
    shortlist_k: int = 8
    chunk_rows: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "layers",
            "d_model",
            "q_heads",
            "kv_heads",
            "head_dim",
            "ffn_width",
            "experts",
            "top_k",
            "vocab",
            "context",
        ):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(f"Mhc.{name} must be a positive int, got {val!r}")
        if self.chunk_rows is not None and (
            type(self.chunk_rows) is not int or self.chunk_rows <= 0
        ):
            raise ValueError(
                f"Mhc.chunk_rows must be a positive int, got {self.chunk_rows!r}"
            )
        if type(self.shortlist_k) is not int or self.shortlist_k < 0:
            raise ValueError(
                f"Mhc.shortlist_k must be a non-negative int, got {self.shortlist_k!r}"
            )
        if self.q_heads * self.head_dim != self.d_model:
            expected = self.q_heads * self.head_dim
            raise ValueError(
                f"Mhc.d_model={self.d_model} must equal q_heads * head_dim ({expected})"
            )
        if self.q_heads % self.kv_heads != 0:
            raise ValueError(
                f"Mhc.q_heads={self.q_heads} must be divisible by "
                f"kv_heads={self.kv_heads}"
            )
        if self.top_k > self.experts:
            raise ValueError(
                f"Mhc.top_k={self.top_k} must be <= experts={self.experts}"
            )


Model = Transformer | Mhc | _FbtModel
