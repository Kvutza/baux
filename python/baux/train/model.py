"""Composable pure-value Transformer architecture specifications.

mHC (`[XWC+25]`) is a residual-stream topology, not a whole model. Attention,
FFN, recurrence, and readout are independent typed choices. Unsupported
combinations are rejected at `baux.train.init`; no algorithm is substituted.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

_LayoutEntry = tuple[str, int, tuple[int, ...]]


def _positive(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


@dataclass(frozen=True)
class Residual:
    """Standard one-stream Pre-LN residual connections."""


@dataclass(frozen=True)
class MhcResidual:
    """Manifold-constrained hyper-connections (`[XWC+25]`).

    BAUX uses simplex-normalized `H_pre`, a learnable identity blend, and eight
    Sinkhorn iterations by default. This choice affects only the residual stream.
    """

    streams: int = 4
    sinkhorn_iters: int = 8

    def __post_init__(self) -> None:
        _positive("MhcResidual.streams", self.streams)
        _positive("MhcResidual.sinkhorn_iters", self.sinkhorn_iters)


@dataclass(frozen=True)
class CausalAttn:
    """Dense causal FlashAttention."""


def _nonneg(name: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


@dataclass(frozen=True)
class LocalWindow:
    """Static attention-sink block plus trailing causal blocks."""


@dataclass(frozen=True)
class Quest:
    """Visit-0 Quest min-max superblock routing (`[TZZ+24]`)."""


@dataclass(frozen=True)
class Pisa:
    """Binary-pyramid grouped-head LogSumExp PISA routing (`[TQP+26]`)."""


@dataclass(frozen=True)
class Dosa:
    """Certified lossless multi-head ReLU sparse indexing (`[MF26]`).

    `budget` bounds screened heads (`0` selects the default) and
    `capacity` bounds survivors per row (`0` means unlimited, with
    exhaustive fallback past the cap). The `baux.train` training path
    rejects this indexer because `bomhc` has no learned DSA projection
    weights; use the callable `baux.train.dosa_topk` directly.
    """

    budget: int = 0
    capacity: int = 0

    def __post_init__(self) -> None:
        _nonneg("Dosa.budget", self.budget)
        _nonneg("Dosa.capacity", self.capacity)


Dsa = Dosa

Indexer = LocalWindow | Quest | Pisa | Dosa


@dataclass(frozen=True)
class SparseAttn:
    """Block-sparse attention execution with an orthogonal indexer policy."""

    indexer: Indexer = LocalWindow()
    block_size: int = 64
    top_k: int = 8
    chunk_rows: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.indexer, (LocalWindow, Quest, Pisa, Dosa)):
            raise ValueError(
                f"SparseAttn.indexer must be LocalWindow, Quest, Pisa, or Dosa, "
                f"got {type(self.indexer)!r}"
            )
        _positive("SparseAttn.block_size", self.block_size)
        _positive("SparseAttn.top_k", self.top_k)
        if self.chunk_rows is not None:
            _positive("SparseAttn.chunk_rows", self.chunk_rows)


class LocalWindowAttn(SparseAttn):
    """Ergonomic constructor for `SparseAttn(indexer=LocalWindow())`."""

    def __init__(
        self,
        block_size: int = 64,
        top_k: int = 8,
        chunk_rows: int | None = None,
    ) -> None:
        super().__init__(
            indexer=LocalWindow(),
            block_size=block_size,
            top_k=top_k,
            chunk_rows=chunk_rows,
        )


class QuestAttn(SparseAttn):
    """Ergonomic constructor for `SparseAttn(indexer=Quest())`."""

    def __init__(
        self,
        block_size: int = 64,
        top_k: int = 8,
        chunk_rows: int | None = None,
    ) -> None:
        super().__init__(
            indexer=Quest(),
            block_size=block_size,
            top_k=top_k,
            chunk_rows=chunk_rows,
        )


class PisaAttn(SparseAttn):
    """Ergonomic constructor for `SparseAttn(indexer=Pisa())`."""

    def __init__(
        self,
        block_size: int = 64,
        top_k: int = 8,
        chunk_rows: int | None = None,
    ) -> None:
        super().__init__(
            indexer=Pisa(),
            block_size=block_size,
            top_k=top_k,
            chunk_rows=chunk_rows,
        )


@dataclass(frozen=True)
class SwiGlu:
    """Dense SwiGLU feed-forward network."""

    width: int = 512

    def __post_init__(self) -> None:
        _positive("SwiGlu.width", self.width)


@dataclass(frozen=True)
class SharedMoe:
    """Shared expert plus routed SwiGLU experts with capacity-limited tokens."""

    shared: int = 1
    experts: int = 64
    top_k: int = 3
    width: int = 256
    capacity_factor: float = 1.5

    def __post_init__(self) -> None:
        for name in ("shared", "experts", "top_k", "width"):
            _positive(f"SharedMoe.{name}", getattr(self, name))
        if self.top_k > self.experts:
            raise ValueError("SharedMoe.top_k must not exceed SharedMoe.experts")
        if not isfinite(self.capacity_factor) or self.capacity_factor <= 0.0:
            raise ValueError("SharedMoe.capacity_factor must be finite and positive")


@dataclass(frozen=True)
class FullSoftmax:
    """Exact full-vocabulary softmax readout."""


@dataclass(frozen=True)
class SampledSoftmax:
    """Tied readout with uniform without-replacement negatives."""

    negatives: int = 8

    def __post_init__(self) -> None:
        _positive("SampledSoftmax.negatives", self.negatives)


@dataclass(frozen=True)
class Transformer:
    """Declarative Pre-LN Transformer with explicit orthogonal architecture axes.

    Interleaved-pair RoPE uses fixed base `10_000.0` with YaRN scaling. The
    ordinary default lowers through `bodense`. The explicit mHC + sparse-attention
    + shared-MoE combinations lower through `bomhc`.
    """

    layers: int = 4
    width: int = 256
    q_heads: int = 4
    kv_heads: int = 2
    vocab: int = 2048
    context: int = 32_768
    residual: Residual | MhcResidual = Residual()
    attention: CausalAttn | SparseAttn = CausalAttn()
    ffn: SwiGlu | SharedMoe = SwiGlu()
    layer_order: tuple[int, ...] | None = None
    readout: FullSoftmax | SampledSoftmax = FullSoftmax()

    def __post_init__(self) -> None:
        for name in ("layers", "width", "q_heads", "kv_heads", "vocab", "context"):
            _positive(f"Transformer.{name}", getattr(self, name))
        if self.width % self.q_heads != 0:
            raise ValueError("Transformer.width must be divisible by q_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("Transformer head_dim must be even")
        if self.q_heads % self.kv_heads != 0:
            raise ValueError("Transformer.q_heads must be divisible by kv_heads")
        if self.layer_order is not None:
            if not self.layer_order:
                raise ValueError("Transformer.layer_order must be non-empty or None")
            if any(
                type(v) is not int or v < 0 or v >= self.layers
                for v in self.layer_order
            ):
                raise ValueError(
                    "Transformer.layer_order contains an invalid layer index"
                )
            if set(self.layer_order) != set(range(self.layers)):
                raise ValueError("Transformer.layer_order must visit every layer")
        if not isinstance(self.attention, (CausalAttn, SparseAttn)):
            raise ValueError(
                f"Transformer.attention must be CausalAttn or SparseAttn, "
                f"got {type(self.attention)!r}"
            )
        sparse = self.attention if isinstance(self.attention, SparseAttn) else None
        if sparse is not None:
            chunk = self.context if sparse.chunk_rows is None else sparse.chunk_rows
            if chunk > self.context or self.context % chunk != 0:
                raise ValueError("attention chunk_rows must divide Transformer.context")
            if chunk % sparse.block_size != 0:
                raise ValueError("attention chunk_rows must be divisible by block_size")
            blocks = chunk // sparse.block_size
            if isinstance(sparse.indexer, Pisa) and blocks & (blocks - 1):
                raise ValueError(
                    "Pisa indexer requires a power-of-two block count per chunk"
                )
            if isinstance(sparse.indexer, Quest) and chunk == self.context:
                raise ValueError("Quest indexer requires chunk_rows < context")

    @property
    def head_dim(self) -> int:
        """Per-head attention dimension (`width // q_heads`)."""
        return self.width // self.q_heads

    @property
    def qkv_width(self) -> int:
        """Combined QKV projection output width."""
        return (self.q_heads + 2 * self.kv_heads) * self.head_dim

    @property
    def layout(self) -> tuple[_LayoutEntry, ...]:
        """Canonical dense `(name, offset, shape)` parameter layout."""
        if not isinstance(self.residual, Residual) or not isinstance(self.ffn, SwiGlu):
            raise NotImplementedError("layout is defined for the dense SwiGlu preset")
        d = self.width
        qkv_w = self.qkv_width
        ff = self.ffn.width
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
        """Total dense-preset parameter count."""
        _, off, shape = self.layout[-1]
        tail = 1
        for dim in shape:
            tail *= dim
        return off + tail


def dense() -> Transformer:
    """Ordinary dense causal Transformer preset."""
    return Transformer()


def research() -> Transformer:
    """Explicit BAUX research preset: mHC + PISA + shared MoE + recurrence."""
    return Transformer(
        layers=5,
        width=512,
        q_heads=8,
        kv_heads=1,
        vocab=262_144,
        residual=MhcResidual(),
        attention=SparseAttn(indexer=Pisa()),
        ffn=SharedMoe(),
        layer_order=(0, 1, 2, 1, 2, 3, 4),
        readout=SampledSoftmax(),
    )


Model = Transformer
