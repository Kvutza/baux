//! Composable kernel patterns (`Pattern`, `MhcOp`) and pattern dimension
//! extraction.

use alloc::vec;
use alloc::vec::Vec;

use super::expr::{Expr, ReduceOp};
use super::scalar::Dim;

/// Typed operation variant for fused 4-stream `mHC-4` residual mixing
/// (`Pattern::MhcUpd`), replacing untyped magic integer modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MhcOp {
    /// Forward 4-stream Sinkhorn residual mix (`mhc_upd`).
    Fwd,
    /// Reverse-mode 4-in-1 post-update pullback (`mhc_bwd`).
    Bwd,
    /// Fused 4-term input-stream pullback (`site_dst`).
    Pull,
}

/// Attention visibility mask for `Pattern::FlashAttn`,
/// `Pattern::BlockSparseAttn`, and `Pattern::SparseAttnPull`. Indices are
/// absolute KV positions: query row `qi` sits at `qi + seq_kv - seq_q`
/// (bottom-right alignment, as in causal prefill/decode).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttnMask {
    /// Every query sees every key.
    None,
    /// Query `i` sees keys `j <= i` (standard causal LM).
    Causal,
    /// Block-diffusion canvas (single-forward decode): rows before
    /// `canvas0` are committed tokens and stay causal; canvas rows
    /// `i >= canvas0` see the committed prefix `j < canvas0` plus their
    /// own placeholder `j == i`, but never a neighbouring canvas row
    /// (anti-leak: canvas positions must not condition on each other).
    Canvas,
}

impl AttnMask {
    /// Visibility of key `kj` to the query at absolute position
    /// `qi_abs` under `canvas0` (committed-prefix length; only read by
    /// `Canvas`).
    pub fn visible(self, canvas0: u32, qi_abs: u32, kj: u32) -> bool {
        match self {
            AttnMask::None => true,
            AttnMask::Causal => kj <= qi_abs,
            AttnMask::Canvas => {
                if qi_abs < canvas0 {
                    kj <= qi_abs
                } else {
                    kj < canvas0 || kj == qi_abs
                }
            }
        }
    }

    /// Whether this mask hides any key (drives emitter mask code paths).
    pub fn masked(self) -> bool {
        !matches!(self, AttnMask::None)
    }
}

/// The composable kernel patterns covering BAUX's entire GPU/CPU/RTL stack.
#[derive(Clone, Debug, PartialEq)]
pub enum Pattern {
    /// Fused 1D/2D pointwise map writing `(buf_idx, expr)` pairs.
    Map {
        rows: Dim,
        cols: Dim,
        stores: Vec<(usize, Expr)>,
    },
    /// Deterministic warp/simdgroup row reduction (`0` FP atomics) with fused
    /// pre-map `map_in` and optional post-reduction stores `(buf_idx, expr)`.
    RowReduce {
        rows: Dim,
        cols: Dim,
        op: ReduceOp,
        map_in: Expr,
        out_buf: usize,
        post: Vec<(usize, Expr)>,
    },
    /// Parameterized tiled Tensor-Core GEMM / Batched GEMM:
    /// `C[b, m, n] = epilogue((accum ? C : 0) + alpha * op(A) @ op(B))`.
    Gemm {
        m: Dim,
        n: Dim,
        k: Dim,
        batch: Dim,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
        a_buf: usize,
        b_buf: usize,
        c_buf: usize,
        alpha_param: Option<usize>,
        epilogue: Option<Expr>,
    },
    /// Zero-atomic CSR gather/scatter accumulation (1 TG/CTA per unique slot):
    /// `dst[r, tok] += scale * sum_{p in slot} src[rows[p], r]`.
    CsrAccum {
        slots: Dim,
        width: Dim,
        vocab: Dim,
        dst_buf: usize,
        uniq_buf: usize,
        src_buf: usize,
        off_buf: usize,
        cnt_buf: usize,
        rows_buf: usize,
        scale_param: usize,
    },
    /// Tiled online-softmax Flash / causal / canvas-mask attention.
    /// `canvas0` is the committed-prefix length in absolute KV
    /// coordinates (read only when `mask == AttnMask::Canvas`).
    FlashAttn {
        seq_q: Dim,
        seq_kv: Dim,
        heads: Dim,
        head_dim: Dim,
        mask: AttnMask,
        canvas0: Dim,
        q_buf: usize,
        k_buf: usize,
        v_buf: usize,
        out_buf: usize,
    },
    /// Zero-atomic grouped/ragged MoE GEMM (`for p in off[e]..off[e+1]`):
    /// `C[p, j] = (accum ? C[p, j] : 0) + alpha * sum_l A[tok[p], l] *
    /// op(B[e])[l, j]`. Lowers to MLX warp-parallel `schedule_row_tile<BM>` on
    /// Metal and `cutile-rs` / SIMT grouped GEMM on CUDA (`0` host sync, `0` FP
    /// atomics).
    RaggedGemm {
        experts: Dim,
        tokens: Dim,
        n: Dim,
        k: Dim,
        trans_b: bool,
        accum: bool,
        a_buf: usize,
        b_buf: usize,
        c_buf: usize,
        off_buf: usize,
        tok_buf: usize,
        alpha_param: Option<usize>,
    },
    /// GQA + block-sparse online-softmax attention (`4K` -> `1M` hierarchical
    /// PISA) with `log2`-domain `exp2`, reduce-before-scale, and mask skip.
    /// `canvas0` is the committed-prefix length (read only by
    /// `AttnMask::Canvas`, absolute KV coordinates as in `FlashAttn`).
    BlockSparseAttn {
        seq_q: Dim,
        seq_kv: Dim,
        heads: Dim,
        kv_heads: Dim,
        head_dim: Dim,
        block_size: Dim,
        sel_k: Dim,
        mask: AttnMask,
        canvas0: Dim,
        q_buf: usize,
        k_buf: usize,
        v_buf: usize,
        sel_buf: usize,
        cnt_buf: usize,
        out_buf: usize,
        scale_param: Option<usize>,
    },
    /// General multi-accumulator tree reduction over `(outer, reduce, inner)`
    /// (`0` FP atomics).
    AxisReduce {
        outer: Dim,
        reduce: Dim,
        inner: Dim,
        ops: Vec<ReduceOp>,
        map_in: Vec<Expr>,
        out_bufs: Vec<usize>,
    },
    /// Zero-atomic GQA block-sparse EM attention pullback (`dQ` + `dK` + `dV`)
    /// over `4K` -> `1M` PISA `sel_buf`/`cnt_buf` with `log2`-domain `exp2` and
    /// mask skip. TiDAR/canvas training uses `AttnMask::Canvas` here: the
    /// pullback differentiates exactly the masked forward (`flash_canvas`
    /// with dense `sel == cnt`), canvas rows receiving gradient only from
    /// the committed prefix and their own placeholder position.
    SparseAttnPull {
        seq_q: Dim,
        seq_kv: Dim,
        heads: Dim,
        kv_heads: Dim,
        head_dim: Dim,
        block_size: Dim,
        sel_k: Dim,
        mask: AttnMask,
        canvas0: Dim,
        q_buf: usize,
        k_buf: usize,
        v_buf: usize,
        do_buf: usize,
        sel_buf: usize,
        cnt_buf: usize,
        dq_buf: usize,
        dk_buf: usize,
        dv_buf: usize,
        scale_param: Option<usize>,
    },
    /// Single-TG / single-CTA fused SRAM `[Li24]` left-Lie SPD whitener and
    /// inverse (`LogCov.lie_spd`, `lie_below`, `lie_above`, `spd_min_bound`)
    /// for small matrices (`dim <= 32`): computes `Q ≈ S^{-1/2}` and
    /// `inv = Q^T Q ⪯ (sym(G) + max(ridge * mean_d, 1e-9) * I)^{-1}` in one
    /// launch with zero global DRAM roundtrips between iterations.
    SmallSpd {
        batch: Dim,
        dim: Dim,
        steps: Dim,
        g_buf: usize,
        q_buf: usize,
        inv_buf: usize,
        ridge_param: usize,
        tol_param: usize,
    },
    /// Stable row-wise top-k selection (borrowed tie semantics from JAX
    /// `lax.top_k` with `is_stable=True`): for each row of `in_buf`
    /// `[rows, cols]`, writes the `k` smallest (`largest=false`) or largest
    /// (`largest=true`) values to `val_buf [rows, k]` and their column indices
    /// to `idx_buf [rows, k]`. Ties prefer the smaller column index, matching
    /// `neighbor::TopK`. Requires `k <= cols` at evaluation (CPU/HLO/Metal
    /// launch reject larger). NaN is never "better" than a finite candidate;
    /// an all-NaN remainder picks the first unused index (CPU/Metal/TileIR;
    /// StableHLO defers to `stablehlo.top_k` ordering).
    TopK {
        rows: Dim,
        cols: Dim,
        k: Dim,
        largest: bool,
        in_buf: usize,
        val_buf: usize,
        idx_buf: usize,
    },
    /// Segmented reduction over ragged ranges `off[s] .. off[s + 1]`
    /// (`off_buf` is U32 of length `segments + 1`): `out[s]` folds `op`
    /// over `map_in` evaluated at flat `idx = off[s] + k`, `row = s`,
    /// `col = k` for `k < off[s + 1] - off[s]`. `lane` declares the
    /// maximum segment length (schedule bound only; actual lengths come
    /// from `off_buf`). Flat inputs are read via `BufElem`/`Load(Idx)`.
    /// Reads see the pre-state; `out_buf` is written after all segments
    /// fold (snapshot semantics).
    SegmentReduce {
        segments: Dim,
        lane: Dim,
        op: ReduceOp,
        map_in: Expr,
        off_buf: usize,
        out_buf: usize,
    },
    /// Linear recurrence scan: `h_t = a_t * h_{t-1} + b_t` per lane,
    /// storing every step. `a_buf`/`b_buf`/`out_buf` are
    /// `[rows, steps, lane]` (BatchedMat), `h_buf` is `[rows, lane]`
    /// (Mat) initial state. Covers cumulative sums (`a = 1`), decay
    /// filters, and SSM selective-scan recurrences (with `a`/`b`
    /// materialized by upstream Map/Gemm kernels). Snapshot semantics:
    /// every step reads pre-state inputs; `out_buf` must not alias
    /// `a_buf`/`b_buf`/`h_buf` (rejected by `validate`).
    Scan {
        rows: Dim,
        steps: Dim,
        lane: Dim,
        a_buf: usize,
        b_buf: usize,
        h_buf: usize,
        out_buf: usize,
    },
    /// Fused 4x4 Sinkhorn-Knopp doubly-stochastic projection (`mHC-4`,
    /// arXiv:2512.24880): forward (`backward = false`) runs `steps` row/col
    /// normalizations + identity residual mix into `hres`, saving `hist_r` and
    /// `hist_c` (`[steps, tokens, 16]`); backward (`backward = true`) computes
    /// exact reverse-mode `d_rmat = dm0 * m0` and `dlam` in a single launch.
    Sink4 {
        tokens: Dim,
        steps: u32,
        backward: bool,
    },
    /// Fused 4-stream `mHC-4` residual mixing kernels (`MhcOp::Fwd`: `mhc_upd`
    /// forward; `MhcOp::Bwd`: 4-in-1 `mhc_bwd` backward; `MhcOp::Pull`:
    /// `site_dst` fused 4-term input-stream pullback).
    MhcUpd { tokens: Dim, dim: Dim, op: MhcOp },
}

impl Pattern {
    /// Contract name of this pattern (implementation-pool identity:
    /// implementations compete within one contract).
    pub fn kind(&self) -> &'static str {
        match self {
            Pattern::Map { .. } => "map",
            Pattern::RowReduce { .. } => "row_reduce",
            Pattern::Gemm { .. } => "gemm",
            Pattern::CsrAccum { .. } => "csr_accum",
            Pattern::FlashAttn { .. } => "flash_attn",
            Pattern::RaggedGemm { .. } => "ragged_gemm",
            Pattern::BlockSparseAttn { .. } => "block_sparse_attn",
            Pattern::AxisReduce { .. } => "axis_reduce",
            _ => self.extra_kind(),
        }
    }

    fn extra_kind(&self) -> &'static str {
        match self {
            Pattern::SparseAttnPull { .. } => "sparse_pull",
            Pattern::TopK { .. } => "topk",
            Pattern::SegmentReduce { .. } => "segment_reduce",
            Pattern::Scan { .. } => "scan",
            Pattern::SmallSpd { .. } => "small_spd",
            Pattern::Sink4 { .. } => "sink4",
            Pattern::MhcUpd { .. } => "mhcupd",
            _ => unreachable!(),
        }
    }
}

pub(super) fn pattern_dims(pattern: &Pattern) -> Vec<Dim> {
    match pattern {
        Pattern::Map { rows, cols, .. } | Pattern::RowReduce { rows, cols, .. } => {
            vec![*rows, *cols]
        }
        Pattern::Gemm { m, n, k, batch, .. } => vec![*m, *n, *k, *batch],
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            ..
        } => vec![*slots, *width, *vocab],
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            canvas0,
            ..
        } => vec![*seq_q, *seq_kv, *heads, *head_dim, *canvas0],
        Pattern::RaggedGemm {
            experts,
            tokens,
            n,
            k,
            ..
        } => vec![*experts, *tokens, *n, *k],
        Pattern::BlockSparseAttn {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            canvas0,
            ..
        }
        | Pattern::SparseAttnPull {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            canvas0,
            ..
        } => vec![
            *seq_q,
            *seq_kv,
            *heads,
            *kv_heads,
            *head_dim,
            *block_size,
            *sel_k,
            *canvas0,
        ],
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ..
        } => vec![*outer, *reduce, *inner],
        _ => extra_dims(pattern),
    }
}

fn extra_dims(pattern: &Pattern) -> Vec<Dim> {
    match pattern {
        Pattern::SmallSpd {
            batch, dim, steps, ..
        } => vec![*batch, *dim, *steps],
        Pattern::TopK { rows, cols, k, .. } => vec![*rows, *cols, *k],
        Pattern::SegmentReduce { segments, lane, .. } => vec![*segments, *lane],
        Pattern::Scan {
            rows, steps, lane, ..
        } => vec![*rows, *steps, *lane],
        Pattern::Sink4 { tokens, .. } => vec![*tokens],
        Pattern::MhcUpd { tokens, dim, .. } => vec![*tokens, *dim],
        _ => Vec::new(),
    }
}
