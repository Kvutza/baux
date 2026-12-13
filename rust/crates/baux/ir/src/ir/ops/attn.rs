//! Canonical dense FlashAttention, block-sparse PISA attention, pullback, and
//! grouped-query head-reduction kernel specifications.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{
    AttnMask, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, sp,
};
use super::build::{rd, ru, wr};

fn causal_mask(causal: bool) -> AttnMask {
    if causal {
        AttnMask::Causal
    } else {
        AttnMask::None
    }
}

/// Online-softmax attention over `[heads, seq, head_dim]` tensors. Causal
/// masking is bottom-right aligned: query `i` sees keys `j <= i + seq_kv -
/// seq_q`.
pub fn flash_attn(causal: bool, mut sched: TileSchedule) -> KernelSpec {
    // Register budget: at bn=64 the TileIR flash emitter spills 8 B at
    // the 255-register cap on sm_89 (tile-parity audit). Clamp the
    // builder default to bn<=32; tuned schedules bypass this builder
    // via direct assignment and are audit-gated before benchmarking.
    if sched.bn > 32 {
        sched.bn = 32;
    }
    let (h, sq, sk, d) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    KernelSpec {
        name: if causal {
            "flash_attn_causal"
        } else {
            "flash_attn"
        },
        dims: vec!["heads", "seq_q", "seq_kv", "head_dim"],
        bufs: vec![
            rd("q", Shape::BatchedMat(h, sq, d)),
            rd("k", Shape::BatchedMat(h, sk, d)),
            rd("v", Shape::BatchedMat(h, sk, d)),
            wr("out", Shape::BatchedMat(h, sq, d)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::FlashAttn {
            seq_q: sq,
            seq_kv: sk,
            heads: h,
            head_dim: d,
            mask: causal_mask(causal),
            canvas0: Dim::Lit(0),
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            out_buf: 3,
        },
    }
}

/// Single-forward canvas attention (`AttnMask::Canvas`): one parallel
/// forward over `[committed | canvas]` where committed rows stay causal
/// and each canvas row sees only the committed prefix plus itself.
/// `canvas0` (dim `Var(4)`) is the committed-prefix length in absolute
/// KV coordinates. This is the attention contract for block-diffusion
/// decode (ZAYA single-forward): canvas rows hold mask placeholders, so
/// neighbouring canvas rows must stay invisible (anti-leak).
pub fn flash_canvas(mut sched: TileSchedule) -> KernelSpec {
    if sched.bn > 32 {
        sched.bn = 32;
    }
    let (h, sq, sk, d, c0) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
    );
    KernelSpec {
        name: "flash_canvas",
        dims: vec!["heads", "seq_q", "seq_kv", "head_dim", "canvas0"],
        bufs: vec![
            rd("q", Shape::BatchedMat(h, sq, d)),
            rd("k", Shape::BatchedMat(h, sk, d)),
            rd("v", Shape::BatchedMat(h, sk, d)),
            wr("out", Shape::BatchedMat(h, sq, d)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::FlashAttn {
            seq_q: sq,
            seq_kv: sk,
            heads: h,
            head_dim: d,
            mask: AttnMask::Canvas,
            canvas0: c0,
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            out_buf: 3,
        },
    }
}

/// Forward FlashAttention emitting both `out [heads, seq_q, head_dim]` and
/// `log2`-domain `lse [heads, seq_q]` (`m_log2 + log2(sum)`), for exact
/// `O(T^2)` backward with `0` `[T, T]` materialization.
pub fn flash_lse(causal: bool, sched: TileSchedule) -> KernelSpec {
    let mut spec = flash_attn(causal, sched);
    spec.name = if causal {
        "flash_lse_causal"
    } else {
        "flash_lse"
    };
    let h = Dim::Var(0);
    let sq = Dim::Var(1);
    spec.bufs.push(wr("lse", Shape::Mat(h, sq)));
    spec
}

/// Row-wise dot product `dot[r] = sum_c o[r, c] * do_in[r, c]` (`[ht, hd]` ->
/// `[ht]`) for `O(T)` FlashAttention backward normalization `D_i`.
#[must_use]
pub fn flash_dot() -> KernelSpec {
    let (ht, hd) = (Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "flash_dot",
        dims: vec!["ht", "hd"],
        bufs: vec![
            rd("o", Shape::Mat(ht, hd)),
            rd("do_in", Shape::Mat(ht, hd)),
            wr("dot", Shape::Vec(ht)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: ht,
            cols: hd,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: Vec::new(),
        },
    }
}

/// Zero-atomic `O(T^2)` FlashAttention-2 (`[Dao23]`) backward using precomputed
/// `log2`-domain `lse` and `d_dot = row_dot(O, dO)` via
/// `Pattern::SparseAttnPull` (`sel_buf == cnt_buf`).
pub fn flash_pull(causal: bool, sched: TileSchedule) -> KernelSpec {
    let (h, kvh, sq, sk, d, bs, selk) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
        Dim::Var(5),
        Dim::Var(6),
    );
    KernelSpec {
        name: if causal {
            "flash_pull_causal"
        } else {
            "flash_pull"
        },
        dims: vec![
            "heads",
            "kv_heads",
            "seq_q",
            "seq_kv",
            "head_dim",
            "block_size",
            "sel_k",
        ],
        bufs: vec![
            rd("q", Shape::BatchedMat(h, sq, d)),
            rd("k", Shape::BatchedMat(kvh, sk, d)),
            rd("v", Shape::BatchedMat(kvh, sk, d)),
            rd("do_in", Shape::BatchedMat(h, sq, d)),
            ru("sel", Shape::Vec(sq)),
            wr("dq", Shape::BatchedMat(h, sq, d)),
            wr("dk", Shape::BatchedMat(kvh, sk, d)),
            wr("dv", Shape::BatchedMat(kvh, sk, d)),
            rd("lse", Shape::Mat(h, sq)),
            rd("d_dot", Shape::Mat(h, sq)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::SparseAttnPull {
            seq_q: sq,
            seq_kv: sk,
            heads: h,
            kv_heads: kvh,
            head_dim: d,
            block_size: bs,
            sel_k: selk,
            mask: causal_mask(causal),
            canvas0: Dim::Lit(0),
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            do_buf: 3,
            sel_buf: 4,
            cnt_buf: 4,
            dq_buf: 5,
            dk_buf: 6,
            dv_buf: 7,
            scale_param: Some(0),
        },
    }
}

/// Zero-atomic canvas-masked FlashAttention pullback (`AttnMask::Canvas`)
/// differentiating `flash_canvas` exactly (`canvas0` at `Dim::Var(7)`).
pub fn canvas_pull(sched: TileSchedule) -> KernelSpec {
    let mut spec = flash_pull(false, sched);
    spec.name = "canvas_pull";
    spec.dims.push("canvas0");
    if let Pattern::SparseAttnPull { mask, canvas0, .. } = &mut spec.pattern {
        *mask = AttnMask::Canvas;
        *canvas0 = Dim::Var(7);
    }
    spec
}

/// GQA + block-sparse online-softmax attention (`4K` -> `1M` hierarchical PISA)
/// using `log2`-domain `exp2` and causal block skipping.
pub fn sparse_attn(causal: bool, sched: TileSchedule) -> KernelSpec {
    let (h, kvh, sq, sk, d, bs, selk, qb) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
        Dim::Var(5),
        Dim::Var(6),
        Dim::Var(7),
    );
    KernelSpec {
        name: if causal {
            "block_sparse_attn_causal"
        } else {
            "block_sparse_attn"
        },
        dims: vec![
            "heads",
            "kv_heads",
            "seq_q",
            "seq_kv",
            "head_dim",
            "block_size",
            "sel_k",
            "q_blocks",
        ],
        bufs: vec![
            rd("q", Shape::BatchedMat(h, sq, d)),
            rd("k", Shape::BatchedMat(kvh, sk, d)),
            rd("v", Shape::BatchedMat(kvh, sk, d)),
            ru("sel", Shape::Mat(qb, selk)),
            ru("cnt", Shape::Vec(qb)),
            wr("out", Shape::BatchedMat(h, sq, d)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::BlockSparseAttn {
            seq_q: sq,
            seq_kv: sk,
            heads: h,
            kv_heads: kvh,
            head_dim: d,
            block_size: bs,
            sel_k: selk,
            mask: causal_mask(causal),
            canvas0: Dim::Lit(0),
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            sel_buf: 3,
            cnt_buf: 4,
            out_buf: 5,
            scale_param: Some(0),
        },
    }
}

/// Zero-atomic GQA block-sparse EM attention pullback (`dQ` + `dK` + `dV`)
/// over `4K` -> `1M` PISA `sel_buf`/`cnt_buf` with `log2`-domain `exp2` and
/// causal skip.
pub fn sparse_pull(causal: bool, sched: TileSchedule) -> KernelSpec {
    let (h, kvh, sq, sk, d, bs, selk, qb) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
        Dim::Var(5),
        Dim::Var(6),
        Dim::Var(7),
    );
    KernelSpec {
        name: if causal {
            "sparse_pull_causal"
        } else {
            "sparse_pull"
        },
        dims: vec![
            "heads",
            "kv_heads",
            "seq_q",
            "seq_kv",
            "head_dim",
            "block_size",
            "sel_k",
            "q_blocks",
        ],
        bufs: vec![
            rd("q", Shape::BatchedMat(h, sq, d)),
            rd("k", Shape::BatchedMat(kvh, sk, d)),
            rd("v", Shape::BatchedMat(kvh, sk, d)),
            rd("do_in", Shape::BatchedMat(h, sq, d)),
            ru("sel", Shape::Mat(qb, selk)),
            ru("cnt", Shape::Vec(qb)),
            wr("dq", Shape::BatchedMat(h, sq, d)),
            wr("dk", Shape::BatchedMat(kvh, sk, d)),
            wr("dv", Shape::BatchedMat(kvh, sk, d)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::SparseAttnPull {
            seq_q: sq,
            seq_kv: sk,
            heads: h,
            kv_heads: kvh,
            head_dim: d,
            block_size: bs,
            sel_k: selk,
            mask: causal_mask(causal),
            canvas0: Dim::Lit(0),
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            do_buf: 3,
            sel_buf: 4,
            cnt_buf: 5,
            dq_buf: 6,
            dk_buf: 7,
            dv_buf: 8,
            scale_param: Some(0),
        },
    }
}

/// Zero-atomic GQA causal attention pullback (shares the exact `sparse_pull`
/// kernel specification; `ForwardCredit.lean` §6 `causal_split`).
pub fn em_credit(causal: bool, sched: TileSchedule) -> KernelSpec {
    let mut spec = sparse_pull(causal, sched);
    spec.name = if causal {
        "em_credit_causal"
    } else {
        "em_credit"
    };
    spec
}

/// GQA + block-sparse online-softmax attention emitting both `out [heads,
/// seq_q, head_dim]` and `log2`-domain `lse [heads, seq_q]` for `O(T * sel_k)`
/// backward without softmax recomputation.
pub fn sparse_lse(causal: bool, sched: TileSchedule) -> KernelSpec {
    let mut spec = sparse_attn(causal, sched);
    spec.name = if causal {
        "sparse_lse_causal"
    } else {
        "sparse_lse"
    };
    let h = Dim::Var(0);
    let sq = Dim::Var(2);
    spec.bufs.push(wr("lse", Shape::Mat(h, sq)));
    spec
}

/// Zero-atomic `O(T * sel_k)` GQA block-sparse attention pullback using
/// precomputed `log2`-domain `lse` and `d_dot = row_dot(O, dO)` via
/// `Pattern::SparseAttnPull`.
pub fn sparse_bwd(causal: bool, sched: TileSchedule) -> KernelSpec {
    let mut spec = sparse_pull(causal, sched);
    spec.name = if causal {
        "sparse_bwd_causal"
    } else {
        "sparse_bwd"
    };
    let h = Dim::Var(0);
    let sq = Dim::Var(2);
    spec.bufs.push(rd("lse", Shape::Mat(h, sq)));
    spec.bufs.push(rd("d_dot", Shape::Mat(h, sq)));
    spec
}

/// Zero-atomic `O(T * sel_k)` GQA block-sparse attention pullback writing
/// per-query-head `(dK, dV): [heads, seq_kv, head_dim]` so every query head
/// runs in parallel across `pid_y` without serializing grouped heads on sink
/// blocks.
pub fn sparse_hbwd(causal: bool, sched: TileSchedule) -> KernelSpec {
    let mut spec = sparse_bwd(causal, sched);
    spec.name = if causal {
        "sparse_hbwd_causal"
    } else {
        "sparse_hbwd"
    };
    let (h, sk, d) = (Dim::Var(0), Dim::Var(3), Dim::Var(4));
    spec.bufs[7].shape = Shape::BatchedMat(h, sk, d);
    spec.bufs[8].shape = Shape::BatchedMat(h, sk, d);
    spec
}

/// Split-Q zero-atomic `O(T * sel_k)` GQA block-sparse attention pullback:
/// shards `pull_dkv` across `split_q = dk_heads / heads` parallel `pid_z`
/// slices (`[dk_heads, seq_kv, head_dim]`) so global attention sink block `0`
/// scales across all SMs instead of serializing on a single CTA, reduced
/// afterward by the existing `gqa_sum` pass.
pub fn sparse_sbwd(causal: bool, sched: TileSchedule) -> KernelSpec {
    let mut spec = sparse_hbwd(causal, sched);
    spec.name = if causal {
        "sparse_sbwd_causal"
    } else {
        "sparse_sbwd"
    };
    spec.dims.push("dk_heads");
    spec.dims.push("q_blkp1");
    spec.dims.push("rev_len");
    let (dkh, sk, d) = (Dim::Var(8), Dim::Var(3), Dim::Var(4));
    spec.bufs[7].shape = Shape::BatchedMat(dkh, sk, d);
    spec.bufs[8].shape = Shape::BatchedMat(dkh, sk, d);
    spec.bufs.push(ru("rev_off", Shape::Vec(Dim::Var(9))));
    spec.bufs.push(ru("rev_q", Shape::Vec(Dim::Var(10))));
    spec
}

/// Fused grouped-query attention head reduction summing per-head `(dK, dV)`
/// `[outer, reduce, inner]` -> `[outer, inner]` in one pass (`0` atomics).
pub fn gqa_sum() -> KernelSpec {
    let (outer, reduce, inner) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    KernelSpec {
        name: "gqa_sum",
        dims: vec!["outer", "reduce", "inner"],
        bufs: vec![
            rd("dk_in", Shape::BatchedMat(outer, reduce, inner)),
            rd("dv_in", Shape::BatchedMat(outer, reduce, inner)),
            wr("dk_out", Shape::Mat(outer, inner)),
            wr("dv_out", Shape::Mat(outer, inner)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default().with_hint(super::super::uop::OpHint::GqaSum),
        pattern: Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops: vec![ReduceOp::Sum, ReduceOp::Sum],
            map_in: vec![Expr::buf(0), Expr::buf(1)],
            out_bufs: vec![2, 3],
        },
    }
}
