//! Canonical shape-polymorphic kernel library, written once in `baux::ir`.
//!
//! Every kernel is a pure `KernelSpec` over symbolic dimensions (no model size
//! is hardcoded) and covers one of the five patterns. Conventions shared with
//! the evaluator and emitters in `cpu`:
//!
//! - `Expr::BufRowCol` broadcasts by buffer shape: `Scalar` -> `0`, `Vec(d)` ->
//!   column index when `d` is the pattern's column dim, else row index, `Mat(_,
//!   n)` -> `row * n + col`.
//! - `Map`/`RowReduce` stores use the same shape-directed indexing.
//! - `RowReduce::out_buf` receives the raw reduction; `post` stores are run for
//!   every column of the row with `Expr::RedVal` bound.
//! - Scalar `0` of `flash_attn` is the logit scale `1 / sqrt(head_dim)`.

use alloc::vec;
use alloc::vec::Vec;

use super::uop::{
    Access, BinOp, BufParam, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule,
    UnOp, buf, sp,
};

fn rd(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::F32, shape, Access::Read)
}

fn wr(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::F32, shape, Access::Write)
}

fn rw(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::F32, shape, Access::ReadWrite)
}

fn ru(name: &'static str, shape: Shape) -> BufParam {
    buf(name, DType::U32, shape, Access::Read)
}

fn p(i: usize) -> Expr {
    Expr::param(i)
}

fn c(v: f32) -> Expr {
    Expr::c(v)
}

/// `dst = alpha * x + beta * y + diag * I` (`SpikeWhitener`, `SpdWhitener`).
pub fn axpby() -> KernelSpec {
    let diag = Expr::mul(p(2), Expr::IsDiag);
    let body = Expr::fma(p(0), Expr::mat(0), Expr::fma(p(1), Expr::mat(1), diag));
    KernelSpec {
        name: "axpby",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("y", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("dst", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("alpha"), sp("beta"), sp("diag")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(2, body)],
        },
    }
}

/// `[FTU23]` tail-floored Woodbury core (`LogCov.wood_tail_inv`,
/// `LogCov.ftu_floor_bound`): `m_mat = tau_stats[0] * I - p_core_inv`,
/// reading the device-computed floor `tau_inv = min(1/λ, U_inv)` with zero
/// host readback.
pub fn ftu_core() -> KernelSpec {
    let diag = Expr::mul(Expr::mat(1), Expr::IsDiag);
    let body = Expr::sub(diag, Expr::mat(0));
    KernelSpec {
        name: "ftu_core",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("p_core_inv", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("tau_stats", Shape::Scalar),
            wr("m_mat", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(2, body)],
        },
    }
}

/// Dimensionless rank-`r` inverse-square-root pullback core
/// (`AffinePolar.spike_exact`, `AffinePolar.affine_cov`):
/// `m_half = I - rsqrt(max(tau_stats[0], 1e-12)) * q_core`, so
/// `L_norm = I - U m_half U^T = (1 / sqrt(tau_inv)) S^{-1/2}` preserves unit
/// bulk scale while damping spike directions by `1 / sqrt(kappa_i)`.
pub fn ftu_half() -> KernelSpec {
    let inv_s = Expr::un(UnOp::Rsqrt, Expr::max(Expr::mat(1), c(1.0e-12)));
    let body = Expr::sub(Expr::IsDiag, Expr::mul(inv_s, Expr::mat(0)));
    KernelSpec {
        name: "ftu_half",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("q_core", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("tau_stats", Shape::Scalar),
            wr("m_half", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(2, body)],
        },
    }
}

/// `[FTU23]` tail-floored Woodbury tau cap (`LogCov.ftu_floor_bound`):
/// `tau_stats[0] = max(min(inv_ridge, max_j row_l1[j]), 1e-12)`.
pub fn ftu_tau() -> KernelSpec {
    let one = Dim::Lit(1);
    let tau = Expr::max(Expr::bin(BinOp::Min, p(0), Expr::RedVal), c(1.0e-12));
    KernelSpec {
        name: "ftu_tau",
        dims: vec!["n"],
        bufs: vec![
            rd("row_l1", Shape::Mat(one, Dim::Var(0))),
            wr("u_inf", Shape::Vec(one)),
            wr("tau_stats", Shape::Scalar),
        ],
        scalars: vec![sp("inv_ridge")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: one,
            cols: Dim::Var(0),
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![(2, tau)],
        },
    }
}

/// `[FTU23]` tail-floored Woodbury combine (`LogCov.wood_tail_inv`):
/// `dst = tau_stats[0] * v_in - sub`, reading `tau_inv` directly from device
/// memory with zero host sync.
pub fn ftu_apply() -> KernelSpec {
    let body = Expr::sub(Expr::mul(Expr::mat(1), Expr::mat(0)), Expr::mat(2));
    KernelSpec {
        name: "ftu_apply",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("v_in", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("tau_stats", Shape::Scalar),
            rd("sub", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("dst", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(3, body)],
        },
    }
}

/// Polya-Gamma natural-precision belief update on `[m, n]` weights with column
/// precision `prec_ema[n]`:
/// `msg = beta * msg_in + (1 - beta) * scale * grad`, `s0 = msg / (ridge +
/// prec)`, `s = s0 / sqrt(s0^2 / 16 + 1)`, `master = master_in * (1 - rate *
/// decay) - rate * s`.
pub fn polya_step() -> KernelSpec {
    let g = Expr::mul(p(0), Expr::mat(2));
    let msg = Expr::add(
        Expr::mul(p(1), Expr::mat(1)),
        Expr::mul(Expr::sub(c(1.0), p(1)), g),
    );
    let s0 = Expr::div(msg.clone(), Expr::add(p(2), Expr::mat(3)));
    let cap = Expr::un(
        UnOp::Sqrt,
        Expr::add(
            Expr::mul(Expr::mul(s0.clone(), s0.clone()), c(0.0625)),
            c(1.0),
        ),
    );
    let s = Expr::div(s0, cap);
    let master = Expr::sub(
        Expr::mul(Expr::mat(0), Expr::sub(c(1.0), Expr::mul(p(3), p(4)))),
        Expr::mul(p(3), s),
    );
    KernelSpec {
        name: "polya_step",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("master_in", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("msg_in", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("grad", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("prec_ema", Shape::Vec(Dim::Var(1))),
            wr("master_out", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("msg_out", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![
            sp("scale"),
            sp("beta"),
            sp("ridge"),
            sp("rate"),
            sp("decay"),
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(4, master), (5, msg)],
        },
    }
}

/// Nesterov momentum: `mom' = mu * mom + grad`, `upd = grad + mu * mom'`.
pub fn muon_mom() -> KernelSpec {
    let next = Expr::fma(p(0), Expr::mat(1), Expr::mat(0));
    let upd = Expr::fma(p(0), next.clone(), Expr::mat(0));
    KernelSpec {
        name: "muon_mom",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("grad", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rw("mom", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("upd", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("mu")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(1, next), (2, upd)],
        },
    }
}

/// Row maximum (stage 1 of the stable log-sum-exp).
pub fn lse_max() -> KernelSpec {
    KernelSpec {
        name: "lse_max",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("rowmax", Shape::Vec(Dim::Var(0))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: Vec::new(),
        },
    }
}

/// Stable row log-sum-exp (stage 2): `sum = sum_c exp(x - rowmax)`,
/// `lse = rowmax + ln(sum)`, with `rowmax` produced by `lse_max`.
pub fn lse_row() -> KernelSpec {
    let shifted = Expr::sub(Expr::mat(0), Expr::mat(1));
    let lse = Expr::add(Expr::mat(1), Expr::un(UnOp::Log, Expr::RedVal));
    KernelSpec {
        name: "lse_row",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("rowmax", Shape::Vec(Dim::Var(0))),
            wr("sum", Shape::Vec(Dim::Var(0))),
            wr("lse", Shape::Vec(Dim::Var(0))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Sum,
            map_in: Expr::un(UnOp::Exp, shifted),
            out_buf: 2,
            post: vec![(3, lse)],
        },
    }
}

/// RMS norm: `ss = sum_c x^2`, `y = x * rsqrt(ss * inv_n + eps) * w`.
pub fn rms_norm() -> KernelSpec {
    let scale = Expr::un(UnOp::Rsqrt, Expr::fma(Expr::RedVal, p(0), p(1)));
    let y = Expr::mul(Expr::mul(Expr::mat(0), scale), Expr::mat(1));
    KernelSpec {
        name: "rms_norm",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("w", Shape::Vec(Dim::Var(1))),
            wr("ss", Shape::Vec(Dim::Var(0))),
            wr("y", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("inv_n"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 2,
            post: vec![(3, y)],
        },
    }
}

/// Frobenius normalization over `n` flattened elements:
/// `ssq = sum x^2`, `y = x * rsqrt(ssq + eps)`.
pub fn muon_norm() -> KernelSpec {
    let y = Expr::mul(
        Expr::mat(0),
        Expr::un(UnOp::Rsqrt, Expr::add(Expr::RedVal, p(0))),
    );
    KernelSpec {
        name: "muon_norm",
        dims: vec!["n"],
        bufs: vec![
            rd("x", Shape::Vec(Dim::Var(0))),
            wr("ssq", Shape::Scalar),
            wr("y", Shape::Vec(Dim::Var(0))),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Lit(1),
            cols: Dim::Var(0),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![(2, y)],
        },
    }
}

const fn gemm_name(trans_a: bool, trans_b: bool, accum: bool) -> &'static str {
    match (trans_a, trans_b, accum) {
        (false, false, false) => "bgemm_nn",
        (false, true, false) => "bgemm_nt",
        (true, false, false) => "bgemm_tn",
        (true, true, false) => "bgemm_tt",
        (false, false, true) => "bgemm_nn_acc",
        (false, true, true) => "bgemm_nt_acc",
        (true, false, true) => "bgemm_tn_acc",
        (true, true, true) => "bgemm_tt_acc",
    }
}

/// Batched GEMM `out[b] = (accum ? out[b] : 0) + alpha * op(lhs[b]) @
/// op(rhs[b])`. `op(lhs)` is `[m, k]`, `op(rhs)` is `[k, n]`; stored `[k, m]` /
/// `[n, k]` when transposed. Covers `bgemm_{nn,nt,tn}`, `polar_gram` (`nt`),
/// `polar_poly`, `ro_logits`, and `krig_dist` by schedule.
pub fn bgemm(trans_a: bool, trans_b: bool, accum: bool, sched: TileSchedule) -> KernelSpec {
    let (b, m, n, k) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    let lhs = if trans_a {
        Shape::BatchedMat(b, k, m)
    } else {
        Shape::BatchedMat(b, m, k)
    };
    let rhs = if trans_b {
        Shape::BatchedMat(b, n, k)
    } else {
        Shape::BatchedMat(b, k, n)
    };
    let out_shape = Shape::BatchedMat(b, m, n);
    let out = if accum {
        rw("out", out_shape)
    } else {
        wr("out", out_shape)
    };
    KernelSpec {
        name: gemm_name(trans_a, trans_b, accum),
        dims: vec!["batch", "m", "n", "k"],
        bufs: vec![rd("lhs", lhs), rd("rhs", rhs), out],
        scalars: vec![sp("alpha")],
        schedule: sched,
        pattern: Pattern::Gemm {
            m,
            n,
            k,
            batch: b,
            trans_a,
            trans_b,
            accum,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: Some(0),
            epilogue: None,
        },
    }
}

/// Zero-atomic CSR accumulation `dst[r, tok] += scale * sum_{p in slot}
/// src[rows[p], r]` (`boep_lbl_accum`, `gumbel_delta`, routed MoE combine).
pub fn lbl_accum() -> KernelSpec {
    let (w, v, s, t, q) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
    );
    KernelSpec {
        name: "lbl_accum",
        dims: vec!["width", "vocab", "slots", "tokens", "pairs"],
        bufs: vec![
            rw("dst", Shape::Mat(w, v)),
            ru("uniq", Shape::Vec(s)),
            rd("src", Shape::Mat(t, w)),
            ru("off", Shape::Vec(s)),
            ru("cnt", Shape::Vec(s)),
            ru("rows", Shape::Vec(q)),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::CsrAccum {
            slots: s,
            width: w,
            vocab: v,
            dst_buf: 0,
            uniq_buf: 1,
            src_buf: 2,
            off_buf: 3,
            cnt_buf: 4,
            rows_buf: 5,
            scale_param: 0,
        },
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
            causal,
            q_buf: 0,
            k_buf: 1,
            v_buf: 2,
            out_buf: 3,
        },
    }
}

/// Zero-atomic grouped/ragged MoE GEMM (`for p in off[e]..off[e+1]`):
/// `C[p, j] = (accum ? C[p, j] : 0) + alpha * sum_l A[tok[p], l] * op(B[e])[l,
/// j]`.
pub fn ragged_gemm(trans_b: bool, accum: bool, mut sched: TileSchedule) -> KernelSpec {
    if sched.bk == 0 {
        sched.bk = 16;
    }
    let (e, ep1, r, t, n, k) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
        Dim::Var(5),
    );
    let b_shape = if trans_b {
        Shape::BatchedMat(e, n, k)
    } else {
        Shape::BatchedMat(e, k, n)
    };
    let c_shape = Shape::Mat(t, n);
    let out = if accum {
        rw("out", c_shape)
    } else {
        wr("out", c_shape)
    };
    KernelSpec {
        name: match (trans_b, accum) {
            (false, false) => "ragged_gemm_nn",
            (true, false) => "ragged_gemm_nt",
            (false, true) => "ragged_gemm_nn_acc",
            (true, true) => "ragged_gemm_nt_acc",
        },
        dims: vec!["experts", "experts_p1", "rows", "tokens", "n", "k"],
        bufs: vec![
            rd("lhs", Shape::Mat(r, k)),
            rd("rhs", b_shape),
            out,
            ru("off", Shape::Vec(ep1)),
            ru("tok", Shape::Vec(t)),
        ],
        scalars: vec![sp("alpha")],
        schedule: sched,
        pattern: Pattern::RaggedGemm {
            experts: e,
            tokens: t,
            n,
            k,
            trans_b,
            accum,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            off_buf: 3,
            tok_buf: 4,
            alpha_param: Some(0),
        },
    }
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
            causal,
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

/// Heteroscedastic Gaussian NLL head for continuous / financial foundational
/// models: `var = max(exp(log_var), var_floor)`,
/// `loss = 0.5 * (log(var) + (y - mu)^2 / var)`.
pub fn gaussian_nll() -> KernelSpec {
    let err = Expr::sub(Expr::mat(2), Expr::mat(0));
    let var = Expr::max(Expr::un(UnOp::Exp, Expr::mat(1)), p(0));
    let loss = Expr::mul(
        c(0.5),
        Expr::add(
            Expr::un(UnOp::Log, var.clone()),
            Expr::div(Expr::mul(err.clone(), err), var),
        ),
    );
    KernelSpec {
        name: "gaussian_nll",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("mu", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("log_var", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("target", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("loss", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("var_floor")],
        schedule: TileSchedule::vectorized(256, 4, 1),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(3, loss)],
        },
    }
}

/// Quantile pinball loss head for financial / probabilistic forecasting:
/// `e = y - pred`, `loss = max(q * e, (q - 1) * e)` with per-column quantile
/// `q[n]`.
pub fn pinball_loss() -> KernelSpec {
    let err = Expr::sub(Expr::mat(1), Expr::mat(0));
    let q = Expr::mat(2);
    let pos = Expr::mul(q.clone(), err.clone());
    let neg = Expr::mul(Expr::sub(q, c(1.0)), err);
    KernelSpec {
        name: "pinball_loss",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("pred", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("target", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("quantile", Shape::Vec(Dim::Var(1))),
            wr("loss", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::vectorized(256, 4, 1),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(3, Expr::max(pos, neg))],
        },
    }
}

/// Smooth Huber regression head (`delta = p(0)`):
/// `|e| <= delta ? 0.5 * e^2 : delta * (|e| - 0.5 * delta)`.
pub fn huber_loss() -> KernelSpec {
    let err = Expr::sub(Expr::mat(1), Expr::mat(0));
    let ae = Expr::un(UnOp::Abs, err.clone());
    let quad = Expr::mul(c(0.5), Expr::mul(err.clone(), err));
    let lin = Expr::mul(p(0), Expr::sub(ae.clone(), Expr::mul(c(0.5), p(0))));
    let cond = Expr::sub(p(0), ae);
    KernelSpec {
        name: "huber_loss",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("pred", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("target", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("loss", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("delta")],
        schedule: TileSchedule::vectorized(256, 4, 1),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(2, Expr::sel(cond, quad, lin))],
        },
    }
}

/// Embedding table gather using indexed `Expr::Load`:
/// `out[row, col] = table[ids[row] * dim + col]`.
pub fn embed_gather() -> KernelSpec {
    let (rows, dim, vocab) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    let idx = Expr::fma(Expr::load(1, Expr::Row), Expr::dim(dim), Expr::Col);
    KernelSpec {
        name: "embed_gather",
        dims: vec!["rows", "dim", "vocab"],
        bufs: vec![
            rd("table", Shape::Mat(vocab, dim)),
            ru("ids", Shape::Vec(rows)),
            wr("out", Shape::Mat(rows, dim)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::vectorized(256, 4, 1),
        pattern: Pattern::Map {
            rows,
            cols: dim,
            stores: vec![(2, Expr::load(0, idx))],
        },
    }
}

/// Fused batched GEMM + residual bias add + scale + ReLU epilogue via
/// `Expr::Acc`: `out[b, i, j] = max(((lhs @ rhs)[b, i, j] + bias[j]) * scale,
/// 0)`.
pub fn gemm_epilogue(sched: TileSchedule) -> KernelSpec {
    let (b, m, n, k) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    let ep = Expr::max(
        Expr::mul(Expr::add(Expr::acc(), Expr::mat(2)), p(0)),
        c(0.0),
    );
    KernelSpec {
        name: "gemm_epilogue",
        dims: vec!["batch", "m", "n", "k"],
        bufs: vec![
            rd("lhs", Shape::BatchedMat(b, m, k)),
            rd("rhs", Shape::BatchedMat(b, k, n)),
            rd("bias", Shape::Vec(n)),
            wr("out", Shape::BatchedMat(b, m, n)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::Gemm {
            m,
            n,
            k,
            batch: b,
            trans_a: false,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 3,
            alpha_param: None,
            epilogue: Some(ep),
        },
    }
}

/// Simultaneous `(sum, sum_sq)` multi-accumulator reduction over the `reduce`
/// axis of `[outer, reduce, inner]` (`0` FP atomics).
pub fn axis_stats() -> KernelSpec {
    let (outer, reduce, inner) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    KernelSpec {
        name: "axis_stats",
        dims: vec!["outer", "reduce", "inner"],
        bufs: vec![
            rd("x", Shape::BatchedMat(outer, reduce, inner)),
            wr("sum", Shape::Mat(outer, inner)),
            wr("sum_sq", Shape::Mat(outer, inner)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops: vec![ReduceOp::Sum, ReduceOp::Sum],
            map_in: vec![Expr::buf(0), Expr::mul(Expr::buf(0), Expr::buf(0))],
            out_bufs: vec![1, 2],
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
            causal,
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

/// Natural-precision Pólya–Gamma belief update (`BayesOp.lean` §5 `nat_step`,
/// `nat_bal`; Polson, Scott, & Windle 2013) on `[m, n]` weights with column
/// precision `prec_ema[n]`:
/// `msg = beta * msg_in + (1 - beta) * scale * grad`, `s0 = msg / (ridge +
/// prec)`, `s = s0 / sqrt(s0^2 / 16 + 1)`, `master = master_in * (1 - rate *
/// decay) - rate * s`.
pub fn polya_gamma() -> KernelSpec {
    let mut spec = polya_step();
    spec.name = "polya_gamma";
    spec
}

/// Exact Pólya–Gamma secant precision (`BayesOp.lean` §5 `pgPrec`,
/// `pgPrec_pos`, `pgPrec_le_quarter`): `pg(psi) = tanh(psi / 2) / (2 * psi)`
/// for `|psi| > 5e-2`, with exact FP32 Taylor limit `1/4 - psi^2 / 48` near
/// zero (truncation error `< 1.3e-8 < 0.5 ULP`, avoiding FP32 cancellation).
pub fn polya_prec() -> KernelSpec {
    let psi = Expr::mat(0);
    let abs_psi = Expr::un(UnOp::Abs, psi.clone());
    let small = Expr::sub(
        c(0.25),
        Expr::mul(Expr::mul(psi.clone(), psi.clone()), c(1.0 / 48.0)),
    );
    let denom = Expr::max(Expr::mul(c(2.0), abs_psi.clone()), c(1.0e-6));
    let exact = Expr::div(
        Expr::un(UnOp::Tanh, Expr::mul(c(0.5), abs_psi.clone())),
        denom,
    );
    let pg = Expr::sel(Expr::sub(abs_psi, c(5.0e-2)), exact, small);
    KernelSpec {
        name: "polya_prec",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("psi", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("prec", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(1, pg)],
        },
    }
}

/// Exact zero-atomic tangent RMSNorm pullback:
/// `ir = rsqrt(ss * inv_n + eps)`, `u = x * ir`,
/// `dot = sum_c (dx * w * u)`, `dm = ir * (w * dx - (dot * inv_n) * u)`.
pub fn rms_tangent() -> KernelSpec {
    let ir = Expr::un(UnOp::Rsqrt, Expr::fma(Expr::mat(3), p(0), p(1)));
    let u = Expr::mul(Expr::mat(0), ir.clone());
    let w_dx = Expr::mul(Expr::mat(1), Expr::mat(2));
    let map_in = Expr::mul(w_dx.clone(), u.clone());
    let corr = Expr::mul(Expr::RedVal, p(0));
    let dm = Expr::mul(ir, Expr::sub(w_dx, Expr::mul(corr, u)));
    KernelSpec {
        name: "rms_tangent",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("w", Shape::Vec(Dim::Var(1))),
            rd("dx", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("ss", Shape::Vec(Dim::Var(0))),
            wr("dot", Shape::Vec(Dim::Var(0))),
            wr("dm", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("inv_n"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Sum,
            map_in,
            out_buf: 4,
            post: vec![(5, dm)],
        },
    }
}

/// `[Li24]` left-Lie SPD congruence factor on `[n, n]`:
/// `sv = 0.5 * (s[r, c] + s[c, r])`, `m[r, c] = I[r, c] - alpha * (sv - I[r,
/// c])`.
pub fn spd_congruence() -> KernelSpec {
    let s_t = Expr::load(0, Expr::fma(Expr::Col, Expr::dim(Dim::Var(0)), Expr::Row));
    let sv = Expr::mul(c(0.5), Expr::add(Expr::mat(0), s_t));
    let eye = Expr::IsDiag;
    let factor = Expr::sub(eye.clone(), Expr::mul(p(0), Expr::sub(sv, eye)));
    KernelSpec {
        name: "spd_congruence",
        dims: vec!["n"],
        bufs: vec![
            rd("s", Shape::Mat(Dim::Var(0), Dim::Var(0))),
            wr("m", Shape::Mat(Dim::Var(0), Dim::Var(0))),
        ],
        scalars: vec![sp("alpha")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(0),
            stores: vec![(1, factor)],
        },
    }
}

/// Symmetrized row `L1` norm (`sum_c |0.5 * (s[r, c] + s[c, r])|`) for
/// Gershgorin / `||S||_inf` left-Lie step certification.
pub fn spd_rownorm() -> KernelSpec {
    let s_t = Expr::load(0, Expr::fma(Expr::Col, Expr::dim(Dim::Var(0)), Expr::Row));
    let sv = Expr::mul(c(0.5), Expr::add(Expr::mat(0), s_t));
    KernelSpec {
        name: "spd_rownorm",
        dims: vec!["n"],
        bufs: vec![
            rd("s", Shape::Mat(Dim::Var(0), Dim::Var(0))),
            wr("row_l1", Shape::Vec(Dim::Var(0))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(0),
            op: ReduceOp::Sum,
            map_in: Expr::un(UnOp::Abs, sv),
            out_buf: 1,
            post: Vec::new(),
        },
    }
}

/// Conditional `2 x 2` ridge-regularized quantile-cell Bayesian inversion
/// solver (`BayesOp.lean` §3 `cell_id`, `cell_err`, `cell_unblind`,
/// `cell_gen`) over `[m, n]` (`cells x channels`) sufficient moments.
pub fn quantile_solve() -> KernelSpec {
    let cnt = Expr::mat(0);
    let inv_c = Expr::div(c(1.0), Expr::max(cnt.clone(), c(1.0)));
    let ma = Expr::mul(Expr::mat(1), inv_c.clone());
    let mb = Expr::mul(Expr::mat(2), inv_c.clone());
    let mz = Expr::mul(Expr::mat(3), inv_c);
    let reg = Expr::mul(Expr::max(p(0), c(1.0e-5)), cnt.clone());
    let ia = Expr::max(Expr::mat(9), c(1.0e-4));
    let ib = Expr::max(Expr::mat(10), c(1.0e-4));
    let vaa = Expr::add(
        Expr::max(
            Expr::sub(
                Expr::mat(4),
                Expr::mul(cnt.clone(), Expr::mul(ma.clone(), ma.clone())),
            ),
            c(0.0),
        ),
        Expr::div(reg.clone(), Expr::mul(ia.clone(), ia)),
    );
    let vab = Expr::sub(
        Expr::mat(5),
        Expr::mul(cnt.clone(), Expr::mul(ma.clone(), mb.clone())),
    );
    let vbb = Expr::add(
        Expr::max(
            Expr::sub(
                Expr::mat(6),
                Expr::mul(cnt.clone(), Expr::mul(mb.clone(), mb.clone())),
            ),
            c(0.0),
        ),
        Expr::div(reg, Expr::mul(ib.clone(), ib)),
    );
    let vaz = Expr::sub(
        Expr::mat(7),
        Expr::mul(cnt.clone(), Expr::mul(ma, mz.clone())),
    );
    let vbz = Expr::sub(Expr::mat(8), Expr::mul(cnt.clone(), Expr::mul(mb, mz)));
    let det = Expr::sub(
        Expr::mul(vaa.clone(), vbb.clone()),
        Expr::mul(vab.clone(), vab.clone()),
    );
    let safe_det = Expr::max(det.clone(), c(1.0e-18));
    let raw_a = Expr::div(
        Expr::sub(
            Expr::mul(vbb, vaz.clone()),
            Expr::mul(vab.clone(), vbz.clone()),
        ),
        safe_det.clone(),
    );
    let raw_b = Expr::div(
        Expr::sub(Expr::mul(vaa, vbz), Expr::mul(vab, vaz)),
        safe_det,
    );
    let clamp8 = |x: Expr| Expr::bin(BinOp::Min, Expr::max(x, c(-8.0)), c(8.0));
    let gate_cnt = Expr::sub(cnt, c(2.5));
    let gate_det = Expr::sub(det, c(1.0e-18));
    let beta_a = Expr::sel(
        gate_cnt.clone(),
        Expr::sel(gate_det.clone(), clamp8(raw_a), c(0.0)),
        c(0.0),
    );
    let beta_b = Expr::sel(gate_cnt, Expr::sel(gate_det, clamp8(raw_b), c(0.0)), c(0.0));
    KernelSpec {
        name: "quantile_solve",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("cnt", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("sa", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("sb", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("sz", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("saa", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("sab", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("sbb", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("saz", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("sbz", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("inv_a", Shape::Vec(Dim::Var(1))),
            rd("inv_b", Shape::Vec(Dim::Var(1))),
            wr("beta_a", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("beta_b", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("ridge")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(11, beta_a), (12, beta_b)],
        },
    }
}

/// Conditional quantile-cell Bayesian credit pullback (`BayesOp.lean` §3):
/// `(da[r, c], db[r, c]) = (rz[r, c] * beta_a[cell[r, c], c], rz[r, c] *
/// beta_b[cell[r, c], c])`.
pub fn quantile_pull() -> KernelSpec {
    let cells = Dim::Var(2);
    let slot = Expr::fma(Expr::mat(1), Expr::dim(Dim::Var(1)), Expr::Col);
    let da = Expr::mul(Expr::mat(0), Expr::load(2, slot.clone()));
    let db = Expr::mul(Expr::mat(0), Expr::load(3, slot));
    KernelSpec {
        name: "quantile_pull",
        dims: vec!["m", "n", "cells"],
        bufs: vec![
            rd("rz", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            ru("cell_idx", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("beta_a", Shape::Mat(cells, Dim::Var(1))),
            rd("beta_b", Shape::Mat(cells, Dim::Var(1))),
            wr("da", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("db", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(4, da), (5, db)],
        },
    }
}

/// Exact per-row cross-entropy negative log-likelihood:
/// `nll[r] = lse[r] - logits[r, labels[r]]`.
pub fn nll_loss() -> KernelSpec {
    let idx = Expr::fma(Expr::Row, Expr::dim(Dim::Var(1)), Expr::mat(2));
    let nll = Expr::sub(Expr::mat(1), Expr::load(0, idx));
    KernelSpec {
        name: "nll_loss",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("logits", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("lse", Shape::Vec(Dim::Var(0))),
            ru("labels", Shape::Vec(Dim::Var(0))),
            wr("nll", Shape::Vec(Dim::Var(0))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Lit(1),
            stores: vec![(3, nll)],
        },
    }
}

/// Exact softmax cross-entropy residual scaled by `scale` (`1 / m`):
/// `delta[r, c] = scale * (exp(logits[r, c] - lse[r]) - (c == labels[r] ? 1 :
/// 0))`.
pub fn softmax_delta() -> KernelSpec {
    let prob = Expr::un(UnOp::Exp, Expr::sub(Expr::mat(0), Expr::mat(1)));
    let diff = Expr::un(UnOp::Abs, Expr::sub(Expr::Col, Expr::mat(2)));
    let is_tgt = Expr::sel(Expr::sub(c(0.5), diff), c(1.0), c(0.0));
    let delta = Expr::mul(p(0), Expr::sub(prob, is_tgt));
    KernelSpec {
        name: "softmax_delta",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("logits", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("lse", Shape::Vec(Dim::Var(0))),
            ru("labels", Shape::Vec(Dim::Var(0))),
            wr("delta", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(3, delta)],
        },
    }
}

/// Zero-atomic GQA causal EM attention posterior credit (`ForwardCredit.lean`
/// §6 `em_credit`, `causal_split`).
pub fn em_credit(causal: bool, sched: TileSchedule) -> KernelSpec {
    let mut spec = sparse_pull(causal, sched);
    spec.name = if causal {
        "em_credit_causal"
    } else {
        "em_credit"
    };
    spec
}

/// Batched FP16×FP16 → FP32 TensorOps GEMM (`KaczOperator` FP16 pullbacks and
/// gradient accumulations): `out[b] = (accum ? out[b] : 0) + op(lhs[b]) @
/// op(rhs[b])`.
/// Batched GEMM with lower-precision operands (`dt`, e.g. `F16` or `Bf16`) and
/// `F32` accumulator output (`alpha = 1.0`).
pub fn bgemm_dtype(
    dt: DType,
    trans_a: bool,
    trans_b: bool,
    accum: bool,
    sched: TileSchedule,
) -> KernelSpec {
    let mut spec = bgemm(trans_a, trans_b, accum, sched);
    spec.name = match (dt, trans_a, trans_b, accum) {
        (DType::Bf16, false, false, false) => "bgemm_nn_bf16",
        (DType::Bf16, false, true, false) => "bgemm_nt_bf16",
        (DType::Bf16, true, false, false) => "bgemm_tn_bf16",
        (DType::Bf16, true, true, false) => "bgemm_tt_bf16",
        (DType::Bf16, false, false, true) => "bgemm_nn_bf16_acc",
        (DType::Bf16, false, true, true) => "bgemm_nt_bf16_acc",
        (DType::Bf16, true, false, true) => "bgemm_tn_bf16_acc",
        (DType::Bf16, true, true, true) => "bgemm_tt_bf16_acc",
        (_, false, false, false) => "bgemm_nn_h16",
        (_, false, true, false) => "bgemm_nt_h16",
        (_, true, false, false) => "bgemm_tn_h16",
        (_, true, true, false) => "bgemm_tt_h16",
        (_, false, false, true) => "bgemm_nn_h16_acc",
        (_, false, true, true) => "bgemm_nt_h16_acc",
        (_, true, false, true) => "bgemm_tn_h16_acc",
        (_, true, true, true) => "bgemm_tt_h16_acc",
    };
    spec.bufs[0].dtype = dt;
    spec.bufs[1].dtype = dt;
    spec.scalars.clear();
    if let Pattern::Gemm { alpha_param, .. } = &mut spec.pattern {
        *alpha_param = None;
    }
    spec
}

/// FP16-operand TensorCore / Metal4-TensorOps batched GEMM (`F32` accumulator,
/// `alpha = 1.0`).
pub fn bgemm_half(trans_a: bool, trans_b: bool, accum: bool, sched: TileSchedule) -> KernelSpec {
    bgemm_dtype(DType::F16, trans_a, trans_b, accum, sched)
}

/// BF16-operand TensorCore batched GEMM (`F32` accumulator, `alpha = 1.0`).
pub fn bgemm_bf16(trans_a: bool, trans_b: bool, accum: bool, sched: TileSchedule) -> KernelSpec {
    bgemm_dtype(DType::Bf16, trans_a, trans_b, accum, sched)
}

/// Deterministic zero-atomic split-K `NT` GEMM (`out[s] = lhs[:, k0..k1] @
/// rhs[:, k0..k1]^T`) for tall-K contractions (`K >> M, N`) so each split keeps
/// its active `B` slice inside on-chip L2/SLC cache.
pub fn bgemm_splitk(dt: DType, sched: TileSchedule) -> KernelSpec {
    let (s, m, n, k) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    let name = match dt {
        DType::Bf16 => "bgemm_sk_bf16",
        _ => "bgemm_sk_h16",
    };
    KernelSpec {
        name,
        dims: vec!["splits", "m", "n", "k"],
        bufs: vec![
            buf("lhs", dt, Shape::Mat(m, k), Access::Read),
            buf("rhs", dt, Shape::Mat(n, k), Access::Read),
            wr("out", Shape::BatchedMat(s, m, n)),
        ],
        scalars: Vec::new(),
        schedule: sched,
        pattern: Pattern::Gemm {
            m,
            n,
            k,
            batch: s,
            trans_a: false,
            trans_b: true,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: None,
            epilogue: None,
        },
    }
}

/// Deterministic zero-atomic split-K partial reduction (`out[j] = sum_s
/// part[s, j]`) paired with [`bgemm_splitk`].
pub fn splitk_sum() -> KernelSpec {
    let (splits, inner) = (Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "splitk_sum",
        dims: vec!["splits", "inner"],
        bufs: vec![
            rd("part", Shape::BatchedMat(Dim::Lit(1), splits, inner)),
            wr("out", Shape::Mat(Dim::Lit(1), inner)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::vectorized(256, 4, 1),
        pattern: Pattern::AxisReduce {
            outer: Dim::Lit(1),
            reduce: splits,
            inner,
            ops: vec![ReduceOp::Sum],
            map_in: vec![Expr::buf(0)],
            out_bufs: vec![1],
        },
    }
}

/// Elementwise `F32 -> dt` cast kernel (`dt` in `{F16, Bf16}`).
pub fn cast_dtype(dt: DType) -> KernelSpec {
    let name = match dt {
        DType::Bf16 => "cast_bf16",
        _ => "cast_f16",
    };
    let store_expr = if dt == DType::F16 {
        Expr::un(UnOp::ToF16, Expr::mat(0))
    } else {
        Expr::mat(0)
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            rd("src", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            buf(
                "dst",
                dt,
                Shape::Mat(Dim::Var(0), Dim::Var(1)),
                Access::Write,
            ),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::vectorized(256, 4, 1),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(1, store_expr)],
        },
    }
}

/// Elementwise `F32 -> dt` cast kernel with `[m, n] -> [n, m]` matrix
/// transpose so K-strided `TN`/`NN` GEMM inputs feed Metal 4's K-contiguous
/// `NT` fast path with zero extra memory passes.
pub fn cast_trans(dt: DType) -> KernelSpec {
    let name = match dt {
        DType::Bf16 => "cast_bf16_t",
        _ => "cast_f16_t",
    };
    let idx = Expr::fma(Expr::Col, Expr::dim(Dim::Var(1)), Expr::Row);
    let load = Expr::load(0, idx);
    let store_expr = if dt == DType::F16 {
        Expr::un(UnOp::ToF16, load)
    } else {
        load
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            rd("src", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            buf(
                "dst",
                dt,
                Shape::Mat(Dim::Var(1), Dim::Var(0)),
                Access::Write,
            ),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(1),
            cols: Dim::Var(0),
            stores: vec![(1, store_expr)],
        },
    }
}

/// Elementwise `F32 -> F16` cast kernel.
pub fn cast_f16() -> KernelSpec {
    cast_dtype(DType::F16)
}

/// Elementwise `F32 -> Bf16` cast kernel.
pub fn cast_bf16() -> KernelSpec {
    cast_dtype(DType::Bf16)
}

/// Single-TG / single-CTA fused SRAM `[Li24]` left-Lie SPD whitener and inverse
/// for small matrices (`dim <= 32`, `LogCov.lie_spd`, `lie_below`, `lie_above`,
/// `spd_min_bound`): writes `q ≈ S^{-1/2}` and `inv = q^T q ⪯ S^{-1}` in one
/// launch with zero global DRAM roundtrips.
pub fn spd_tiny(mut sched: TileSchedule) -> KernelSpec {
    sched.threads = 128;
    sched.sg = 4;
    sched.bm = 32;
    sched.bn = 32;
    let (b, d, s) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    let mat = Shape::BatchedMat(b, d, d);
    KernelSpec {
        name: "spd_tiny",
        dims: vec!["batch", "dim", "steps"],
        bufs: vec![rd("g", mat), wr("q", mat), wr("inv", mat)],
        scalars: vec![sp("ridge"), sp("tol")],
        schedule: sched,
        pattern: Pattern::SmallSpd {
            batch: b,
            dim: d,
            steps: s,
            g_buf: 0,
            q_buf: 1,
            inv_buf: 2,
            ridge_param: 0,
            tol_param: 1,
        },
    }
}

/// All canonical kernels.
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
            causal,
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
        schedule: TileSchedule::default(),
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

/// Segmented reduction of a flat buffer over ragged ranges
/// `off[s] .. off[s + 1]` (`segments_p1 = segments + 1` and `total` are
/// env-supplied dims, mirroring `ragged_gemm`'s `experts_p1`).
pub fn segment_reduce(op: ReduceOp) -> KernelSpec {
    let (sg, sgp1, ln, tot) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    KernelSpec {
        name: match op {
            ReduceOp::Sum => "segment_sum",
            ReduceOp::Max => "segment_max",
            ReduceOp::Min => "segment_min",
        },
        dims: vec!["segments", "segments_p1", "lane", "total"],
        bufs: vec![
            rd("x", Shape::Vec(tot)),
            ru("off", Shape::Vec(sgp1)),
            wr("out", Shape::Vec(sg)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::SegmentReduce {
            segments: sg,
            lane: ln,
            op,
            map_in: Expr::BufElem(0),
            off_buf: 1,
            out_buf: 2,
        },
    }
}

/// Linear recurrence scan `h_t = a_t * h_{t-1} + b_t` storing every step
/// (`a = 1` degenerates to cumulative sum from `h0`). SSM selective-scan
/// and decay-filter shape; `a`/`b` materialized by upstream kernels.
pub fn scan_lin() -> KernelSpec {
    let (r, t, l) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    KernelSpec {
        name: "scan_lin",
        dims: vec!["rows", "steps", "lane"],
        bufs: vec![
            rd("a", Shape::BatchedMat(r, t, l)),
            rd("b", Shape::BatchedMat(r, t, l)),
            rd("h0", Shape::Mat(r, l)),
            wr("out", Shape::BatchedMat(r, t, l)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Scan {
            rows: r,
            steps: t,
            lane: l,
            a_buf: 0,
            b_buf: 1,
            h_buf: 2,
            out_buf: 3,
        },
    }
}

/// Diffusion embed blend (stage 1 of 3): `tmp[r, l] = alpha_r *
/// Wemb[clamp(tok_r), l] + (1 - alpha_r) * mask[l]`. Host contract:
/// `alpha_r = 0` for MASK tokens (device semantics), so the clamped
/// gather never contributes. Mirrors the hand-written
/// `diffusion_embed` device kernel.
pub fn diff_blend() -> KernelSpec {
    let (r, w, v) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    let tok = Expr::load(0, Expr::Row);
    let clamped = Expr::bin(BinOp::Min, tok, Expr::sub(Expr::dim(v), c(1.0)));
    let alpha = Expr::load(1, Expr::Row);
    let wv = Expr::load(2, Expr::fma(clamped, Expr::dim(w), Expr::Col));
    let mv = Expr::load(3, Expr::Col);
    let expr = Expr::fma(wv, alpha.clone(), Expr::mul(Expr::sub(c(1.0), alpha), mv));
    KernelSpec {
        name: "diff_blend",
        dims: vec!["rows", "width", "vocab"],
        bufs: vec![
            ru("tok", Shape::Vec(r)),
            rd("alpha", Shape::Vec(r)),
            rd("wemb", Shape::Mat(v, w)),
            rd("mask", Shape::Vec(w)),
            wr("tmp", Shape::Mat(r, w)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: w,
            stores: vec![(4, expr)],
        },
    }
}

/// Diffusion embed scale (stage 2 of 3): per-row RMS gate
/// `0.02 / sqrt(mean(tmp^2) + 1e-6)` when `0 < alpha < 1`, else `1`.
pub fn diff_scale() -> KernelSpec {
    let (r, w) = (Dim::Var(0), Dim::Var(1));
    let m = Expr::mat(0);
    let alpha = Expr::load(1, Expr::Row);
    let s0 = Expr::div(
        c(0.02),
        Expr::un(
            UnOp::Sqrt,
            Expr::add(Expr::div(Expr::RedVal, Expr::dim(w)), c(1.0e-6)),
        ),
    );
    let gated = Expr::sel(Expr::sub(c(1.0), alpha.clone()), s0, c(1.0));
    let scale = Expr::sel(alpha, gated, c(1.0));
    KernelSpec {
        name: "diff_scale",
        dims: vec!["rows", "width"],
        bufs: vec![
            rd("tmp", Shape::Mat(r, w)),
            rd("alpha", Shape::Vec(r)),
            wr("scale", Shape::Vec(r)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: r,
            cols: w,
            op: ReduceOp::Sum,
            map_in: Expr::mul(m.clone(), m),
            out_buf: 2,
            post: vec![(2, scale)],
        },
    }
}

/// Diffusion embed apply (stage 3 of 3): `out = tmp * scale_r` (the gate
/// lives in `scale_r = 1` outside the open interval, matching the device
/// kernel's conditional rescale).
pub fn diff_apply() -> KernelSpec {
    let (r, w) = (Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "diff_apply",
        dims: vec!["rows", "width"],
        bufs: vec![
            rd("tmp", Shape::Mat(r, w)),
            rd("scale", Shape::Vec(r)),
            wr("out", Shape::Mat(r, w)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: w,
            stores: vec![(2, Expr::mul(Expr::mat(0), Expr::load(1, Expr::Row)))],
        },
    }
}

/// Row maximum of diffusion logits (sample stage 1 of 4).
pub fn diff_max() -> KernelSpec {
    let (r, v) = (Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "diff_max",
        dims: vec!["rows", "vocab"],
        bufs: vec![rd("logits", Shape::Mat(r, v)), wr("maxb", Shape::Vec(r))],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: r,
            cols: v,
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: Vec::new(),
        },
    }
}

/// Gumbel score map (sample stage 2 of 4): `(logit - max) / T -
/// ln(-ln(u))` when `T > 0`, else the raw logit (greedy). `noise` holds
/// host-drawn uniforms `u` from the splitmix64 stream (the f32 `Expr`
/// language has no integer hash); the Gumbel transform runs on-device so
/// sampling decisions match the legacy device kernel bitwise.
pub fn diff_score() -> KernelSpec {
    let (r, v) = (Dim::Var(0), Dim::Var(1));
    let t = Expr::param(0);
    let mx = Expr::load(1, Expr::Row);
    let z = Expr::div(Expr::sub(Expr::mat(0), mx), t.clone());
    let u = Expr::mat(2);
    let gumbel = Expr::un(
        UnOp::Neg,
        Expr::un(UnOp::Log, Expr::un(UnOp::Neg, Expr::un(UnOp::Log, u))),
    );
    KernelSpec {
        name: "diff_score",
        dims: vec!["rows", "vocab"],
        bufs: vec![
            rd("logits", Shape::Mat(r, v)),
            rd("maxb", Shape::Vec(r)),
            rd("noise", Shape::Mat(r, v)),
            wr("score", Shape::Mat(r, v)),
        ],
        scalars: vec![sp("temp")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: v,
            stores: vec![(3, Expr::sel(t, Expr::add(z, gumbel), Expr::mat(0)))],
        },
    }
}

/// Softmax denominator (sample stage 3 of 4): `sum_v exp((logit - max)/T)`.
/// Contract: `T > 0` (host skips this stage at `T = 0`, confidence = 1).
pub fn diff_sum() -> KernelSpec {
    let (r, v) = (Dim::Var(0), Dim::Var(1));
    let mx = Expr::load(1, Expr::Row);
    let z = Expr::div(Expr::sub(Expr::mat(0), mx), Expr::param(0));
    KernelSpec {
        name: "diff_sum",
        dims: vec!["rows", "vocab"],
        bufs: vec![
            rd("logits", Shape::Mat(r, v)),
            rd("maxb", Shape::Vec(r)),
            wr("total", Shape::Vec(r)),
        ],
        scalars: vec![sp("temp")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: r,
            cols: v,
            op: ReduceOp::Sum,
            map_in: Expr::un(UnOp::Exp, z),
            out_buf: 2,
            post: Vec::new(),
        },
    }
}

/// Chosen-token confidence (sample stage 4 of 4): softmax probability of
/// the picked token, `1` at `T = 0`. `pick` is the TopK index buffer
/// (F32, exact below 2^24).
pub fn diff_prob() -> KernelSpec {
    let (r, v) = (Dim::Var(0), Dim::Var(1));
    let t = Expr::param(0);
    let chosen = Expr::load(3, Expr::Row);
    let lg = Expr::load(0, Expr::fma(Expr::Row, Expr::dim(v), chosen));
    let mx = Expr::load(1, Expr::Row);
    let tot = Expr::load(2, Expr::Row);
    let p = Expr::div(
        Expr::un(UnOp::Exp, Expr::div(Expr::sub(lg, mx), t.clone())),
        tot,
    );
    KernelSpec {
        name: "diff_prob",
        dims: vec!["rows", "vocab"],
        bufs: vec![
            rd("logits", Shape::Mat(r, v)),
            rd("maxb", Shape::Vec(r)),
            rd("total", Shape::Vec(r)),
            rd("pick", Shape::Vec(r)),
            wr("conf", Shape::Vec(r)),
        ],
        scalars: vec![sp("temp")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: Dim::Lit(1),
            stores: vec![(4, Expr::sel(t, p, c(1.0)))],
        },
    }
}

/// Head-pooled projection stage 1 of 3: `pooled = qkv @ selector` where
/// the host-materialized selector `[hd, d]` sums head slices.
pub fn diff_pool() -> KernelSpec {
    let (r, hd, d) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    KernelSpec {
        name: "diff_pool",
        dims: vec!["rows", "hd", "d"],
        bufs: vec![
            rd("qkv", Shape::Mat(r, hd)),
            rd("sel", Shape::Mat(hd, d)),
            wr("pooled", Shape::Mat(r, d)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Gemm {
            m: r,
            n: d,
            k: hd,
            batch: Dim::Lit(1),
            trans_a: false,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: None,
            epilogue: None,
        },
    }
}

/// Head-pooled projection stage 2 of 3: `value = pooled @ W`.
pub fn diff_proj() -> KernelSpec {
    let (r, d) = (Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "diff_proj",
        dims: vec!["rows", "d"],
        bufs: vec![
            rd("pooled", Shape::Mat(r, d)),
            rd("w", Shape::Mat(d, d)),
            wr("value", Shape::Mat(r, d)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Gemm {
            m: r,
            n: d,
            k: d,
            batch: Dim::Lit(1),
            trans_a: false,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: None,
            epilogue: None,
        },
    }
}

/// Head-pooled projection stage 3 of 3: scatter `value` into head 0,
/// zeros elsewhere (mirrors the device kernel's index projection).
pub fn diff_scatter() -> KernelSpec {
    let (r, hd, d) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    let q = Expr::div(Expr::Col, Expr::dim(d));
    let rem = Expr::sub(Expr::Col, Expr::mul(q.clone(), Expr::dim(d)));
    let idx = Expr::fma(Expr::Row, Expr::dim(d), rem);
    let expr = Expr::sel(Expr::sub(c(1.0), q), Expr::load(0, idx), c(0.0));
    KernelSpec {
        name: "diff_scatter",
        dims: vec!["rows", "hd", "d"],
        bufs: vec![rd("value", Shape::Mat(r, d)), wr("out", Shape::Mat(r, hd))],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: hd,
            stores: vec![(1, expr)],
        },
    }
}

/// Squared-distance rows for exact kNN: `dist2[qk] = sum_d (xs[qk, d] -
/// qs[qidx[qk], d])^2` over host-gathered database rows (mirrors the
/// `bo_qdist` gathering contract without ARD weighting). Selection is
/// the TopK pattern (`bo::bo_topk(false)`).
pub fn knn_dist() -> KernelSpec {
    let (qk, q, d) = (Dim::Var(0), Dim::Var(1), Dim::Var(3));
    let qi = Expr::load(2, Expr::Row);
    let qv = Expr::load(1, Expr::fma(qi, Expr::dim(d), Expr::Col));
    let diff = Expr::sub(Expr::mat(0), qv);
    KernelSpec {
        name: "knn_dist",
        dims: vec!["qk", "q", "n", "d"],
        bufs: vec![
            rd("xs", Shape::Mat(qk, d)),
            rd("qs", Shape::Mat(q, d)),
            ru("qidx", Shape::Vec(qk)),
            wr("dist", Shape::Vec(qk)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qk,
            cols: d,
            op: ReduceOp::Sum,
            map_in: Expr::mul(diff.clone(), diff),
            out_buf: 3,
            post: Vec::new(),
        },
    }
}

pub fn canonical_ops() -> Vec<KernelSpec> {
    let sched = TileSchedule::default();
    let mut ops = vec![
        axpby(),
        ftu_core(),
        ftu_half(),
        ftu_apply(),
        ftu_tau(),
        cast_f16(),
        cast_bf16(),
        polya_step(),
        polya_gamma(),
        polya_prec(),
        rms_tangent(),
        spd_congruence(),
        spd_rownorm(),
        quantile_solve(),
        quantile_pull(),
        nll_loss(),
        softmax_delta(),
        muon_mom(),
        lse_max(),
        lse_row(),
        rms_norm(),
        muon_norm(),
        gaussian_nll(),
        pinball_loss(),
        huber_loss(),
    ];
    for accum in [false, true] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            ops.push(bgemm(ta, tb, accum, sched));
        }
    }
    ops.push(lbl_accum());
    ops.push(flash_attn(false, sched));
    ops.push(flash_attn(true, sched));
    ops.push(flash_lse(true, sched));
    ops.push(flash_dot());
    ops.push(flash_pull(true, sched));
    ops.push(ragged_gemm(false, false, sched));
    ops.push(ragged_gemm(true, false, sched));
    ops.push(sparse_attn(true, sched));
    ops.push(sparse_lse(true, sched));
    ops.push(embed_gather());
    ops.push(gemm_epilogue(sched));
    ops.push(axis_stats());
    ops.push(sparse_pull(true, sched));
    ops.push(sparse_bwd(true, sched));
    ops.push(sparse_hbwd(true, sched));
    ops.push(gqa_sum());
    ops.push(segment_reduce(ReduceOp::Sum));
    ops.push(scan_lin());
    ops.push(diff_blend());
    ops.push(diff_scale());
    ops.push(diff_apply());
    ops.push(diff_max());
    ops.push(diff_score());
    ops.push(diff_sum());
    ops.push(diff_prob());
    ops.push(diff_pool());
    ops.push(diff_proj());
    ops.push(diff_scatter());
    ops.push(knn_dist());
    ops.push(em_credit(true, sched));
    ops.push(spd_tiny(sched));
    ops
}
