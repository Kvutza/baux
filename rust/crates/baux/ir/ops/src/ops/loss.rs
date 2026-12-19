//! Canonical loss heads, conditional quantile-cell Bayesian credit solvers,
//! gather/CSR accumulation, scan/segment reductions, and kNN kernels.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{
    BinOp, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, sp,
};
use super::build::{c, p, rd, ru, rw, wr};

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
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(3, delta)],
        },
    }
}

fn quantile_diag(slot: usize, mean: &Expr, cnt: &Expr, reg: Expr, inv: Expr) -> Expr {
    let sq = Expr::mul(mean.clone(), mean.clone());
    let var = Expr::max(
        Expr::sub(Expr::mat(slot), Expr::mul(cnt.clone(), sq)),
        c(0.0),
    );
    Expr::add(var, Expr::div(reg, Expr::mul(inv.clone(), inv)))
}

fn quantile_cov() -> [Expr; 6] {
    let cnt = Expr::mat(0);
    let inv_c = Expr::div(c(1.0), Expr::max(cnt.clone(), c(1.0)));
    let ma = Expr::mul(Expr::mat(1), inv_c.clone());
    let mb = Expr::mul(Expr::mat(2), inv_c.clone());
    let mz = Expr::mul(Expr::mat(3), inv_c);
    let reg = Expr::mul(Expr::max(p(0), c(1.0e-5)), cnt.clone());
    let ia = Expr::max(Expr::mat(9), c(1.0e-4));
    let ib = Expr::max(Expr::mat(10), c(1.0e-4));
    let vaa = quantile_diag(4, &ma, &cnt, reg.clone(), ia);
    let vab = Expr::sub(
        Expr::mat(5),
        Expr::mul(cnt.clone(), Expr::mul(ma.clone(), mb.clone())),
    );
    let vbb = quantile_diag(6, &mb, &cnt, reg, ib);
    let vaz = Expr::sub(
        Expr::mat(7),
        Expr::mul(cnt.clone(), Expr::mul(ma, mz.clone())),
    );
    let vbz = Expr::sub(Expr::mat(8), Expr::mul(cnt.clone(), Expr::mul(mb, mz)));
    [cnt, vaa, vab, vbb, vaz, vbz]
}

fn quantile_beta(cov: [Expr; 6]) -> (Expr, Expr) {
    let [cnt, vaa, vab, vbb, vaz, vbz] = cov;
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
    (beta_a, beta_b)
}

/// Conditional `2 x 2` ridge-regularized quantile-cell Bayesian inversion
/// solver (`BayesOp.lean` §3 `cell_id`, `cell_err`, `cell_unblind`,
/// `cell_gen`) over `[m, n]` (`cells x channels`) sufficient moments.
pub fn quantile_solve() -> KernelSpec {
    let (beta_a, beta_b) = quantile_beta(quantile_cov());
    let mat = Shape::Mat(Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "quantile_solve",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("cnt", mat),
            rd("sa", mat),
            rd("sb", mat),
            rd("sz", mat),
            rd("saa", mat),
            rd("sab", mat),
            rd("sbb", mat),
            rd("saz", mat),
            rd("sbz", mat),
            rd("inv_a", Shape::Vec(Dim::Var(1))),
            rd("inv_b", Shape::Vec(Dim::Var(1))),
            wr("beta_a", mat),
            wr("beta_b", mat),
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

/// Coalesced row-major zero-atomic CSR accumulation `dst[tok, r] += scale *
/// sum_{p in slot} src[rows[p], r]` writing contiguous `[vocab, width]` rows
/// directly without a `[width, vocab]` transpose.
pub fn row_accum() -> KernelSpec {
    let mut spec = lbl_accum();
    spec.name = "row_accum";
    spec.bufs[0].shape = Shape::Mat(Dim::Var(1), Dim::Var(0));
    spec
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
