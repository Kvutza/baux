//! Canonical ZAYA1 Compressed Convolutional Attention (CCA), Router EDA, and
//! Top-1 MoE kernel specifications.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{
    BinOp, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, sp,
};
use super::build::{c, p, rd, rw, wr};

/// ZAYA CCA stacked QKV projection: `qkvv = x @ W` with `W` columns laid
/// out `[q | k | v_current | v_delayed]` (down-projections into the
/// compressed latent, ZAYA1 CCA). One GEMM; splitting is host-side views.
pub fn cca_proj() -> KernelSpec {
    let (s, h, q) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    KernelSpec {
        name: "cca_proj",
        dims: vec!["seq", "hidden", "qkv"],
        bufs: vec![
            rd("x", Shape::Mat(s, h)),
            rd("w", Shape::Mat(h, q)),
            wr("qkvv", Shape::Mat(s, q)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Gemm {
            m: s,
            n: q,
            k: h,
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

/// CCA depthwise causal conv stage 1: `out[s, c] = w0[c]*in[s, c] +
/// w1[c]*in[s+1, c]` over a left-padded qk buffer (`tp = t1 + 1` rows;
/// host prepends history rows). Output is channel-major `[grp][hd][t1]`
/// so the grouped stage reads it as a plain batched GEMM operand.
pub fn cca_dconv() -> KernelSpec {
    let (grow, t1, chan, hd, tp) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
    );
    let x0 = Expr::load(
        0,
        Expr::fma(Expr::Col.clone(), Expr::dim(chan), Expr::Row.clone()),
    );
    let x1 = Expr::load(
        0,
        Expr::fma(
            Expr::add(Expr::Col.clone(), c(1.0)),
            Expr::dim(chan),
            Expr::Row.clone(),
        ),
    );
    let w0 = Expr::load(1, Expr::Row.clone());
    let w1 = Expr::load(1, Expr::add(Expr::Row.clone(), Expr::dim(chan)));
    let expr = Expr::add(Expr::mul(w0, x0), Expr::mul(w1, x1));
    let _ = (grow, t1, hd, tp);
    KernelSpec {
        name: "cca_dconv",
        dims: vec!["grow", "t1", "chan", "hd", "tp"],
        bufs: vec![
            rd("qkpad", Shape::Mat(tp, chan)),
            rd("wdw", Shape::Mat(Dim::Lit(2), chan)),
            wr("dw", Shape::Mat(grow, t1)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: grow,
            cols: t1,
            stores: vec![(2, expr)],
        },
    }
}

/// CCA grouped conv stage 2 (one tap): batched GEMM over head groups,
/// `out[g, j, t] = sum_c W[g, j, c] * in[g, c, t]`. Input is the
/// host-packed tap view `[grp][hd][tout]`; tap 1 uses `accum=true`.
pub fn cca_gconv(accum: bool) -> KernelSpec {
    let (g, hd, tout) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    KernelSpec {
        name: if accum { "cca_gconv1" } else { "cca_gconv0" },
        dims: vec!["grp", "hd", "tout"],
        bufs: vec![
            rd("wg", Shape::BatchedMat(g, hd, hd)),
            rd("dw", Shape::BatchedMat(g, hd, tout)),
            if accum {
                rw("cv", Shape::BatchedMat(g, hd, tout))
            } else {
                wr("cv", Shape::BatchedMat(g, hd, tout))
            },
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Gemm {
            m: hd,
            n: tout,
            k: hd,
            batch: g,
            trans_a: false,
            trans_b: false,
            accum,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: None,
            epilogue: None,
        },
    }
}

/// CCA query residual: `q = conv_q + 0.5 * (q_proj + repeat_kv(k_proj))`.
/// Conv buffer is group-major `[grp][hd][seq]` flat; `grp` unroll uses
/// float index arithmetic on producer-layout offsets.
pub fn cca_qres(grp: u32) -> KernelSpec {
    let (s, qd, hd, qkv, cvlen) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
    );
    let h = Expr::div(Expr::Col, Expr::dim(hd));
    let within = Expr::sub(Expr::Col, Expr::mul(h.clone(), Expr::dim(hd)));
    let conv_idx = Expr::fma(
        Expr::add(Expr::mul(h.clone(), Expr::dim(hd)), within.clone()),
        Expr::dim(s),
        Expr::Row.clone(),
    );
    let conv_v = Expr::load(0, conv_idx);
    let qv = Expr::load(1, Expr::fma(Expr::Row, Expr::dim(qkv), Expr::Col));
    let kvh = Expr::div(h, c(grp as f32));
    let kcol = Expr::add(Expr::mul(kvh, Expr::dim(hd)), within);
    let kv = Expr::load(
        1,
        Expr::fma(Expr::Row, Expr::dim(qkv), Expr::add(Expr::dim(qd), kcol)),
    );
    let _ = cvlen;
    let expr = Expr::add(conv_v, Expr::mul(c(0.5), Expr::add(qv, kv)));
    KernelSpec {
        name: "cca_qres",
        dims: vec!["seq", "qdim", "hd", "qkv", "cvlen"],
        bufs: vec![
            rd("cv", Shape::Vec(cvlen)),
            rd("qkvv", Shape::Mat(s, qkv)),
            wr("q", Shape::Mat(s, qd)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: qd,
            stores: vec![(2, expr)],
        },
    }
}

fn kres_qsum(grp: u32, qkv: Dim, hd: Dim, kvh: &Expr, within: &Expr) -> Expr {
    let load_q = |j: u32| {
        let h_idx = if j == 0 {
            Expr::mul(kvh.clone(), c(grp as f32))
        } else {
            Expr::add(Expr::mul(kvh.clone(), c(grp as f32)), c(j as f32))
        };
        let col = Expr::add(Expr::mul(h_idx, Expr::dim(hd)), within.clone());
        Expr::load(1, Expr::fma(Expr::Row, Expr::dim(qkv), col))
    };
    let mut sum = load_q(0);
    for j in 1..grp {
        sum = Expr::add(sum, load_q(j));
    }
    sum
}

/// CCA key residual (HF `ZayaCCAProjection`): the key residual is the
/// group-mean of the PRE-conv query residual `0.5 * (q_proj + rep_kv(k_proj))`
/// — it does not include the q conv output. Reads the packed projection
/// buffer `qkvv [seq, qkv]` (`q` at `[0, qdim)`, `k` at `[qdim, qdim+kvdim)`):
/// `k = conv_k + 0.5 * (mean_g(q_proj) + k_proj)`.
pub fn cca_kres(grp: u32) -> KernelSpec {
    let (s, kvd, hd, qd, qkv, cvlen) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
        Dim::Var(5),
    );
    let kvh = Expr::div(Expr::Col, Expr::dim(hd));
    let within = Expr::sub(Expr::Col, Expr::mul(kvh.clone(), Expr::dim(hd)));
    let qheads = Expr::div(Expr::dim(qd), Expr::dim(hd));
    let conv_idx = Expr::fma(
        Expr::add(
            Expr::mul(Expr::add(qheads, kvh.clone()), Expr::dim(hd)),
            within.clone(),
        ),
        Expr::dim(s),
        Expr::Row.clone(),
    );
    let conv_v = Expr::load(0, conv_idx);
    let mean = kres_qsum(grp, qkv, hd, &kvh, &within);
    let kv = Expr::load(
        1,
        Expr::fma(
            Expr::Row,
            Expr::dim(qkv),
            Expr::add(
                Expr::add(Expr::dim(qd), Expr::mul(kvh, Expr::dim(hd))),
                within,
            ),
        ),
    );
    let mean_res = Expr::mul(
        c(0.5),
        Expr::add(Expr::mul(mean, c(1.0 / grp.max(1) as f32)), kv),
    );
    let expr = Expr::add(conv_v, mean_res);
    KernelSpec {
        name: "cca_kres",
        dims: vec!["seq", "kvdim", "hd", "qdim", "qkv", "cvlen"],
        bufs: vec![
            rd("cv", Shape::Vec(cvlen)),
            rd("qkvv", Shape::Mat(s, qkv)),
            wr("k", Shape::Mat(s, kvd)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: kvd,
            stores: vec![(2, expr)],
        },
    }
}

/// CCA q L2 norm: `q * sqrt(hd) / sqrt(sum(q_head^2) + eps)` per head-row.
pub fn cca_qkn() -> KernelSpec {
    let (rows, hd) = (Dim::Var(0), Dim::Var(1));
    let scale = Expr::div(
        Expr::un(UnOp::Sqrt, Expr::dim(hd)),
        Expr::un(UnOp::Sqrt, Expr::add(Expr::RedVal, p(0))),
    );
    let y = Expr::mul(Expr::mat(0), scale);
    KernelSpec {
        name: "cca_qkn",
        dims: vec!["rows", "hd"],
        bufs: vec![
            rd("x", Shape::Mat(rows, hd)),
            wr("ss", Shape::Vec(rows)),
            wr("y", Shape::Mat(rows, hd)),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows,
            cols: hd,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![(2, y)],
        },
    }
}

/// CCA k L2 norm with learned per-KV-head temperature scale.
pub fn cca_knn() -> KernelSpec {
    let (rows, s, hd, kvh) = (Dim::Var(0), Dim::Var(1), Dim::Var(2), Dim::Var(3));
    let scale = Expr::div(
        Expr::un(UnOp::Sqrt, Expr::dim(hd)),
        Expr::un(UnOp::Sqrt, Expr::add(Expr::RedVal, p(0))),
    );
    let head = Expr::sub(
        Expr::Row,
        Expr::mul(Expr::div(Expr::Row, Expr::dim(kvh)), Expr::dim(kvh)),
    );
    let _ = s;
    let y = Expr::mul(Expr::mul(Expr::mat(0), scale), Expr::load(1, head));
    KernelSpec {
        name: "cca_knn",
        dims: vec!["rows", "seq", "hd", "kvh"],
        bufs: vec![
            rd("x", Shape::Mat(rows, hd)),
            rd("temp", Shape::Vec(kvh)),
            wr("ss", Shape::Vec(rows)),
            wr("y", Shape::Mat(rows, hd)),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows,
            cols: hd,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 2,
            post: vec![(3, y)],
        },
    }
}

/// CCA value assembly: half the KV heads are current-token projections,
/// the other half the host-padded delayed projections (row 0 =
/// recurrent state, rows 1.. = delayed projections in order), matching
/// the reference `cat([current, delayed])` then head-reshape layout.
pub fn cca_vdel() -> KernelSpec {
    let (s, kvd, hd, vh, tp, vd) = (
        Dim::Var(0),
        Dim::Var(1),
        Dim::Var(2),
        Dim::Var(3),
        Dim::Var(4),
        Dim::Var(5),
    );
    let _ = vh;
    let cur_in = Expr::bin(
        BinOp::Min,
        Expr::Col.clone(),
        Expr::sub(Expr::dim(vd), c(1.0)),
    );
    let del_in = Expr::bin(
        BinOp::Min,
        Expr::bin(
            BinOp::Max,
            Expr::sub(Expr::Col.clone(), Expr::dim(hd)),
            c(0.0),
        ),
        Expr::sub(Expr::dim(vd), c(1.0)),
    );
    let cur = Expr::load(0, Expr::fma(Expr::Row.clone(), Expr::dim(vd), cur_in));
    let del = Expr::load(1, Expr::fma(Expr::Row.clone(), Expr::dim(vd), del_in));
    let expr = Expr::sel(Expr::sub(Expr::dim(hd), Expr::Col.clone()), cur, del);
    KernelSpec {
        name: "cca_vdel",
        dims: vec!["seq", "kvdim", "hd", "vhalf", "tp", "vdim"],
        bufs: vec![
            rd("vcur", Shape::Mat(s, vd)),
            rd("vpad", Shape::Mat(tp, vd)),
            wr("v", Shape::Mat(s, kvd)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: kvd,
            stores: vec![(2, expr)],
        },
    }
}

/// Partial rotary embedding (`rot` of `hd` dims rotated, rest pass
/// through): `out = x*cos + rotate_half(x)*sin` with host cos/sin tables
/// `[seq, cols]` (1/0 beyond `rot`).
pub fn cca_rope(rot: u32) -> KernelSpec {
    let (s, cols) = (Dim::Var(0), Dim::Var(1));
    let half = rot / 2;
    let partner = Expr::sel(
        Expr::sub(c(half as f32), Expr::Col.clone()),
        Expr::add(Expr::Col.clone(), c(half as f32)),
        Expr::sel(
            Expr::sub(c(rot as f32), Expr::Col.clone()),
            Expr::sub(Expr::Col.clone(), c(half as f32)),
            Expr::Col.clone(),
        ),
    );
    let sign = Expr::sel(
        Expr::sub(c(half as f32), Expr::Col.clone()),
        c(-1.0),
        Expr::sel(Expr::sub(c(rot as f32), Expr::Col.clone()), c(1.0), c(0.0)),
    );
    let idx = Expr::fma(Expr::Row.clone(), Expr::dim(cols), Expr::Col.clone());
    let pidx = Expr::fma(Expr::Row, Expr::dim(cols), partner);
    let xv = Expr::load(0, idx.clone());
    let pv = Expr::load(0, pidx);
    let cv = Expr::load(1, idx.clone());
    let sv = Expr::load(2, idx);
    let expr = Expr::add(Expr::mul(xv, cv), Expr::mul(pv, Expr::mul(sv, sign)));
    KernelSpec {
        name: "cca_rope",
        dims: vec!["seq", "cols"],
        bufs: vec![
            rd("x", Shape::Mat(s, cols)),
            rd("cos", Shape::Mat(s, cols)),
            rd("sin", Shape::Mat(s, cols)),
            wr("y", Shape::Mat(s, cols)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols,
            stores: vec![(3, expr)],
        },
    }
}

/// ZAYA residual scaling: `(h + bh) * sh + (r + br) * sr` per channel
/// (learned scale/bias on both branches, fp32 residual stream).
pub fn cca_rscale() -> KernelSpec {
    let (s, h) = (Dim::Var(0), Dim::Var(1));
    let hv = Expr::mul(
        Expr::add(Expr::mat(0), Expr::load(3, Expr::Col)),
        Expr::load(2, Expr::Col),
    );
    let rv = Expr::mul(
        Expr::add(Expr::mat(1), Expr::load(5, Expr::Col)),
        Expr::load(4, Expr::Col),
    );
    let expr = Expr::add(hv, rv);
    KernelSpec {
        name: "cca_rscale",
        dims: vec!["seq", "hidden"],
        bufs: vec![
            rd("h", Shape::Mat(s, h)),
            rd("r", Shape::Mat(s, h)),
            rd("sh", Shape::Vec(h)),
            rd("bh", Shape::Vec(h)),
            rd("sr", Shape::Vec(h)),
            rd("br", Shape::Vec(h)),
            wr("out", Shape::Mat(s, h)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: h,
            stores: vec![(6, expr)],
        },
    }
}

/// Per-column bias add: `out = x + bias[col]`.
pub fn add_bias() -> KernelSpec {
    let (s, c_dim) = (Dim::Var(0), Dim::Var(1));
    let expr = Expr::add(Expr::mat(0), Expr::load(1, Expr::Col));
    KernelSpec {
        name: "add_bias",
        dims: vec!["seq", "cols"],
        bufs: vec![
            rd("x", Shape::Mat(s, c_dim)),
            rd("bias", Shape::Vec(c_dim)),
            wr("out", Shape::Mat(s, c_dim)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: c_dim,
            stores: vec![(2, expr)],
        },
    }
}

/// Bias add + GELU (tanh approximation, the IR-expressible form):
/// `gelu(x + b) = 0.5*y*(1 + tanh(sqrt(2/pi)*(y + 0.044715*y^3)))`.
pub fn cca_gelu() -> KernelSpec {
    let (s, cl) = (Dim::Var(0), Dim::Var(1));
    let y = Expr::add(Expr::mat(0), Expr::load(1, Expr::Col));
    let y3 = Expr::mul(y.clone(), Expr::mul(y.clone(), y.clone()));
    let t = Expr::un(
        UnOp::Tanh,
        Expr::mul(
            c(0.797_884_560_802_865_4),
            Expr::add(y.clone(), Expr::mul(c(0.044715), y3)),
        ),
    );
    let expr = Expr::mul(c(0.5), Expr::mul(y, Expr::add(c(1.0), t)));
    KernelSpec {
        name: "cca_gelu",
        dims: vec!["seq", "cols"],
        bufs: vec![
            rd("x", Shape::Mat(s, cl)),
            rd("bias", Shape::Vec(cl)),
            wr("out", Shape::Mat(s, cl)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: cl,
            stores: vec![(2, expr)],
        },
    }
}

/// ZAYA router EDA: `out = down + prev_router_state * scale[col]`
/// (previous decoder layer's router hidden state, per-channel scale).
pub fn cca_eda() -> KernelSpec {
    let (s, c_dim) = (Dim::Var(0), Dim::Var(1));
    let expr = Expr::add(
        Expr::mat(0),
        Expr::mul(Expr::mat(1), Expr::load(2, Expr::Col)),
    );
    KernelSpec {
        name: "cca_eda",
        dims: vec!["seq", "cols"],
        bufs: vec![
            rd("down", Shape::Mat(s, c_dim)),
            rd("prev", Shape::Mat(s, c_dim)),
            rd("scale", Shape::Vec(c_dim)),
            wr("out", Shape::Mat(s, c_dim)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: c_dim,
            stores: vec![(3, expr)],
        },
    }
}

/// Row-wise max (softmax stability stage 1).
pub fn cca_smax() -> KernelSpec {
    let (s, c_dim) = (Dim::Var(0), Dim::Var(1));
    KernelSpec {
        name: "cca_smax",
        dims: vec!["seq", "cols"],
        bufs: vec![rd("x", Shape::Mat(s, c_dim)), wr("mx", Shape::Vec(s))],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: s,
            cols: c_dim,
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: Vec::new(),
        },
    }
}

/// Softmax rows given a precomputed row-max buffer:
/// `y = exp(x - max[row]) / sum(exp(x - max[row]))`.
pub fn cca_soft() -> KernelSpec {
    let (s, c_dim) = (Dim::Var(0), Dim::Var(1));
    let e = Expr::un(UnOp::Exp, Expr::sub(Expr::mat(0), Expr::load(1, Expr::Row)));
    KernelSpec {
        name: "cca_soft",
        dims: vec!["seq", "cols"],
        bufs: vec![
            rd("x", Shape::Mat(s, c_dim)),
            rd("mx", Shape::Vec(s)),
            wr("ss", Shape::Vec(s)),
            wr("y", Shape::Mat(s, c_dim)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: s,
            cols: c_dim,
            op: ReduceOp::Sum,
            map_in: e.clone(),
            out_buf: 2,
            post: vec![(3, Expr::div(e, Expr::RedVal))],
        },
    }
}

/// Router gate masking: given softmax probs and top-1 indices (with the
/// skip class at index `nexp`), emit masked index (skip -> 0) and the
/// gathered probability (skip -> 0).
pub fn cca_rgate(nexp: u32) -> KernelSpec {
    let (s, cls) = (Dim::Var(0), Dim::Var(1));
    let idxv = Expr::load(1, Expr::Row);
    let cond = Expr::sub(c(nexp as f32), idxv.clone());
    let midx = Expr::sel(cond.clone(), idxv.clone(), c(0.0));
    let probv = Expr::load(0, Expr::fma(Expr::Row.clone(), Expr::dim(cls), idxv));
    let mprob = Expr::sel(cond, probv, c(0.0));
    KernelSpec {
        name: "cca_rgate",
        dims: vec!["seq", "cols"],
        bufs: vec![
            rd("probs", Shape::Mat(s, cls)),
            rd("idx", Shape::Mat(s, Dim::Lit(1))),
            wr("midx", Shape::Mat(s, Dim::Lit(1))),
            wr("mprob", Shape::Mat(s, Dim::Lit(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: Dim::Lit(1),
            stores: vec![(2, midx), (3, mprob)],
        },
    }
}

/// Fused gate/up activation on packed expert rows:
/// `out = silu(gate) * up` where `gu = [gate | up]` of width `2*iw`.
pub fn cca_silu() -> KernelSpec {
    let (p_dim, iw, guw) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    let gate = Expr::load(
        0,
        Expr::fma(Expr::Row.clone(), Expr::dim(guw), Expr::Col.clone()),
    );
    let up = Expr::load(
        0,
        Expr::fma(
            Expr::Row,
            Expr::dim(guw),
            Expr::add(Expr::Col, Expr::dim(iw)),
        ),
    );
    let silu = Expr::div(
        gate.clone(),
        Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, gate))),
    );
    let expr = Expr::mul(silu, up);
    KernelSpec {
        name: "cca_silu",
        dims: vec!["rows", "iw", "guw"],
        bufs: vec![
            rd("gu", Shape::Mat(p_dim, guw)),
            wr("mid", Shape::Mat(p_dim, iw)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: p_dim,
            cols: iw,
            stores: vec![(1, expr)],
        },
    }
}

/// MoE combine (top-1): `out[t] = prob[t] * packed[pos[t]]`, with
/// `pos = -1` (skip) yielding zero. Host supplies the packed order.
pub fn cca_combine() -> KernelSpec {
    let (s, h, pk) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    let pos = Expr::load(1, Expr::Row.clone());
    let w = Expr::sel(
        Expr::sub(pos.clone(), c(-0.5)),
        Expr::load(2, Expr::Row.clone()),
        c(0.0),
    );
    let idx = Expr::fma(
        Expr::bin(BinOp::Max, pos, c(0.0)),
        Expr::dim(h),
        Expr::Col.clone(),
    );
    let expr = Expr::mul(Expr::load(0, idx), w);
    KernelSpec {
        name: "cca_combine",
        dims: vec!["seq", "hidden", "packed"],
        bufs: vec![
            rd("packed", Shape::Mat(pk, h)),
            rd("pos", Shape::Vec(s)),
            rd("prob", Shape::Vec(s)),
            wr("out", Shape::Mat(s, h)),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: s,
            cols: h,
            stores: vec![(3, expr)],
        },
    }
}

pub(super) fn zaya_ops() -> Vec<KernelSpec> {
    vec![
        cca_proj(),
        cca_dconv(),
        cca_gconv(false),
        cca_gconv(true),
        cca_qres(2),
        cca_kres(2),
        cca_qkn(),
        cca_knn(),
        cca_vdel(),
        cca_rope(4),
        cca_rscale(),
        add_bias(),
        cca_gelu(),
        cca_eda(),
        cca_smax(),
        cca_soft(),
        cca_rgate(16),
        cca_silu(),
        cca_combine(),
    ]
}
