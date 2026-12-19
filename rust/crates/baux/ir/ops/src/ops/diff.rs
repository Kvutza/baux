//! Canonical discrete diffusion embed, Gumbel sampling, and head-pooled
//! projection kernel specifications.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{
    BinOp, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, sp,
};
use super::build::{c, rd, ru, wr};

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
