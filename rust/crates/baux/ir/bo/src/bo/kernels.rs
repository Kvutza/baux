//! Core multi-trust-region Bayesian optimization, ENN posterior, MORBO
//! Chebyshev scalarization, and Top-K [`KernelSpec`] builders.

use alloc::vec;

use crate::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
    sp,
};

pub(super) const PREC_EPS: f32 = 1.0e-9;
pub(super) const NOISE_FLOOR: f32 = 1.0e-12;

pub(super) fn c(v: f32) -> Expr {
    Expr::c(v)
}

/// Batched multi-trust-region box + RAASP candidate perturbation:
/// `blo = max(lo[c], cen[tr[r], c] - rad[tr[r], c])`,
/// `bhi = min(hi[c], cen[tr[r], c] + rad[tr[r], c])`,
/// `qs[r, c] = cen[tr[r], c] + mask[r, c] * (blo + udraw[r, c] * (bhi - blo) -
/// cen[tr[r], c])`.
#[must_use]
pub fn bo_raasp() -> KernelSpec {
    let (q, m, d) = (Dim::Sym("q"), Dim::Sym("m"), Dim::Sym("d"));
    let tr = Expr::load(6, Expr::Row);
    let at = Expr::fma(tr, Expr::dim(d), Expr::Col);
    let cen = Expr::load(0, at.clone());
    let rad = Expr::load(1, at);
    let lo = Expr::load(2, Expr::Col);
    let hi = Expr::load(3, Expr::Col);
    let blo = Expr::max(lo, Expr::sub(cen.clone(), rad.clone()));
    let bhi = Expr::bin(BinOp::Min, hi, Expr::add(cen.clone(), rad));
    let pert = Expr::add(blo.clone(), Expr::mul(Expr::mat(4), Expr::sub(bhi, blo)));
    let cand = Expr::add(cen.clone(), Expr::mul(Expr::mat(5), Expr::sub(pert, cen)));
    KernelSpec {
        name: "bo_raasp",
        dims: vec!["q", "m", "d"],
        bufs: vec![
            buf("cen", DType::F32, Shape::Mat(m, d), Access::Read),
            buf("rad", DType::F32, Shape::Mat(m, d), Access::Read),
            buf("lo", DType::F32, Shape::Vec(d), Access::Read),
            buf("hi", DType::F32, Shape::Vec(d), Access::Read),
            buf("udraw", DType::F32, Shape::Mat(q, d), Access::Read),
            buf("mask", DType::F32, Shape::Mat(q, d), Access::Read),
            buf("trid", DType::U32, Shape::Vec(q), Access::Read),
            buf("qs", DType::F32, Shape::Mat(q, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: q,
            cols: d,
            stores: vec![(7, cand)],
        },
    }
}

/// Fused exact 24-bit FP32 ARD + Conformal/Hyperbolic query-to-neighbor squared
/// distance and unnormalized ENN precision weight
/// (`neighbor::query::neighbor_weight`): `qd2[r] = sum_c (ard[c] /
/// max(sscale[r], 1e-12)) * (xs[r, c] - qs[qidx[r], c])^2`, `wraw[r] = 1 /
/// max(1e-9 + epistemic * qd2[r] + aleatoric + nvar[r], 1e-12)`.
#[must_use]
pub fn bo_qdist() -> KernelSpec {
    let (qk, q, d) = (Dim::Sym("qk"), Dim::Sym("q"), Dim::Sym("d"));
    let qi = Expr::load(5, Expr::Row);
    let qv = Expr::load(1, Expr::fma(qi, Expr::dim(d), Expr::Col));
    let diff = Expr::sub(Expr::mat(0), qv);
    let wc = Expr::load(2, Expr::Col);
    let sden = Expr::max(Expr::load(3, Expr::Row), c(NOISE_FLOOR));
    let w_scaled = Expr::div(wc, sden);
    let d2m = Expr::max(Expr::RedVal, c(0.0));
    let pden = Expr::max(
        Expr::add(
            c(PREC_EPS),
            Expr::add(
                Expr::mul(Expr::Param(0), d2m),
                Expr::add(Expr::Param(1), Expr::load(4, Expr::Row)),
            ),
        ),
        c(NOISE_FLOOR),
    );
    let wraw = Expr::div(c(1.0), pden);
    KernelSpec {
        name: "bo_qdist",
        dims: vec!["qk", "q", "d"],
        bufs: vec![
            buf("xs", DType::F32, Shape::Mat(qk, d), Access::Read),
            buf("qs", DType::F32, Shape::Mat(q, d), Access::Read),
            buf("ard", DType::F32, Shape::Vec(d), Access::Read),
            buf("sscale", DType::F32, Shape::Vec(qk), Access::Read),
            buf("nvar", DType::F32, Shape::Vec(qk), Access::Read),
            buf("qidx", DType::U32, Shape::Vec(qk), Access::Read),
            buf("qd2", DType::F32, Shape::Vec(qk), Access::Write),
            buf("wraw", DType::F32, Shape::Vec(qk), Access::Write),
        ],
        scalars: vec![sp("epistemic"), sp("aleatoric")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qk,
            cols: d,
            op: ReduceOp::Sum,
            map_in: Expr::mul(w_scaled, Expr::mul(diff.clone(), diff)),
            out_buf: 6,
            post: vec![(7, wraw)],
        },
    }
}

/// Per-query row sum `out[q] = sum_j inp[q, j]`.
#[must_use]
pub fn bo_wsum() -> KernelSpec {
    let (q, k) = (Dim::Sym("q"), Dim::Sym("k"));
    KernelSpec {
        name: "bo_wsum",
        dims: vec!["q", "k"],
        bufs: vec![
            buf("wraw", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("wsum", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Normalizes ENN weights per query and computes squared-weight noise terms:
/// `wnorm[r] = wraw[r] / max(wsum[qidx[r]], 1e-12)`,
/// `w2nz[r] = wnorm[r]^2 * (aleatoric + nvar[r])`.
#[must_use]
pub fn bo_wnorm() -> KernelSpec {
    let (qk, q) = (Dim::Sym("qk"), Dim::Sym("q"));
    let one = Dim::Lit(1);
    let qi = Expr::load(3, Expr::Row);
    let ws = Expr::max(Expr::load(1, qi), c(NOISE_FLOOR));
    let wn = Expr::div(Expr::load(0, Expr::Row), ws);
    let nz = Expr::add(Expr::Param(0), Expr::load(2, Expr::Row));
    let w2nz = Expr::mul(Expr::mul(wn.clone(), wn.clone()), nz);
    KernelSpec {
        name: "bo_wnorm",
        dims: vec!["qk", "q"],
        bufs: vec![
            buf("wraw", DType::F32, Shape::Vec(qk), Access::Read),
            buf("wsum", DType::F32, Shape::Vec(q), Access::Read),
            buf("nvar", DType::F32, Shape::Vec(qk), Access::Read),
            buf("qidx", DType::U32, Shape::Vec(qk), Access::Read),
            buf("wnorm", DType::F32, Shape::Vec(qk), Access::Write),
            buf("w2nz", DType::F32, Shape::Vec(qk), Access::Write),
        ],
        scalars: vec![sp("aleatoric")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: qk,
            cols: one,
            stores: vec![(4, wn), (5, w2nz)],
        },
    }
}

/// Batched neighbor inner product `out[q] = sum_j a[q, j] * b[q, j]`.
#[must_use]
pub fn bo_dot() -> KernelSpec {
    let (q, k) = (Dim::Sym("q"), Dim::Sym("k"));
    KernelSpec {
        name: "bo_dot",
        dims: vec!["q", "k"],
        bufs: vec![
            buf("a", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("b", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("out", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

fn post_sesq() -> Expr {
    let inv_den = Expr::div(c(1.0), Expr::max(Expr::mat(1), c(NOISE_FLOOR)));
    let inv_p = Expr::add(inv_den, Expr::add(Expr::Param(1), Expr::mat(3)));
    let geom_v = Expr::mul(Expr::Param(0), Expr::mat(4));
    let bv_p = Expr::add(Expr::mat(5), geom_v.clone());
    Expr::add(
        Expr::mul(Expr::Param(2), inv_p),
        Expr::add(
            Expr::mul(Expr::Param(3), bv_p),
            Expr::mul(Expr::Param(4), geom_v),
        ),
    )
}

/// Fused ENN posterior `(mean, se, l2)`, Affine location-scale calibration
/// (`mean = aff_a + aff_b * muraw`, `se = aff_c * sqrt(se_sq)`), and UCB
/// acquisition score (`ucb = mean + beta * se`) matching
/// `neighbor::query::error_law` across all three
/// [`UncertaintyLaw`](semantics::neighbor::UncertaintyLaw)s
/// (`InversePrecision`, `BiasVariance`, `Geometric`).
#[must_use]
pub fn bo_post() -> KernelSpec {
    let q = Dim::Sym("q");
    let one = Dim::Lit(1);
    let mean = Expr::add(Expr::Param(5), Expr::mul(Expr::Param(6), Expr::mat(0)));
    let se = Expr::mul(
        Expr::Param(7),
        Expr::un(UnOp::Sqrt, Expr::max(post_sesq(), c(NOISE_FLOOR))),
    );
    let l2 = Expr::un(UnOp::Sqrt, Expr::max(Expr::mat(2), c(NOISE_FLOOR)));
    let ucb = Expr::add(mean.clone(), Expr::mul(Expr::Param(8), se.clone()));
    KernelSpec {
        name: "bo_post",
        dims: vec!["q"],
        bufs: vec![
            buf("muraw", DType::F32, Shape::Vec(q), Access::Read),
            buf("wsum", DType::F32, Shape::Vec(q), Access::Read),
            buf("w2sum", DType::F32, Shape::Vec(q), Access::Read),
            buf("vnoise", DType::F32, Shape::Vec(q), Access::Read),
            buf("dvar", DType::F32, Shape::Vec(q), Access::Read),
            buf("sqnz", DType::F32, Shape::Vec(q), Access::Read),
            buf("mean", DType::F32, Shape::Vec(q), Access::Write),
            buf("se", DType::F32, Shape::Vec(q), Access::Write),
            buf("l2", DType::F32, Shape::Vec(q), Access::Write),
            buf("ucb", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![
            sp("epistemic"),
            sp("aleatoric"),
            sp("linv"),
            sp("lbv"),
            sp("lgeo"),
            sp("affa"),
            sp("affb"),
            sp("affc"),
            sp("beta"),
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: q,
            cols: one,
            stores: vec![(6, mean), (7, se), (8, l2), (9, ucb)],
        },
    }
}

/// On-device ENN Thompson draw (`posterior.metal::enn_draw`):
/// `zsum[q] = sum_j wnorm[q, j] * znorm[q, j]`,
/// `ts[q] = mean[q] + (se[q] / max(l2[q], 1e-12)) * zsum[q]`.
#[must_use]
pub fn bo_thompson() -> KernelSpec {
    let (q, k) = (Dim::Sym("q"), Dim::Sym("k"));
    let scale = Expr::div(Expr::buf(3), Expr::max(Expr::buf(4), c(NOISE_FLOOR)));
    let ts = Expr::add(Expr::buf(2), Expr::mul(scale, Expr::RedVal));
    KernelSpec {
        name: "bo_thompson",
        dims: vec!["q", "k"],
        bufs: vec![
            buf("wnorm", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("znorm", DType::F32, Shape::Mat(q, k), Access::Read),
            buf("mean", DType::F32, Shape::Vec(q), Access::Read),
            buf("se", DType::F32, Shape::Vec(q), Access::Read),
            buf("l2", DType::F32, Shape::Vec(q), Access::Read),
            buf("zsum", DType::F32, Shape::Vec(q), Access::Write),
            buf("ts", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 5,
            post: vec![(6, ts)],
        },
    }
}

fn cheb_term(clip_param: usize) -> Expr {
    let ylo = Expr::load(1, Expr::Col);
    let yhi = Expr::load(2, Expr::Col);
    let mw = Expr::load(3, Expr::Col);
    let raw_span = Expr::sub(yhi, ylo.clone());
    let safe_span = Expr::sel(raw_span.clone(), raw_span.clone(), c(1.0));
    let norm_raw = Expr::sel(
        raw_span,
        Expr::div(Expr::sub(Expr::mat(0), ylo), safe_span),
        c(0.5),
    );
    let clipped = Expr::bin(BinOp::Min, Expr::max(norm_raw.clone(), c(0.0)), c(1.0));
    let norm = Expr::sel(Expr::Param(clip_param), clipped, norm_raw);
    Expr::mul(mw, norm)
}

/// `MORBO` augmented Chebyshev minimum term across `nobj` objectives:
/// `cmin[q] = min_c mw[c] * norm((ypred[q, c] - ymin[c]) / (ymax[c] -
/// ymin[c]))`, using `0.5` when `ymax[c] <= ymin[c]` and clamping to `[0, 1]`
/// when `clip > 0`.
#[must_use]
pub fn bo_chebmin() -> KernelSpec {
    let (q, nobj) = (Dim::Sym("q"), Dim::Sym("nobj"));
    KernelSpec {
        name: "bo_chebmin",
        dims: vec!["q", "nobj"],
        bufs: vec![
            buf("ypred", DType::F32, Shape::Mat(q, nobj), Access::Read),
            buf("ymin", DType::F32, Shape::Vec(nobj), Access::Read),
            buf("ymax", DType::F32, Shape::Vec(nobj), Access::Read),
            buf("mw", DType::F32, Shape::Vec(nobj), Access::Read),
            buf("cmin", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![sp("clip")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: nobj,
            op: ReduceOp::Min,
            map_in: cheb_term(0),
            out_buf: 4,
            post: vec![],
        },
    }
}

/// `MORBO` augmented Chebyshev scalarized utility across `nobj` objectives:
/// `cheb[q] = cmin[q] + alpha * sum_c mw[c] * norm(...)`, using `0.5` when
/// `ymax[c] <= ymin[c]` and clamping to `[0, 1]` when `clip > 0`.
#[must_use]
pub fn bo_chebsum() -> KernelSpec {
    let (q, nobj) = (Dim::Sym("q"), Dim::Sym("nobj"));
    let cheb = Expr::add(Expr::buf(4), Expr::mul(Expr::Param(0), Expr::RedVal));
    KernelSpec {
        name: "bo_chebsum",
        dims: vec!["q", "nobj"],
        bufs: vec![
            buf("ypred", DType::F32, Shape::Mat(q, nobj), Access::Read),
            buf("ymin", DType::F32, Shape::Vec(nobj), Access::Read),
            buf("ymax", DType::F32, Shape::Vec(nobj), Access::Read),
            buf("mw", DType::F32, Shape::Vec(nobj), Access::Read),
            buf("cmin", DType::F32, Shape::Vec(q), Access::Read),
            buf("csum", DType::F32, Shape::Vec(q), Access::Write),
            buf("cheb", DType::F32, Shape::Vec(q), Access::Write),
        ],
        scalars: vec![sp("alpha"), sp("clip")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: nobj,
            op: ReduceOp::Sum,
            map_in: cheb_term(1),
            out_buf: 5,
            post: vec![(6, cheb)],
        },
    }
}

/// Multi-trust-region per-region best acquisition reduction:
/// `trbest[tr] = max_{j in 0..qtr} scores[tr, j]`.
#[must_use]
pub fn bo_trbest() -> KernelSpec {
    let (m, qtr) = (Dim::Sym("m"), Dim::Sym("qtr"));
    KernelSpec {
        name: "bo_trbest",
        dims: vec!["m", "qtr"],
        bufs: vec![
            buf("scores", DType::F32, Shape::Mat(m, qtr), Access::Read),
            buf("trbest", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: qtr,
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Multimodal separable regional objective over BF16 parameters:
/// `reward[0] = sum_{i in 0..count} -((x[i]^2 - 1)^2 + 0.05 * x[i]) / count`.
#[must_use]
pub fn bo_regobj() -> KernelSpec {
    let (one, count) = (Dim::Lit(1), Dim::Sym("count"));
    let v = Expr::mat(0);
    let res = Expr::sub(Expr::mul(v.clone(), v.clone()), c(1.0));
    let term = Expr::add(Expr::mul(res.clone(), res), Expr::mul(c(0.05), v));
    let scaled = Expr::div(Expr::un(UnOp::Neg, term), Expr::dim(count));
    KernelSpec {
        name: "bo_regobj",
        dims: vec!["count"],
        bufs: vec![
            buf("x", DType::Bf16, Shape::Mat(one, count), Access::Read),
            buf("reward", DType::F32, Shape::Vec(one), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: one,
            cols: count,
            op: ReduceOp::Sum,
            map_in: scaled,
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Stable row-wise top-k over `[rows, cols]` (JAX `lax.top_k` tie semantics:
/// smaller column index wins ties), writing values to `val [rows, k]` and
/// indices (exact in `f32` for `cols < 2^24`) to `idx [rows, k]`.
/// CPU + Metal + StableHLO + CUDA TileIR (binary) today.
#[must_use]
pub fn bo_topk(largest: bool) -> KernelSpec {
    let (rows, cols, k) = (Dim::Sym("rows"), Dim::Sym("cols"), Dim::Sym("k"));
    KernelSpec {
        name: if largest {
            "bo_topk_max"
        } else {
            "bo_topk_min"
        },
        dims: vec!["rows", "cols", "k"],
        bufs: vec![
            buf("inp", DType::F32, Shape::Mat(rows, cols), Access::Read),
            buf("val", DType::F32, Shape::Mat(rows, k), Access::Write),
            buf("idx", DType::F32, Shape::Mat(rows, k), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::TopK {
            rows,
            cols,
            k,
            largest,
            in_buf: 0,
            val_buf: 1,
            idx_buf: 2,
        },
    }
}
