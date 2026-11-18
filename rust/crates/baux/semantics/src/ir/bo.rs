//! Single-source `#![no_std]` multi-trust-region Bayesian Optimization
//! (`TuRBO-m` / `RAASP`), Epistemic Nearest-Neighbor (`ENN`) posterior
//! (`InversePrecision`, `BiasVariance`, `Geometric`), Affine location-scale
//! calibration, `MORBO` augmented Chebyshev scalarization, and UCB / Thompson
//! (`enn_draw`) acquisition expressed directly in `baux::semantics::ir` +
//! [`CompiledPlan`].
//!
//! Compiles identically to CPU (`State<Cpu>`), Apple Metal 4 (`State<Metal>` /
//! `MetalArena`), NVIDIA CUDA TileIR (`sm_80`/`sm_90`/`sm_100`), StableHLO
//! (`TVM`/`IREE`/`PJRT`), and Lean 4 `TensorIr` (`ir::cpu::emit_lean`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use crate::semantics::ir::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
    sp,
};
use crate::semantics::neighbor::UncertaintyLaw;
use crate::semantics::plan::{CompiledPlan, PlanBuilder, PlanOp, PlanStep, Sharding, ValId};

const PREC_EPS: f32 = 1.0e-9;
const NOISE_FLOOR: f32 = 1.0e-12;

fn c(v: f32) -> Expr {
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

/// Fused ENN posterior `(mean, se, l2)`, Affine location-scale calibration
/// (`mean = aff_a + aff_b * muraw`, `se = aff_c * sqrt(se_sq)`), and UCB
/// acquisition score (`ucb = mean + beta * se`) matching
/// `neighbor::query::error_law` across all three [`UncertaintyLaw`]s
/// (`InversePrecision`, `BiasVariance`, `Geometric`).
#[must_use]
pub fn bo_post() -> KernelSpec {
    let q = Dim::Sym("q");
    let one = Dim::Lit(1);
    let muraw = Expr::mat(0);
    let wsum = Expr::mat(1);
    let w2sum = Expr::mat(2);
    let vnoise = Expr::mat(3);
    let dvar = Expr::mat(4);
    let sqnz = Expr::mat(5);

    let epi = Expr::Param(0);
    let alea = Expr::Param(1);
    let linv = Expr::Param(2);
    let lbv = Expr::Param(3);
    let lgeo = Expr::Param(4);
    let affa = Expr::Param(5);
    let affb = Expr::Param(6);
    let affc = Expr::Param(7);
    let beta = Expr::Param(8);

    let inv_den = Expr::div(c(1.0), Expr::max(wsum, c(NOISE_FLOOR)));
    let w_noise = Expr::add(alea, vnoise);
    let inv_p = Expr::add(inv_den, w_noise);
    let geom_v = Expr::mul(epi, dvar);
    let bv_p = Expr::add(sqnz, geom_v.clone());
    let se_sq = Expr::add(
        Expr::mul(linv, inv_p),
        Expr::add(Expr::mul(lbv, bv_p), Expr::mul(lgeo, geom_v)),
    );
    let mean = Expr::add(affa, Expr::mul(affb, muraw));
    let se = Expr::mul(affc, Expr::un(UnOp::Sqrt, Expr::max(se_sq, c(NOISE_FLOOR))));
    let l2 = Expr::un(UnOp::Sqrt, Expr::max(w2sum, c(NOISE_FLOOR)));
    let ucb = Expr::add(mean.clone(), Expr::mul(beta, se.clone()));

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

/// `MORBO` augmented Chebyshev minimum term across `nobj` objectives:
/// `cmin[q] = min_c mw[c] * (ypred[q, c] - ymin[c]) / max(ymax[c] - ymin[c],
/// 1e-12)`.
#[must_use]
pub fn bo_chebmin() -> KernelSpec {
    let (q, nobj) = (Dim::Sym("q"), Dim::Sym("nobj"));
    let ylo = Expr::load(1, Expr::Col);
    let yhi = Expr::load(2, Expr::Col);
    let mw = Expr::load(3, Expr::Col);
    let span = Expr::max(Expr::sub(yhi, ylo.clone()), c(NOISE_FLOOR));
    let u = Expr::mul(mw, Expr::div(Expr::sub(Expr::mat(0), ylo), span));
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
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: nobj,
            op: ReduceOp::Min,
            map_in: u,
            out_buf: 4,
            post: vec![],
        },
    }
}

/// `MORBO` augmented Chebyshev scalarized utility across `nobj` objectives:
/// `cheb[q] = cmin[q] + alpha * sum_c mw[c] * (ypred[q, c] - ymin[c]) /
/// max(ymax[c] - ymin[c], 1e-12)`.
#[must_use]
pub fn bo_chebsum() -> KernelSpec {
    let (q, nobj) = (Dim::Sym("q"), Dim::Sym("nobj"));
    let ylo = Expr::load(1, Expr::Col);
    let yhi = Expr::load(2, Expr::Col);
    let mw = Expr::load(3, Expr::Col);
    let span = Expr::max(Expr::sub(yhi, ylo.clone()), c(NOISE_FLOOR));
    let u = Expr::mul(mw, Expr::div(Expr::sub(Expr::mat(0), ylo), span));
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
        scalars: vec![sp("alpha")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: q,
            cols: nobj,
            op: ReduceOp::Sum,
            map_in: u,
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

/// Device-posterior ENN precision weights over `[qm, k]` from tree-kNN
/// `(dists [q, ink], ids [q, ink])`:
/// `wsum[r] = sum_j w_raw(r, j)`, `weights[r, j] = w_raw(r, j) / wsum[r]`.
#[must_use]
pub fn bo_momw() -> KernelSpec {
    let (qm, q, k, ink, nobs, met) = (
        Dim::Sym("qm"),
        Dim::Sym("q"),
        Dim::Sym("k"),
        Dim::Sym("ink"),
        Dim::Sym("nobs"),
        Dim::Sym("met"),
    );
    let qr = Expr::load(4, Expr::Row);
    let mr = Expr::load(5, Expr::Row);
    let at = Expr::add(Expr::fma(qr, Expr::dim(ink), Expr::Param(0)), Expr::Col);
    let row_id = Expr::load(1, at.clone());
    let obs = Expr::fma(row_id, Expr::dim(met), mr.clone());
    let sc = Expr::load(3, mr);
    let v = Expr::mul(
        Expr::Param(1),
        Expr::div(Expr::load(2, obs), Expr::mul(sc.clone(), sc)),
    );
    let d2 = Expr::load(0, at);
    let den = Expr::max(
        Expr::add(
            c(PREC_EPS),
            Expr::add(Expr::mul(Expr::Param(2), d2), Expr::add(Expr::Param(3), v)),
        ),
        c(PREC_EPS),
    );
    let wraw = Expr::div(c(1.0), den);
    let wnorm = Expr::div(wraw.clone(), Expr::RedVal);
    KernelSpec {
        name: "bo_momw",
        dims: vec!["qm", "q", "k", "ink", "nobs", "met"],
        bufs: vec![
            buf("dists", DType::F32, Shape::Mat(q, ink), Access::Read),
            buf("ids", DType::U32, Shape::Mat(q, ink), Access::Read),
            buf("vars", DType::F32, Shape::Mat(nobs, met), Access::Read),
            buf("scales", DType::F32, Shape::Vec(met), Access::Read),
            buf("qrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("mrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("wsum", DType::F32, Shape::Vec(qm), Access::Write),
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Write),
        ],
        scalars: vec![sp("skip"), sp("hasvar"), sp("epistemic"), sp("aleatoric")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: wraw,
            out_buf: 6,
            post: vec![(7, wnorm)],
        },
    }
}

/// Device-posterior ENN means `means[r] = sum_j weights[r, j] *
/// outcomes[ids[at] * met + m]`.
#[must_use]
pub fn bo_momy() -> KernelSpec {
    let (qm, q, k, ink, nobs, met) = (
        Dim::Sym("qm"),
        Dim::Sym("q"),
        Dim::Sym("k"),
        Dim::Sym("ink"),
        Dim::Sym("nobs"),
        Dim::Sym("met"),
    );
    let qr = Expr::load(3, Expr::Row);
    let mr = Expr::load(4, Expr::Row);
    let at = Expr::add(Expr::fma(qr, Expr::dim(ink), Expr::Param(0)), Expr::Col);
    let row_id = Expr::load(0, at);
    let obs = Expr::fma(row_id, Expr::dim(met), mr);
    let y = Expr::load(1, obs);
    KernelSpec {
        name: "bo_momy",
        dims: vec!["qm", "q", "k", "ink", "nobs", "met"],
        bufs: vec![
            buf("ids", DType::U32, Shape::Mat(q, ink), Access::Read),
            buf("outcomes", DType::F32, Shape::Mat(nobs, met), Access::Read),
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("qrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("mrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("means", DType::F32, Shape::Vec(qm), Access::Write),
        ],
        scalars: vec![sp("skip")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(2), y),
            out_buf: 5,
            post: vec![],
        },
    }
}

/// Device-posterior ENN weight L2 norm `l2[r] = sqrt(sum_j weights[r, j]^2)`.
#[must_use]
pub fn bo_moml2() -> KernelSpec {
    let (qm, k) = (Dim::Sym("qm"), Dim::Sym("k"));
    let w = Expr::mat(0);
    KernelSpec {
        name: "bo_moml2",
        dims: vec!["qm", "k"],
        bufs: vec![
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("w2sum", DType::F32, Shape::Vec(qm), Access::Write),
            buf("l2", DType::F32, Shape::Vec(qm), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(w.clone(), w),
            out_buf: 1,
            post: vec![(2, Expr::un(UnOp::Sqrt, Expr::max(Expr::RedVal, c(0.0))))],
        },
    }
}

/// Device-posterior ENN standard error:
/// `nsum[r] = sum_j weights[r, j] * noise_gate * (aleatoric + hasvar *
/// vars[obs] / scale[m]^2)`, `errors[r] = sqrt(max(1 / wsum[r] + nsum[r],
/// 1e-9)) * scale[m]`.
#[must_use]
pub fn bo_momse() -> KernelSpec {
    let (qm, q, k, ink, nobs, met) = (
        Dim::Sym("qm"),
        Dim::Sym("q"),
        Dim::Sym("k"),
        Dim::Sym("ink"),
        Dim::Sym("nobs"),
        Dim::Sym("met"),
    );
    let qr = Expr::load(4, Expr::Row);
    let mr = Expr::load(5, Expr::Row);
    let at = Expr::add(Expr::fma(qr, Expr::dim(ink), Expr::Param(0)), Expr::Col);
    let row_id = Expr::load(0, at);
    let obs = Expr::fma(row_id, Expr::dim(met), mr.clone());
    let sc = Expr::load(2, mr.clone());
    let v = Expr::mul(
        Expr::Param(1),
        Expr::div(Expr::load(1, obs), Expr::mul(sc.clone(), sc)),
    );
    let nz = Expr::mul(Expr::Param(2), Expr::add(Expr::Param(3), v));
    let inv_w = Expr::div(c(1.0), Expr::buf(6));
    let se = Expr::mul(
        Expr::un(
            UnOp::Sqrt,
            Expr::max(Expr::add(inv_w, Expr::RedVal), c(PREC_EPS)),
        ),
        Expr::load(2, mr),
    );
    KernelSpec {
        name: "bo_momse",
        dims: vec!["qm", "q", "k", "ink", "nobs", "met"],
        bufs: vec![
            buf("ids", DType::U32, Shape::Mat(q, ink), Access::Read),
            buf("vars", DType::F32, Shape::Mat(nobs, met), Access::Read),
            buf("scales", DType::F32, Shape::Vec(met), Access::Read),
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("qrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("mrow", DType::U32, Shape::Vec(qm), Access::Read),
            buf("wsum", DType::F32, Shape::Vec(qm), Access::Read),
            buf("nsum", DType::F32, Shape::Vec(qm), Access::Write),
            buf("errors", DType::F32, Shape::Vec(qm), Access::Write),
        ],
        scalars: vec![sp("skip"), sp("hasvar"), sp("noise"), sp("aleatoric")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: qm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(3), nz),
            out_buf: 7,
            post: vec![(8, se)],
        },
    }
}

/// Multi-seed ENN Thompson draw over `[sqm, k]` (`sqm = seeds * qm`):
/// `zsum[r] = sum_j weights[rmod[r], j] * znorm[r, j]`,
/// `out[r] = means[rmod[r]] + (errors[rmod[r]] / max(l2[rmod[r]], 1e-12)) *
/// zsum[r]`.
#[must_use]
pub fn bo_draw() -> KernelSpec {
    let (sqm, qm, k) = (Dim::Sym("sqm"), Dim::Sym("qm"), Dim::Sym("k"));
    let rmod = Expr::load(5, Expr::Row);
    let w = Expr::load(0, Expr::fma(rmod.clone(), Expr::dim(k), Expr::Col));
    let mu = Expr::load(2, rmod.clone());
    let se = Expr::load(3, rmod.clone());
    let l2 = Expr::max(Expr::load(4, rmod), c(NOISE_FLOOR));
    let ts = Expr::add(mu, Expr::mul(Expr::div(se, l2), Expr::RedVal));
    KernelSpec {
        name: "bo_draw",
        dims: vec!["sqm", "qm", "k"],
        bufs: vec![
            buf("weights", DType::F32, Shape::Mat(qm, k), Access::Read),
            buf("znorm", DType::F32, Shape::Mat(sqm, k), Access::Read),
            buf("means", DType::F32, Shape::Vec(qm), Access::Read),
            buf("errors", DType::F32, Shape::Vec(qm), Access::Read),
            buf("l2", DType::F32, Shape::Vec(qm), Access::Read),
            buf("rmod", DType::U32, Shape::Vec(sqm), Access::Read),
            buf("zsum", DType::F32, Shape::Vec(sqm), Access::Write),
            buf("out", DType::F32, Shape::Vec(sqm), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: sqm,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(w, Expr::mat(1)),
            out_buf: 6,
            post: vec![(7, ts)],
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

/// Canonical `baux::ir::bo` kernel catalog for cross-target compiler and Lean
/// `TensorIr` audits.
#[must_use]
pub fn canonical_bo() -> Vec<KernelSpec> {
    vec![
        bo_raasp(),
        bo_qdist(),
        bo_wsum(),
        bo_wnorm(),
        bo_dot(),
        bo_post(),
        bo_thompson(),
        bo_chebmin(),
        bo_chebsum(),
        bo_trbest(),
        bo_regobj(),
        bo_topk(false),
        bo_topk(true),
        bo_momw(),
        bo_momy(),
        bo_moml2(),
        bo_momse(),
        bo_draw(),
    ]
}

/// Static dimensions for batched multi-trust-region Bayesian optimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoShape {
    /// Number of active trust regions `m >= 1`.
    pub regions: u32,
    /// Candidates per trust region `qtr >= 1` (`queries = regions * qtr`).
    pub qtr: u32,
    /// Nearest neighbors per query `k >= 1`.
    pub k: u32,
    /// Parameter space dimension `dim >= 1`.
    pub dim: u32,
}

impl BoShape {
    #[must_use]
    pub const fn queries(self) -> u32 {
        self.regions.saturating_mul(self.qtr)
    }
}

/// Hyperparameters for [`lower_bo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoCfg {
    pub epistemic: f32,
    pub aleatoric: f32,
    pub law: UncertaintyLaw,
    pub aff_a: f32,
    pub aff_b: f32,
    pub aff_c: f32,
    pub beta: f32,
}

impl Default for BoCfg {
    fn default() -> Self {
        Self {
            epistemic: 1.0,
            aleatoric: 0.0,
            law: UncertaintyLaw::InversePrecision,
            aff_a: 0.0,
            aff_b: 1.0,
            aff_c: 1.0,
            beta: 1.96,
        }
    }
}

/// Persistent SSA slots exposed by [`lower_bo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoSlots {
    pub cen: ValId,
    pub rad: ValId,
    pub lo: ValId,
    pub hi: ValId,
    pub udraw: ValId,
    pub mask: ValId,
    pub trid: ValId,
    pub qs: ValId,
    pub xs: ValId,
    pub ard: ValId,
    pub sscale: ValId,
    pub nvar: ValId,
    pub ys: ValId,
    pub qidx: ValId,
    pub znorm: ValId,
    pub mean: ValId,
    pub se: ValId,
    pub l2: ValId,
    pub ucb: ValId,
    pub ts: ValId,
    pub trbest: ValId,
}

/// Compiled multi-trust-region BO + ENN plan runnable on `State<Cpu>`,
/// `State<Metal>`, and `State<Cuda>`.
#[derive(Clone, Debug)]
pub struct BoPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: BoSlots,
    pub shape: BoShape,
}

/// Builds the constant index vectors `(trid [q], qidx [q * k])` for
/// [`BoShape`].
#[must_use]
pub fn bo_indices(shape: BoShape) -> (Vec<u32>, Vec<u32>) {
    let q = shape.queries();
    let qk = (q as usize).saturating_mul(shape.k as usize);
    let mut trid = Vec::with_capacity(q as usize);
    let mut qidx = Vec::with_capacity(qk);
    for tr in 0..shape.regions {
        for j in 0..shape.qtr {
            let qi = tr * shape.qtr + j;
            trid.push(tr);
            for _ in 0..shape.k {
                qidx.push(qi);
            }
        }
    }
    (trid, qidx)
}

fn view(dims: &[u64], bytes: u64, label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, bytes)
        .ok_or_else(|| format!("invalid bo view for {label}: dims={dims:?}"))
}

fn kstep(
    name: &'static str,
    spec_idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    reads: Vec<ValId>,
    writes: Vec<ValId>,
    barrier: bool,
) -> PlanStep {
    PlanStep {
        op: PlanOp::Kernel {
            name,
            spec_idx,
            dims,
            scalars,
        },
        reads,
        writes,
        lane: ArenaLane::Compute,
        barrier,
    }
}

/// Lowers multi-trust-region RAASP candidate perturbation,
/// ARD/Conformal/Hyperbolic ENN posterior (`InversePrecision`, `BiasVariance`,
/// `Geometric`), Affine calibration, UCB + Thompson (`enn_draw`) acquisition,
/// and per-trust-region candidate reduction into one pure `#![no_std]` SSA
/// [`CompiledPlan`].
pub fn lower_bo(shape: BoShape, cfg: BoCfg) -> Result<BoPlan, String> {
    if shape.regions == 0
        || shape.qtr == 0
        || shape.k == 0
        || shape.dim == 0
        || !cfg.epistemic.is_finite()
        || cfg.epistemic <= 0.0
        || !cfg.aleatoric.is_finite()
        || cfg.aleatoric < 0.0
        || !cfg.aff_a.is_finite()
        || !cfg.aff_b.is_finite()
        || !cfg.aff_c.is_finite()
        || cfg.aff_c <= 0.0
        || !cfg.beta.is_finite()
    {
        return Err(format!("invalid lower_bo inputs: {shape:?} {cfg:?}"));
    }
    let m = shape.regions;
    let qtr = shape.qtr;
    let q = m
        .checked_mul(qtr)
        .ok_or_else(|| String::from("bo regions * qtr overflow"))?;
    let k = shape.k;
    let d = shape.dim;
    let qk = q
        .checked_mul(k)
        .ok_or_else(|| String::from("bo q * k overflow"))?;

    let (linv, lbv, lgeo) = match cfg.law {
        UncertaintyLaw::InversePrecision => (1.0, 0.0, 0.0),
        UncertaintyLaw::BiasVariance => (0.0, 1.0, 0.0),
        UncertaintyLaw::Geometric => (0.0, 0.0, 1.0),
    };

    let v_md = view(&[u64::from(m), u64::from(d)], 4, "md")?;
    let v_d = view(&[u64::from(d)], 4, "d")?;
    let v_qd = view(&[u64::from(q), u64::from(d)], 4, "qd")?;
    let v_qkd = view(&[u64::from(qk), u64::from(d)], 4, "qkd")?;
    let v_qk = view(&[u64::from(qk)], 4, "qk")?;
    let v_q = view(&[u64::from(q)], 4, "q")?;
    let v_m = view(&[u64::from(m)], 4, "m")?;

    let (b, cen) =
        PlanBuilder::new("bo_batch").persistent(BlockLayout::f32(), v_md, Sharding::Replicated);
    let (b, rad) = b.persistent(BlockLayout::f32(), v_md, Sharding::Replicated);
    let (b, lo) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, hi) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, udraw) = b.persistent(BlockLayout::f32(), v_qd, Sharding::Replicated);
    let (b, mask) = b.persistent(BlockLayout::f32(), v_qd, Sharding::Replicated);
    let (b, trid) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, qs0) = b.persistent(BlockLayout::f32(), v_qd, Sharding::Replicated);
    let (b, qs1) = b.linear(qs0)?;
    let (b, xs) = b.persistent(BlockLayout::f32(), v_qkd, Sharding::Replicated);
    let (b, ard) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, sscale) = b.persistent(BlockLayout::f32(), v_qk, Sharding::Replicated);
    let (b, nvar) = b.persistent(BlockLayout::f32(), v_qk, Sharding::Replicated);
    let (b, ys) = b.persistent(BlockLayout::f32(), v_qk, Sharding::Replicated);
    let (b, qidx) = b.persistent(BlockLayout::f32(), v_qk, Sharding::Replicated);
    let (b, znorm) = b.persistent(BlockLayout::f32(), v_qk, Sharding::Replicated);

    let (b, mean0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, mean1) = b.linear(mean0)?;
    let (b, se0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, se1) = b.linear(se0)?;
    let (b, l20) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, l21) = b.linear(l20)?;
    let (b, ucb0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, ucb1) = b.linear(ucb0)?;
    let (b, ts0) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, ts1) = b.linear(ts0)?;
    let (b, trbest0) = b.persistent(BlockLayout::f32(), v_m, Sharding::Replicated);
    let (b, trbest1) = b.linear(trbest0)?;

    let (b, qd2) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, wraw) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, wsum) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, wnorm) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, w2nz) = b.scratch(BlockLayout::f32(), v_qk, ArenaLane::Compute);
    let (b, muraw) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, w2sum) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, vnoise) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, dvar) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, sqnz) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);
    let (b, zsum) = b.scratch(BlockLayout::f32(), v_q, ArenaLane::Compute);

    let plan = b
        .step(kstep(
            "bo_raasp",
            0,
            vec![("q", q), ("m", m), ("d", d)],
            vec![],
            vec![cen, rad, lo, hi, udraw, mask, trid],
            vec![qs1],
            false,
        ))
        .step(kstep(
            "bo_qdist",
            1,
            vec![("qk", qk), ("q", q), ("d", d)],
            vec![cfg.epistemic, cfg.aleatoric],
            vec![xs, qs1, ard, sscale, nvar, qidx],
            vec![qd2, wraw],
            true,
        ))
        .step(kstep(
            "bo_wsum",
            2,
            vec![("q", q), ("k", k)],
            vec![],
            vec![wraw],
            vec![wsum],
            true,
        ))
        .step(kstep(
            "bo_wnorm",
            3,
            vec![("qk", qk), ("q", q)],
            vec![cfg.aleatoric],
            vec![wraw, wsum, nvar, qidx],
            vec![wnorm, w2nz],
            true,
        ))
        .step(kstep(
            "bo_dot",
            4,
            vec![("q", q), ("k", k)],
            vec![],
            vec![wnorm, ys],
            vec![muraw],
            true,
        ))
        .step(kstep(
            "bo_dot",
            4,
            vec![("q", q), ("k", k)],
            vec![],
            vec![wnorm, wnorm],
            vec![w2sum],
            true,
        ))
        .step(kstep(
            "bo_dot",
            4,
            vec![("q", q), ("k", k)],
            vec![],
            vec![wnorm, nvar],
            vec![vnoise],
            true,
        ))
        .step(kstep(
            "bo_dot",
            4,
            vec![("q", q), ("k", k)],
            vec![],
            vec![wnorm, qd2],
            vec![dvar],
            true,
        ))
        .step(kstep(
            "bo_wsum",
            2,
            vec![("q", q), ("k", k)],
            vec![],
            vec![w2nz],
            vec![sqnz],
            true,
        ))
        .step(kstep(
            "bo_post",
            5,
            vec![("q", q)],
            vec![
                cfg.epistemic,
                cfg.aleatoric,
                linv,
                lbv,
                lgeo,
                cfg.aff_a,
                cfg.aff_b,
                cfg.aff_c,
                cfg.beta,
            ],
            vec![muraw, wsum, w2sum, vnoise, dvar, sqnz],
            vec![mean1, se1, l21, ucb1],
            true,
        ))
        .step(kstep(
            "bo_thompson",
            6,
            vec![("q", q), ("k", k)],
            vec![],
            vec![wnorm, znorm, mean1, se1, l21],
            vec![zsum, ts1],
            true,
        ))
        .step(kstep(
            "bo_trbest",
            7,
            vec![("m", m), ("qtr", qtr)],
            vec![],
            vec![ucb1],
            vec![trbest1],
            true,
        ))
        .compile()?;

    let def = TileSchedule::default();
    let specs = vec![
        (bo_raasp(), def),
        (bo_qdist(), def),
        (bo_wsum(), def),
        (bo_wnorm(), def),
        (bo_dot(), def),
        (bo_post(), def),
        (bo_thompson(), def),
        (bo_trbest(), def),
    ];

    Ok(BoPlan {
        plan,
        specs,
        slots: BoSlots {
            cen,
            rad,
            lo,
            hi,
            udraw,
            mask,
            trid,
            qs: qs0,
            xs,
            ard,
            sscale,
            nvar,
            ys,
            qidx,
            znorm,
            mean: mean0,
            se: se0,
            l2: l20,
            ucb: ucb0,
            ts: ts0,
            trbest: trbest0,
        },
        shape,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::ir::{cpu, hlo, metal, tileir};
    use crate::semantics::neighbor::DistanceMetric;
    use crate::semantics::neighbor::query::{PostModel, posterior_eval};
    use crate::semantics::target::{Cpu, State};

    #[test]
    fn bo_emit() {
        let specs = canonical_bo();
        let env = [
            ("q", 8),
            ("m", 2),
            ("qtr", 4),
            ("k", 4),
            ("qk", 32),
            ("d", 6),
            ("nobj", 3),
            ("count", 64),
            ("rows", 2),
            ("cols", 8),
            ("qm", 16),
            ("sqm", 32),
            ("ink", 8),
            ("nobs", 16),
            ("met", 2),
        ];
        for spec in &specs {
            spec.validate().expect(spec.name);
            let _ = hlo::emit_hlo(spec, &env).expect(spec.name);
            for sm in [80u32, 90, 100] {
                let _ =
                    tileir::emit_bytecode(spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
            }
            match cpu::emit_rust(spec) {
                Ok(rs) => assert!(rs.contains(spec.name)),
                Err(_) => assert!(matches!(spec.pattern, Pattern::TopK { .. })),
            }
        }
        let prog = crate::semantics::ir::Program {
            name: "bo_all",
            kernels: specs,
        };
        let msl = metal::emit_program(&prog).unwrap();
        assert!(msl.contains("bo_post"));
        assert!(msl.contains("bo_thompson"));
        assert!(msl.contains("bo_trbest"));
    }

    #[test]
    fn topk_parity() {
        use crate::semantics::neighbor::TopK;

        // Smallest-k with ties: must match host `TopK` (ascending, smaller
        // index first on ties) exactly.
        let spec = bo_topk(false);
        spec.validate().expect("bo_topk_min");
        let env = [("rows", 2), ("cols", 8), ("k", 3)];
        let inp = vec![
            3.0f32, 1.0, 1.0, 4.0, 2.0, 5.0, 0.5, 9.0, 2.0, 2.0, 0.25, 7.0, 2.0, 1.0, 8.0, 0.25,
        ];
        let mut f_bufs = vec![inp.clone(), vec![0.0f32; 6], vec![0.0f32; 6]];
        let mut u_bufs = vec![Vec::new(), Vec::new(), Vec::new()];
        cpu::eval_kernel(&spec, &env, &[], &mut f_bufs, &mut u_bufs).expect("eval min");
        for r in 0..2 {
            let mut tk = TopK::<f32, 128>::new(3);
            for c in 0..8 {
                tk = tk.push(inp[r * 8 + c], c as u32);
            }
            let host = tk.as_slice();
            for j in 0..3 {
                assert_eq!(
                    f_bufs[2][r * 3 + j],
                    host[j].1 as f32,
                    "min idx row{r} rank{j}"
                );
                assert_eq!(
                    f_bufs[1][r * 3 + j].to_bits(),
                    host[j].0.to_bits(),
                    "min val row{r} rank{j}"
                );
            }
        }
        assert!(metal::emit_metal(&spec).unwrap().contains("bo_topk_min"));
        let hlo_text = hlo::emit_hlo(&spec, &env).expect("hlo topk");
        assert!(hlo_text.contains("stablehlo.top_k"), "{hlo_text}");
        assert!(hlo_text.contains("stablehlo.negate"), "{hlo_text}");

        // Largest-k on mixed-sign data (host TopK filters negatives; manual
        // expectation).
        let spec = bo_topk(true);
        spec.validate().expect("bo_topk_max");
        let inp2 = vec![
            1.0f32, -2.0, 3.0, 3.0, 0.5, -1.0, 2.0, 3.0, -5.0, 0.0, 0.0, 9.0, -2.0, 9.0, 1.0, 4.0,
        ];
        let mut f_bufs = vec![inp2, vec![0.0f32; 6], vec![0.0f32; 6]];
        let mut u_bufs = vec![Vec::new(), Vec::new(), Vec::new()];
        cpu::eval_kernel(&spec, &env, &[], &mut f_bufs, &mut u_bufs).expect("eval max");
        // row0 largest 3: (3,2),(3,3),(3,7); row1: (9,3),(9,5),(4,7)
        assert_eq!(f_bufs[2], vec![2.0, 3.0, 7.0, 3.0, 5.0, 7.0]);
        assert_eq!(f_bufs[1], vec![3.0, 3.0, 3.0, 9.0, 9.0, 4.0]);

        // Boundaries: k=0 empty, k=cols full order, all-NaN first-unused, k>cols
        // rejected.
        let spec = bo_topk(false);
        let mut f_bufs = vec![inp.clone(), Vec::new(), Vec::new()];
        let mut u_bufs = vec![Vec::new(), Vec::new(), Vec::new()];
        cpu::eval_kernel(
            &spec,
            &[("rows", 2), ("cols", 8), ("k", 0)],
            &[],
            &mut f_bufs,
            &mut u_bufs,
        )
        .expect("eval k=0");
        assert!(f_bufs[1].is_empty() && f_bufs[2].is_empty());

        let mut f_bufs = vec![inp.clone(), vec![0.0f32; 16], vec![0.0f32; 16]];
        cpu::eval_kernel(
            &spec,
            &[("rows", 2), ("cols", 8), ("k", 8)],
            &[],
            &mut f_bufs,
            &mut u_bufs,
        )
        .expect("eval k=cols");
        assert_eq!(f_bufs[2][..8], [6.0, 1.0, 2.0, 4.0, 0.0, 3.0, 5.0, 7.0]);

        let mut f_bufs = vec![vec![f32::NAN, f32::NAN], vec![0.0f32; 1], vec![0.0f32; 1]];
        cpu::eval_kernel(
            &spec,
            &[("rows", 1), ("cols", 2), ("k", 1)],
            &[],
            &mut f_bufs,
            &mut u_bufs,
        )
        .expect("eval all-nan");
        assert_eq!(f_bufs[2], vec![0.0]);
        assert!(f_bufs[1][0].is_nan());

        let err_env = [("rows", 2), ("cols", 8), ("k", 9)];
        let mut f_bufs = vec![inp.clone(), vec![0.0f32; 18], vec![0.0f32; 18]];
        let err = cpu::eval_kernel(&spec, &err_env, &[], &mut f_bufs, &mut u_bufs)
            .expect_err("k>cols must fail");
        assert!(err.contains("k (9) > cols (8)"), "{err}");
        assert!(metal::launch(&spec, &err_env).is_err());
    }

    #[test]
    fn bo_parity() {
        let shape = BoShape {
            regions: 3,
            qtr: 4,
            k: 5,
            dim: 6,
        };
        for law in [
            UncertaintyLaw::InversePrecision,
            UncertaintyLaw::BiasVariance,
            UncertaintyLaw::Geometric,
        ] {
            let cfg = BoCfg {
                epistemic: 0.8,
                aleatoric: 0.05,
                law,
                aff_a: -0.25,
                aff_b: 1.4,
                aff_c: 0.9,
                beta: 1.96,
            };
            let bp = lower_bo(shape, cfg).expect("lower_bo");
            let (trid, qidx) = bo_indices(shape);
            let m = shape.regions as usize;
            let qtr = shape.qtr as usize;
            let q = shape.queries() as usize;
            let k = shape.k as usize;
            let d = shape.dim as usize;
            let qk = q * k;

            let cen: Vec<f32> = (0..m * d)
                .map(|i| ((i * 7 + 3) % 19) as f32 / 19.0)
                .collect();
            let rad: Vec<f32> = vec![0.25; m * d];
            let lo: Vec<f32> = vec![0.0; d];
            let hi: Vec<f32> = vec![1.0; d];
            let udraw: Vec<f32> = (0..q * d)
                .map(|i| ((i * 11 + 5) % 23) as f32 / 23.0)
                .collect();
            let mask: Vec<f32> = (0..q * d)
                .map(|i| if (i + 1) % 3 != 0 { 1.0 } else { 0.0 })
                .collect();
            let xs: Vec<f32> = (0..qk * d)
                .map(|i| ((i * 13 + 7) % 29) as f32 / 29.0)
                .collect();
            let ard: Vec<f32> = (0..d).map(|c_i| 0.5 + 0.25 * (c_i as f32)).collect();
            let sscale: Vec<f32> = (0..qk).map(|i| 0.8 + 0.1 * ((i % 5) as f32)).collect();
            let nvar: Vec<f32> = (0..qk).map(|i| 0.01 * ((i % 4) as f32 + 1.0)).collect();
            let ys: Vec<f32> = (0..qk)
                .map(|i| (((i * 17 + 2) % 31) as f32 / 15.5) - 1.0)
                .collect();
            let znorm: Vec<f32> = (0..qk)
                .map(|i| (((i * 19 + 1) % 37) as f32 / 18.5) - 1.0)
                .collect();

            let mut st = State::new(Cpu, bp.plan, &bp.specs, Vec::new()).expect("state");
            st.write_f32(bp.slots.cen, &cen).unwrap();
            st.write_f32(bp.slots.rad, &rad).unwrap();
            st.write_f32(bp.slots.lo, &lo).unwrap();
            st.write_f32(bp.slots.hi, &hi).unwrap();
            st.write_f32(bp.slots.udraw, &udraw).unwrap();
            st.write_f32(bp.slots.mask, &mask).unwrap();
            st.write_u32(bp.slots.trid, &trid).unwrap();
            st.write_f32(bp.slots.xs, &xs).unwrap();
            st.write_f32(bp.slots.ard, &ard).unwrap();
            st.write_f32(bp.slots.sscale, &sscale).unwrap();
            st.write_f32(bp.slots.nvar, &nvar).unwrap();
            st.write_f32(bp.slots.ys, &ys).unwrap();
            st.write_u32(bp.slots.qidx, &qidx).unwrap();
            st.write_f32(bp.slots.znorm, &znorm).unwrap();
            st = st.run().expect("run");

            let got_qs = st.read_f32(bp.slots.qs, q * d).unwrap();
            let got_mean = st.read_f32(bp.slots.mean, q).unwrap();
            let got_se = st.read_f32(bp.slots.se, q).unwrap();
            let got_l2 = st.read_f32(bp.slots.l2, q).unwrap();
            let got_ucb = st.read_f32(bp.slots.ucb, q).unwrap();
            let got_ts = st.read_f32(bp.slots.ts, q).unwrap();
            let got_trbest = st.read_f32(bp.slots.trbest, m).unwrap();

            for qi in 0..q {
                let tr = trid[qi] as usize;
                for c_i in 0..d {
                    let cv = cen[tr * d + c_i];
                    let rv = rad[tr * d + c_i];
                    let blo = lo[c_i].max(cv - rv);
                    let bhi = hi[c_i].min(cv + rv);
                    let pert = blo + udraw[qi * d + c_i] * (bhi - blo);
                    let want_q = cv + mask[qi * d + c_i] * (pert - cv);
                    assert!(
                        (got_qs[qi * d + c_i] - want_q).abs() < 1e-5,
                        "raasp mismatch at ({qi}, {c_i})"
                    );
                }

                let mut dists64 = Vec::with_capacity(k);
                let mut ys64 = Vec::with_capacity(k);
                let mut vars64 = Vec::with_capacity(k);
                for j in 0..k {
                    let r = qi * k + j;
                    let mut d2 = 0.0f64;
                    for c_i in 0..d {
                        let df = f64::from(xs[r * d + c_i]) - f64::from(got_qs[qi * d + c_i]);
                        d2 += f64::from(ard[c_i]) * df * df;
                    }
                    dists64.push(d2 / f64::from(sscale[r]));
                    ys64.push(f64::from(ys[r]));
                    vars64.push(f64::from(nvar[r]));
                }
                let post = posterior_eval::<f64>(
                    PostModel {
                        metric: DistanceMetric::Euclidean,
                        law,
                        neighbors: k,
                        epistemic: f64::from(cfg.epistemic),
                        aleatoric: f64::from(cfg.aleatoric),
                        scale: 1.0,
                        adaptive: false,
                    },
                    &dists64,
                    None,
                    1.0,
                    &ys64,
                    Some(&vars64),
                    None,
                );
                let want_mean = f64::from(cfg.aff_a) + f64::from(cfg.aff_b) * post.mu;
                let want_se = f64::from(cfg.aff_c) * post.se_total;
                let want_ucb = want_mean + f64::from(cfg.beta) * want_se;
                assert!(
                    (f64::from(got_mean[qi]) - want_mean).abs() < 1e-4,
                    "law={law:?} q={qi} mean got={} want={want_mean}",
                    got_mean[qi]
                );
                assert!(
                    (f64::from(got_se[qi]) - want_se).abs() < 1e-4,
                    "law={law:?} q={qi} se got={} want={want_se}",
                    got_se[qi]
                );
                assert!(
                    (f64::from(got_ucb[qi]) - want_ucb).abs() < 2e-4,
                    "law={law:?} q={qi} ucb got={} want={want_ucb}",
                    got_ucb[qi]
                );
                let mut z_dot = 0.0f32;
                let mut w_raw_sum = 0.0f32;
                let mut w_raw = vec![0.0f32; k];
                for j in 0..k {
                    let r = qi * k + j;
                    let w = 1.0
                        / (PREC_EPS
                            + cfg.epistemic * (dists64[j] as f32)
                            + cfg.aleatoric
                            + nvar[r])
                            .max(NOISE_FLOOR);
                    w_raw[j] = w;
                    w_raw_sum += w;
                }
                for j in 0..k {
                    let r = qi * k + j;
                    z_dot += (w_raw[j] / w_raw_sum) * znorm[r];
                }
                let want_ts = got_mean[qi] + (got_se[qi] / got_l2[qi]) * z_dot;
                assert!(
                    (got_ts[qi] - want_ts).abs() < 1e-4,
                    "law={law:?} q={qi} ts got={} want={want_ts}",
                    got_ts[qi]
                );
            }

            for tr in 0..m {
                let want_best = (0..qtr)
                    .map(|j| got_ucb[tr * qtr + j])
                    .fold(f32::NEG_INFINITY, f32::max);
                assert!(
                    (got_trbest[tr] - want_best).abs() < 1e-5,
                    "tr={tr} trbest got={} want={want_best}",
                    got_trbest[tr]
                );
            }
        }
    }
}
