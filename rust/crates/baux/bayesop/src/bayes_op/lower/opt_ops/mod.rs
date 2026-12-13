//! Pure-functional (`#![no_std]`) architecture-independent optimizer
//! `KernelSpec` definitions and [`OptMode`] taxonomy (`opt_ops`).
//!
//! Sits immediately above `ir` with zero imports from architecture lowerers
//! (`lower_ir`, `lower_mhc`, `lower_stream`, `mhc_site`) or `update`.

mod expr;
mod norm;
mod proj;
mod spec;
mod step;

use alloc::vec;

use self::expr::c;
use baux_ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};

pub use expr::OptMode;
pub(crate) use expr::{MND_EPS, REL_ALPHA, REL_SEC, TIED_RIDGE, VAR_FLOOR};
pub use norm::{
    ada_bscale, ada_scale, anorm_dual, block_anorm, gated_norm, mat_anorm, mat_rnorm, norm_grad,
    norm_part, norm_sum, row_ssq, vec_sum,
};
pub(crate) use norm::{block_rnorm, block_sum, norm_parts, rnorm_dual};
pub use proj::{gs_bproj, gs_edot, gs_mdot, gs_proj, tied_clip, tied_free, tied_step, tied_tau};
pub use spec::{
    mat_snorm, mv_col, mv_init, mv_row, poly_qpair, poly_rmsq, poly_rstep, poly_vstep, rel_fuse,
    rel_invb, rel_kdiff, rmt_fuse, rmt_kdiff, rmt_qgate, rmt_shift, tall_gfix, tall_gram,
    tall_step, tall_tr,
};
pub(crate) use step::{axpby_bf, axpby_pol};
pub use step::{
    col_sqema, gated_copy, gated_mom, gated_polya, gated_step, mnd_apply, mnd_gcols, mnd_grows,
    mona_ssa, rel_mom,
};

/// Damped inverse RMS diagonal gauge `dst[r] = rsqrt(0.5 * (sq[r] /
/// max(tot[r / side] * inv, 1e-12) + 1))` (`GaugePolar.gauge_equiv`): equals
/// `1` identically when isotropic, reaches `sqrt(2)` on dead rows, and
/// suppresses Zipf outlier rows.
#[must_use]
pub fn poly_gvec() -> KernelSpec {
    let (m, batch) = (Dim::Sym("m"), Dim::Sym("batch"));
    let one = Dim::Lit(1);
    let batch_idx = Expr::load(2, Expr::Row);
    let tot = Expr::load(1, batch_idx);
    let norm = Expr::max(Expr::mul(tot, Expr::Param(0)), c(1.0e-12));
    let damp = Expr::add(Expr::div(Expr::load(0, Expr::Row), norm), c(1.0));
    let out = Expr::un(UnOp::Rsqrt, Expr::mul(c(0.5), damp));
    KernelSpec {
        name: "poly_gvec",
        dims: vec!["m", "batch"],
        bufs: vec![
            buf("sq", DType::F32, Shape::Vec(m), Access::Read),
            buf("tot", DType::F32, Shape::Vec(batch), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("inv")],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: one,
            stores: vec![(3, out)],
        },
    }
}

/// Row gauge scaling `dst[r, c] = src[r, c] * g[r]` (`GaugePolar.gauge_equiv`).
#[must_use]
pub fn poly_grow() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let out = Expr::mul(Expr::mat(0), Expr::mat(1));
    KernelSpec {
        name: "poly_grow",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("g", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, out)],
        },
    }
}

/// Batched column sum of squares `c_sq[b, j] = sum_i n_r[b, i, j]^2`
/// (`GaugePolar.gauge_equiv`) in one `O(batch * side * big)` pass.
#[must_use]
pub fn poly_cssq() -> KernelSpec {
    let (batch, side, big) = (Dim::Sym("batch"), Dim::Sym("side"), Dim::Sym("big"));
    let x = Expr::buf(0);
    KernelSpec {
        name: "poly_cssq",
        dims: vec!["batch", "side", "big"],
        bufs: vec![
            buf(
                "n_r",
                DType::F32,
                Shape::BatchedMat(batch, side, big),
                Access::Read,
            ),
            buf("c_sq", DType::F32, Shape::Mat(batch, big), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: batch,
            reduce: side,
            inner: big,
            ops: vec![ReduceOp::Sum],
            map_in: vec![Expr::mul(x.clone(), x)],
            out_bufs: vec![1],
        },
    }
}

/// Column gauge scaling `dst[r, c] = src[r, c] * g[c]`
/// (`GaugePolar.gauge_equiv`).
#[must_use]
pub fn poly_gcol() -> KernelSpec {
    let (m, n, batch) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("batch"));
    let b_idx = Expr::load(2, Expr::Row);
    let col_at = Expr::fma(b_idx, Expr::dim(n), Expr::Col);
    let out = Expr::mul(Expr::mat(0), Expr::load(1, col_at));
    KernelSpec {
        name: "poly_gcol",
        dims: vec!["m", "n", "batch"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("g", DType::F32, Shape::Mat(batch, n), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, out)],
        },
    }
}

/// Bilinear gauge pullback `dst[r, c] = dr[r] * src[r, c] * dc[b, c]`
/// (`GaugePolar.gauge_descent`).
#[must_use]
pub fn poly_gpull() -> KernelSpec {
    let (m, n, batch) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("batch"));
    let b_idx = Expr::load(3, Expr::Row);
    let col_at = Expr::fma(b_idx, Expr::dim(n), Expr::Col);
    let rows = Expr::mul(Expr::mat(0), Expr::load(1, Expr::Row));
    let out = Expr::mul(rows, Expr::load(2, col_at));
    KernelSpec {
        name: "poly_gpull",
        dims: vec!["m", "n", "batch"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("dr", DType::F32, Shape::Vec(m), Access::Read),
            buf("dc", DType::F32, Shape::Mat(batch, n), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(4, out)],
        },
    }
}

/// Exact per-batch Frobenius step matching `dst = src * sqrt(max(uw_sq[b],
/// 1e-12) / max(up_sq[b], 1e-12))`, returning `src` bit-identically when
/// `up_sq[b] <= 1e-12` (`GaugePolar.gauge_descent`).
#[must_use]
pub fn poly_fmatch() -> KernelSpec {
    let (m, n, batch) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("batch"));
    let batch_idx = Expr::load(3, Expr::Row);
    let uw = Expr::load(1, batch_idx.clone());
    let up = Expr::load(2, batch_idx);
    let ratio = Expr::div(Expr::max(uw, c(1.0e-12)), Expr::max(up.clone(), c(1.0e-12)));
    let scale = Expr::sel(
        Expr::sub(up, c(1.0e-12)),
        Expr::un(UnOp::Sqrt, ratio),
        c(1.0),
    );
    KernelSpec {
        name: "poly_fmatch",
        dims: vec!["m", "n", "batch"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("uw_sq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("up_sq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(4, Expr::mul(Expr::mat(0), scale))],
        },
    }
}

/// Per-matrix geometric bulk relativistic mass
/// `sblk2[b] = max(s2, alpha2 * sqrt(rms2 * sigk2))` where
/// `sigk2 = max(sqrt(k / inv_ssq[b]) - s2, s2)` (`PolyPolar.schatten_tail`,
/// `geom_ball`, `relstrip_iso`): preserves exact isotropic energy `m / (1 +
/// alpha^2)` while damping leaked power-law spikes by `sqrt(sigk / rms)`.
#[must_use]
pub fn poly_sblk() -> KernelSpec {
    let batch = Dim::Sym("batch");
    let one = Dim::Lit(1);
    let rem = Expr::max(Expr::sub(c(1.0), Expr::mat(0)), c(0.0));
    let rms2 = Expr::mul(rem, Expr::Param(1));
    let isq = Expr::load(1, Expr::Row);
    let lam_hat = Expr::sel(
        Expr::sub(isq.clone(), c(1.0e-20)),
        Expr::un(
            UnOp::Sqrt,
            Expr::div(Expr::Param(2), Expr::max(isq, c(1.0e-20))),
        ),
        Expr::Param(0),
    );
    let sigk2 = Expr::max(Expr::sub(lam_hat, Expr::Param(0)), Expr::Param(0));
    let geom = Expr::mul(
        Expr::Param(3),
        Expr::un(UnOp::Sqrt, Expr::max(Expr::mul(rms2, sigk2), c(0.0))),
    );
    let sblk2 = Expr::max(Expr::max(Expr::Param(0), geom), c(1.0e-12));
    KernelSpec {
        name: "poly_sblk",
        dims: vec!["batch"],
        bufs: vec![
            buf("csq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("inv_ssq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("sblk2", DType::F32, Shape::Vec(batch), Access::Write),
        ],
        scalars: vec![sp("s2"), sp("inv_rem"), sp("k_f"), sp("alpha2")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: one,
            stores: vec![(2, sblk2)],
        },
    }
}

/// Adds per-matrix diagonal relativistic shift `sblk2[b_mat[row]] * I_b` to
/// each contiguous `b x b` block Gram matrix (`PolyPolar.relBlock`).
#[must_use]
pub fn poly_bshift() -> KernelSpec {
    let (bp, bb, batch) = (Dim::Sym("bp"), Dim::Sym("bb"), Dim::Sym("batch"));
    let shift = Expr::load(2, Expr::load(3, Expr::Row));
    let out = Expr::fma(Expr::load(1, Expr::Col), shift, Expr::mat(0));
    KernelSpec {
        name: "poly_bshift",
        dims: vec!["bp", "bb", "batch"],
        bufs: vec![
            buf("g_b", DType::F32, Shape::Mat(bp, bb), Access::Read),
            buf("eye_b", DType::F32, Shape::Vec(bb), Access::Read),
            buf("sblk2", DType::F32, Shape::Vec(batch), Access::Read),
            buf("b_mat", DType::U32, Shape::Vec(bp), Access::Read),
            buf("dst", DType::F32, Shape::Mat(bp, bb), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: bp,
            cols: bb,
            stores: vec![(4, out)],
        },
    }
}

#[cfg(test)]
pub(crate) use expr::{MND_FLOOR, MND_HI};
