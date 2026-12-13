//! Device-gated momentum, MND variance, Polya--Gamma, and weight-step specs.

use alloc::vec;

use super::expr::{MND_FLOOR, VAR_FLOOR, c, clamp_sym, fin_mask, gated_ema, mnd_prod};
use baux_ir::ops;
use baux_ir::target::CTRL_LEN;
use baux_ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};

/// Device-gated secant-optimistic momentum (`HyperFaml.secant_cancel`):
/// updates `mom = mu * mom + g` and `prev_g = g` when `gscale > 0` and finite,
/// emitting `upd = mu * mom_next + g + sec_gamma * (g - prev_g_old)`.
#[must_use]
pub fn rel_mom() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let mu = Expr::Param(0);
    let g = Expr::mat(0);
    let m_old = Expr::mat(1);
    let p_old = Expr::mat(2);
    let gs = Expr::load(3, Expr::ConstU32(0));
    let m_cand = Expr::fma(mu.clone(), m_old.clone(), g.clone());
    let m_next = Expr::sel(
        gs.clone(),
        Expr::sel(fin_mask(m_cand.clone()), m_cand, m_old.clone()),
        m_old,
    );
    let p_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(g.clone()), g.clone(), p_old.clone()),
        p_old.clone(),
    );
    let hint = Expr::fma(Expr::Param(1), Expr::sub(g.clone(), p_old), g);
    let upd = Expr::fma(mu, m_next.clone(), hint);
    KernelSpec {
        name: "rel_mom",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mom", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("prev_g", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("mu"), sp("sec_gamma")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, m_next), (2, p_next), (4, upd)],
        },
    }
}

/// Pure-SSA device-resident Grothendieck--MND bi-diagonal scaling (`[PGO26]`):
/// reads `r_mean[0]` and `c_mean[0]` from device buffers (zero host readback).
#[must_use]
pub fn mnd_apply() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let prod = mnd_prod(
        Expr::load(1, Expr::Row),
        Expr::load(2, Expr::Col),
        Expr::load(3, Expr::ConstU32(0)),
        Expr::load(4, Expr::ConstU32(0)),
        Expr::Param(0),
    );
    let fac = Expr::un(UnOp::Rsqrt, Expr::un(UnOp::Sqrt, prod));
    KernelSpec {
        name: "mnd_apply",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("row_v", DType::F32, Shape::Vec(m), Access::Read),
            buf("col_v", DType::F32, Shape::Vec(n), Access::Read),
            buf("r_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("c_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(5, Expr::mul(Expr::mat(0), fac))],
        },
    }
}

/// Pure-SSA dual-EMA blend (`[LTX+26]` MONA): reads `grad`, updates `ema`
/// in-place when `gscale[0] > 0` and candidate is finite, writes
/// `out = 0.5 * (grad + ema)`.
#[must_use]
pub fn mona_ssa() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let g = Expr::mat(0);
    let e = Expr::mat(1);
    let gs = Expr::load(3, Expr::ConstU32(0));
    let beta = Expr::Param(0);
    let blended = Expr::mul(c(0.5), Expr::add(g.clone(), e.clone()));
    let e_cand = Expr::fma(
        beta.clone(),
        e.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), g),
    );
    let e_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(e_cand.clone()), e_cand, e.clone()),
        e,
    );
    KernelSpec {
        name: "mona_ssa",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ema", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("out", DType::F32, Shape::Mat(m, n), Access::Write),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, e_next), (2, blended)],
        },
    }
}

/// Device-gated decoupled weight update reading `lr = ctrl[slot] * gscale[0]`:
/// when `ctrl_guard` zeroes `gscale` or candidate is non-finite, `w` stays
/// bit-identical (pre-commit).
#[must_use]
pub fn gated_step() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let gs = Expr::load(3, Expr::ConstU32(0));
    let lr = Expr::mul(Expr::load(2, Expr::Param(0)), gs.clone());
    let w_old = Expr::mat(0);
    let keep = Expr::sub(c(1.0), Expr::mul(lr.clone(), Expr::Param(1)));
    let step = Expr::mul(Expr::mul(lr, Expr::Param(2)), Expr::mat(1));
    let cand = Expr::sub(Expr::mul(w_old.clone(), keep), step);
    let w_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(cand.clone()), cand, w_old.clone()),
        w_old,
    );
    KernelSpec {
        name: "gated_step",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("lr_slot"), sp("decay"), sp("gain")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_next)],
        },
    }
}

fn polya_weight(w_old: Expr, msg: Expr, p_in: Expr, gs: Expr, gp_ok: Expr) -> Expr {
    let lr = Expr::mul(Expr::load(4, Expr::Param(2)), gs.clone());
    let s0_val = clamp_sym(Expr::div(msg, Expr::add(Expr::Param(1), p_in)), 1.0e9);
    let s0 = Expr::var(0);
    let lr_v = Expr::var(1);
    let cap = Expr::un(
        UnOp::Sqrt,
        Expr::fma(Expr::mul(s0.clone(), s0.clone()), c(0.0625), c(1.0)),
    );
    let keep = Expr::sub(c(1.0), Expr::mul(lr_v.clone(), Expr::Param(3)));
    let w_cand = Expr::sub(
        Expr::mul(w_old.clone(), keep),
        Expr::mul(lr_v, Expr::div(s0, cap)),
    );
    Expr::let_in(
        0,
        s0_val,
        Expr::let_in(
            1,
            lr,
            Expr::sel(gs, Expr::sel(gp_ok, w_cand, w_old.clone()), w_old),
        ),
    )
}

/// Device-gated diagonal Polya--Gamma natural-precision belief update.
#[must_use]
pub fn gated_polya() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let beta = Expr::Param(0);
    let gs = Expr::load(5, Expr::ConstU32(0));
    let m_old = Expr::mat(1);
    let g_in = Expr::mat(2);
    let p_in = Expr::load(3, Expr::Col);
    // Gate directly on leaf finiteness (`g_in`, `p_in`) so the expression tree
    // stays linear in size (`0 B` register spills on TileIR) while rejecting
    // NaN/Inf inputs bit-identically and clamping huge finite inputs cleanly.
    let g_ok = fin_mask(g_in.clone());
    let gp_ok = fin_mask(Expr::add(g_in.clone(), p_in.clone()));
    let msg_cand = Expr::fma(
        beta.clone(),
        m_old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), g_in),
    );
    let msg = Expr::sel(gs.clone(), Expr::sel(g_ok, msg_cand, m_old.clone()), m_old);
    let w_next = polya_weight(Expr::mat(0), msg.clone(), p_in, gs, gp_ok);
    KernelSpec {
        name: "gated_polya",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("msg", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("prec", DType::F32, Shape::Vec(n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta"), sp("ridge"), sp("lr_slot"), sp("decay")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_next), (1, msg)],
        },
    }
}

/// Device-gated column squared-residual EMA for diagonal Polya--Gamma
/// precision tracking: preserves `prec` bit-identically when `gscale[0] == 0`
/// or the batch reduction is non-finite.
#[must_use]
pub fn col_sqema() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let one = Dim::Lit(1);
    let g = Expr::load(0, Expr::fma(Expr::Col, Expr::dim(n), Expr::Row));
    let inv_m = Expr::div(c(1.0), Expr::max(Expr::dim(m), c(1.0)));
    let next = gated_ema(
        Expr::Param(0),
        Expr::buf(2),
        Expr::RedVal,
        Expr::load(3, Expr::ConstU32(0)),
        VAR_FLOOR,
    );
    KernelSpec {
        name: "col_sqema",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_p", DType::F32, Shape::Vec(n), Access::Write),
            buf("prec", DType::F32, Shape::Vec(n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mul(g.clone(), g), inv_m),
            out_buf: 1,
            post: vec![(2, next)],
        },
    }
}

/// Device-gated Nesterov momentum update: preserves `mom` bit-identically when
/// `gscale[0] == 0` or the candidate is non-finite.
#[must_use]
pub fn gated_mom() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let mu = Expr::Param(0);
    let g = Expr::mat(0);
    let m_old = Expr::mat(1);
    let gs = Expr::load(2, Expr::ConstU32(0));
    let m_cand = Expr::fma(mu.clone(), m_old.clone(), g.clone());
    let m_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(m_cand.clone()), m_cand, m_old.clone()),
        m_old,
    );
    let upd = Expr::fma(mu, m_next.clone(), g);
    KernelSpec {
        name: "gated_mom",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mom", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("mu")],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, m_next), (3, upd)],
        },
    }
}

/// Device-gated centered row-variance EMA for MND (`[PGO26]` Prop. 5.1) with
/// `mean_scale = 1 - mu` normalizing the unnormalized `gated_mom` sum:
/// preserves `row_v` bit-identically on spike or non-finite batches.
#[must_use]
pub fn mnd_grows() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let diff = Expr::sub(Expr::mat(0), Expr::mul(Expr::Param(1), Expr::mat(1)));
    let inv_n = Expr::div(c(1.0), Expr::max(Expr::dim(n), c(1.0)));
    let next = gated_ema(
        Expr::Param(0),
        Expr::buf(3),
        Expr::RedVal,
        Expr::load(4, Expr::ConstU32(0)),
        MND_FLOOR,
    );
    KernelSpec {
        name: "mnd_grows",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mean", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_v", DType::F32, Shape::Vec(m), Access::Write),
            buf("row_v", DType::F32, Shape::Vec(m), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta"), sp("mscale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mul(diff.clone(), diff), inv_n),
            out_buf: 2,
            post: vec![(3, next)],
        },
    }
}

/// Device-gated centered column-variance EMA for MND (`[PGO26]` Prop. 5.1)
/// directly on row-major `[m, n]`: preserves `col_v` bit-identically on spike
/// or non-finite batches.
#[must_use]
pub fn mnd_gcols() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let one = Dim::Lit(1);
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    let diff = Expr::sub(
        Expr::load(0, idx.clone()),
        Expr::mul(Expr::Param(1), Expr::load(1, idx)),
    );
    let inv_m = Expr::div(c(1.0), Expr::max(Expr::dim(m), c(1.0)));
    let next = gated_ema(
        Expr::Param(0),
        Expr::buf(3),
        Expr::RedVal,
        Expr::load(4, Expr::ConstU32(0)),
        MND_FLOOR,
    );
    KernelSpec {
        name: "mnd_gcols",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mean", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_v", DType::F32, Shape::Vec(n), Access::Write),
            buf("col_v", DType::F32, Shape::Vec(n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("beta"), sp("mscale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mul(diff.clone(), diff), inv_m),
            out_buf: 2,
            post: vec![(3, next)],
        },
    }
}

/// Device-gated state copy: when `gscale[0] > 0` and `src` is finite, stores
/// `src` into `dst`; otherwise keeps `dst` bit-identical.
#[must_use]
pub fn gated_copy() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let gs = Expr::load(2, Expr::ConstU32(0));
    let src = Expr::mat(0);
    let dst_old = Expr::mat(1);
    let kept = Expr::sel(
        gs,
        Expr::sel(fin_mask(src.clone()), src, dst_old.clone()),
        dst_old,
    );
    KernelSpec {
        name: "gated_copy",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, kept)],
        },
    }
}

#[must_use]
pub(crate) fn axpby_pol(dt: DType) -> KernelSpec {
    let mut s = ops::axpby();
    s.name = if dt == DType::Bf16 {
        "axpby_pol_bf"
    } else {
        "axpby_pol_h16"
    };
    s.bufs[0].dtype = dt;
    s.bufs[2].dtype = dt;
    s
}

#[must_use]
pub(crate) fn axpby_bf(dt: DType, out_low: bool) -> KernelSpec {
    let mut s = ops::axpby();
    s.name = match (dt, out_low) {
        (DType::Bf16, true) => "axpby_bf",
        (DType::Bf16, false) => "axpby_bf32",
        (_, true) => "axpby_h16",
        (_, false) => "axpby_h1632",
    };
    s.bufs[0].dtype = dt;
    s.bufs[1].dtype = dt;
    if out_low {
        s.bufs[2].dtype = dt;
    }
    s
}
