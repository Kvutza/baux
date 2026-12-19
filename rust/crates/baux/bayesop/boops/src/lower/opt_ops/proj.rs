//! `TiedAlias` row LMO and `MetricGS` tangent-space projection kernel specs.

use alloc::vec;

use super::expr::{c, fin_mask, gs_out, mnd_prod};
use ::executor::target::CTRL_LEN;
use ::uop::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
    sp,
};

/// Initial `TiedAlias` row LMO multiplier (`[LHZ+26]`): computes row sum of
/// squares `s0 = sum_j b[v, j]^2` and `tau[v] = sqrt(d / (s0 + ridge^2))` when
/// `s0 > 0`, else `0.0`.
#[must_use]
pub fn tied_tau() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let x = Expr::mat(0);
    let s0 = Expr::RedVal;
    let r = Expr::Param(0);
    let r2 = Expr::mul(r.clone(), r);
    let cand = Expr::un(
        UnOp::Sqrt,
        Expr::div(Expr::dim(n), Expr::add(Expr::max(s0.clone(), c(0.0)), r2)),
    );
    let tau = Expr::let_in(
        0,
        cand,
        Expr::sel(
            s0,
            Expr::sel(fin_mask(Expr::var(0)), Expr::var(0), c(0.0)),
            c(0.0),
        ),
    );
    KernelSpec {
        name: "tied_tau",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(m), Access::Write),
            buf("tau", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("ridge")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(x.clone(), x),
            out_buf: 1,
            post: vec![(2, tau)],
        },
    }
}

/// `TiedAlias` clipped-entry counter (`[LHZ+26]`): counts entries per row with
/// `tau[v] * |b[v, j]| >= cap`.
#[must_use]
pub fn tied_clip() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let mag = Expr::mul(Expr::mat(1), Expr::un(UnOp::Abs, Expr::mat(0)));
    let diff = Expr::sub(Expr::Param(0), mag);
    KernelSpec {
        name: "tied_clip",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("tau", DType::F32, Shape::Vec(m), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("cap")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::sel(diff, c(0.0), c(1.0)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// `TiedAlias` unclipped-square accumulator and KKT multiplier update
/// (`[LHZ+26]`): sums `b[v, j]^2` over `tau[v] * |b[v, j]| < cap` and updates
/// `tau_out[v] = sqrt((d - cap^2 * cnt[v]) / free_ssq[v])` when active.
#[must_use]
pub fn tied_free() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let b = Expr::mat(0);
    let tau_old = Expr::buf(1);
    let cnt = Expr::buf(2);
    let cap = Expr::Param(0);
    let diff = Expr::sub(
        cap.clone(),
        Expr::mul(Expr::mat(1), Expr::un(UnOp::Abs, b.clone())),
    );
    let fssq = Expr::RedVal;
    let rem = Expr::sub(
        Expr::dim(n),
        Expr::mul(Expr::mul(cap.clone(), cap), cnt.clone()),
    );
    let cand = Expr::un(
        UnOp::Sqrt,
        Expr::div(
            Expr::max(rem.clone(), c(0.0)),
            Expr::max(fssq.clone(), c(1.0e-20)),
        ),
    );
    let ok_c = Expr::sel(fin_mask(cand.clone()), cand, tau_old.clone());
    let tau_next = Expr::sel(
        Expr::sub(cnt, c(0.5)),
        Expr::sel(
            Expr::sub(fssq, c(1.0e-20)),
            Expr::sel(rem, ok_c, tau_old.clone()),
            tau_old.clone(),
        ),
        tau_old,
    );
    KernelSpec {
        name: "tied_free",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("tau", DType::F32, Shape::Vec(m), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(m), Access::Read),
            buf("fssq", DType::F32, Shape::Vec(m), Access::Write),
            buf("tau_out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("cap")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::sel(diff, Expr::mul(b.clone(), b), c(0.0)),
            out_buf: 3,
            post: vec![(4, tau_next)],
        },
    }
}

/// Device-gated `TiedAlias` clipped-row LMO embedding step (`[LHZ+26]`):
/// computes `u = clamp(tau[v] * b[v, j], -cap, cap)` and applies decoupled
/// weight decay with `lr = ctrl[lr_slot] * gscale[0]`.
#[must_use]
pub fn tied_step() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let cap = Expr::Param(0);
    let gs = Expr::load(4, Expr::ConstU32(0));
    let lr = Expr::mul(Expr::load(3, Expr::Param(1)), gs.clone());
    let w_old = Expr::mat(0);
    let raw = Expr::mul(Expr::load(2, Expr::Row), Expr::mat(1));
    let u = Expr::bin(
        BinOp::Min,
        Expr::max(raw, Expr::un(UnOp::Neg, cap.clone())),
        cap,
    );
    let keep = Expr::sub(c(1.0), Expr::mul(lr.clone(), Expr::Param(2)));
    let cand = Expr::sub(Expr::mul(w_old.clone(), keep), Expr::mul(lr, u));
    let w_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(cand.clone()), cand, w_old.clone()),
        w_old,
    );
    KernelSpec {
        name: "tied_step",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("tau", DType::F32, Shape::Vec(m), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("cap"), sp("lr_slot"), sp("decay")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_next)],
        },
    }
}

/// Per-row Grothendieck--MND metric inner product
/// `out[r] = sum_c sqrt(rn[r] * cn[c]) * a[r, c] * b[r, c]` matching the exact
/// bi-diagonal scaling in `mnd_apply` (`MetricGS`).
#[must_use]
pub fn gs_mdot() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let prod = mnd_prod(
        Expr::load(2, Expr::Row),
        Expr::load(3, Expr::Col),
        Expr::load(4, Expr::ConstU32(0)),
        Expr::load(5, Expr::ConstU32(0)),
        Expr::Param(0),
    );
    let wt = Expr::un(UnOp::Sqrt, prod);
    KernelSpec {
        name: "gs_mdot",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("a", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("b", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("row_v", DType::F32, Shape::Vec(m), Access::Read),
            buf("col_v", DType::F32, Shape::Vec(n), Access::Read),
            buf("r_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("c_mean", DType::F32, Shape::Vec(one), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(wt, Expr::mul(Expr::mat(0), Expr::mat(1))),
            out_buf: 6,
            post: vec![],
        },
    }
}

/// Per-row Euclidean inner product `out[r] = sum_c a[r, c] * b[r, c]` for
/// tangent-space Gram--Schmidt projection (`[GLH26]` `MuonGS`).
#[must_use]
pub fn gs_edot() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name: "gs_edot",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("a", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("b", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Metric tangent-space projection `dst = upd - (num / max(den, eps)) * w`
/// yielding exact `M`-orthogonality `<dst, w>_M = 0` (`MetricGS`).
#[must_use]
pub fn gs_proj() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let out = gs_out(
        Expr::load(2, Expr::ConstU32(0)),
        Expr::load(3, Expr::ConstU32(0)),
        Expr::Param(0),
    );
    KernelSpec {
        name: "gs_proj",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("w", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("num", DType::F32, Shape::Vec(one), Access::Read),
            buf("den", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(4, out)],
        },
    }
}

/// Batched metric tangent-space projection (`RelFaml.mat_mgs`): projects each
/// flattened matrix `b < m` (`n = matrix_rows * cols`) independently using
/// `num[b] = <w_b, upd_b>_M` and `den[b] = ||w_b||_M^2`.
#[must_use]
pub fn gs_bproj() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let out = gs_out(
        Expr::load(2, Expr::Row),
        Expr::load(3, Expr::Row),
        Expr::Param(0),
    );
    KernelSpec {
        name: "gs_bproj",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("upd", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("w", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("num", DType::F32, Shape::Vec(m), Access::Read),
            buf("den", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(4, out)],
        },
    }
}
