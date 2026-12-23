//! Proximal, outer Nesterov (`SNOO`), dual-EMA (`MONA`), Diagonal
//! Matrix-Normal (`MND`), composite Moreau (`prox_step`), and step-guard
//! (`ctrl_guard`) belief kernels.

use alloc::vec;

use crate::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
    sp,
};

use super::quad::{VAR_FLOOR, c, sq_expr};

/// Bures--Wasserstein proximal Nesterov std-dev step (`[TLG26]` `2607.23008`)
/// for diagonal Gaussian beliefs `a = rho^{-1/2}`: extrapolates
/// `b = a + beta * (a - a_prev)`, takes energy gradient step
/// `m = b - 2 * step * grad * b`, and applies the exact closed-form entropy
/// prox `a_next = 0.5 * (m + sqrt(m^2 + 4 * step))` (strictly positive even
/// when `b` or `m <= 0`).
#[must_use]
pub fn bw_prox(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let a = Expr::mat(0);
    let ap = Expr::mat(1);
    let g = Expr::max(Expr::mat(2), c(0.0));
    let beta = Expr::param(0);
    let step = Expr::max(Expr::param(1), c(VAR_FLOOR));
    let b = Expr::fma(beta, Expr::sub(a.clone(), ap), a.clone());
    let mid = Expr::sub(
        b.clone(),
        Expr::mul(c(2.0), Expr::mul(step.clone(), Expr::mul(g, b))),
    );
    let disc = Expr::un(
        UnOp::Sqrt,
        Expr::fma(mid.clone(), mid.clone(), Expr::mul(c(4.0), step)),
    );
    let a_next = Expr::max(Expr::mul(c(0.5), Expr::add(mid, disc)), c(VAR_FLOOR));
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("std_cur", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("std_prev", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
        ],
        scalars: vec![sp("beta"), sp("step")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, a_next), (1, a)],
        },
    }
}

/// Exact bug-free dual-EMA blend (`[LTX+26]` `2605.26842` MONA at
/// `alpha = -1 / (2 * (1 - beta_a))`): writes
/// `g_tilde = 0.5 * (g + ema)` (`~4x` i.i.d. noise-variance reduction) and
/// updates `ema = beta_a * ema + (1 - beta_a) * g` directly (avoiding the
/// unstable pole in `alg:mona-streaming`).
#[must_use]
pub fn mona_blend(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let g = Expr::mat(0);
    let e = Expr::mat(1);
    let beta = Expr::param(0);
    let g_tilde = Expr::mul(c(0.5), Expr::add(g.clone(), e.clone()));
    let e_next = Expr::fma(beta.clone(), e, Expr::mul(Expr::sub(c(1.0), beta), g));
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("ema", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, g_tilde), (1, e_next)],
        },
    }
}

/// Row-wise inner product `dots[i] = sum_j (anc[i, j] - cur[i, j]) * vel[i, j]`
/// for objective-free non-conservative angle restart (`[OAP25]` `2501.13244`,
/// `[HV25]` `2508.12177`) in outer Nesterov (`SNOO`).
#[must_use]
pub fn snoo_dot(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let s = Expr::sub(Expr::mat(0), Expr::mat(1));
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("anc", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("cur", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("vel", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("dots", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(s, Expr::mat(2)),
            out_buf: 3,
            post: vec![],
        },
    }
}

/// Fused curl-safe restarted Step-K Nesterov Outer Optimizer (`SNOO`,
/// `[KRNS25]` `2510.15830` + `[OAP25]` `2501.13244` + `[HV25]` `2508.12177`):
/// `s = anc - cur`; `b_new = (restart > 0) ? s : mu * vel + s`;
/// `w_new = anc - eta * (mu * b_new + s)`; stores `cur = anc = w_new`,
/// `vel = b_new`, and mirrors clamped `w_new` to `base (F16)`.
#[must_use]
pub fn snoo_step(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let cur = Expr::mat(0);
    let anc = Expr::mat(1);
    let vel = Expr::mat(2);
    let mu = Expr::param(0);
    let eta = Expr::param(1);
    let restart = Expr::param(2);
    let s = Expr::sub(anc.clone(), cur);
    let b_cont = Expr::fma(mu.clone(), vel, s.clone());
    let b_new = Expr::sel(restart, s.clone(), b_cont);
    let w_new = Expr::sub(anc, Expr::mul(eta, Expr::fma(mu, b_new.clone(), s)));
    let w_h16 = Expr::bin(
        BinOp::Min,
        Expr::max(w_new.clone(), c(-65504.0)),
        c(65504.0),
    );
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("cur", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("anc", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("vel", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("base", DType::F16, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("mu"), sp("eta"), sp("restart")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_new.clone()), (1, w_new), (2, b_new), (3, w_h16)],
        },
    }
}

/// Centered row-variance EMA for geodesically convex Diagonal Matrix-Normal
/// (`MND`, `[PGO26]` `arXiv:2610.24839` Prop. 5.1) over any 2D `[m, n]`
/// gradient `grad` and momentum `mean`:
/// `row_v[i] = max(beta * row_v[i] + (1 - beta) * (1/n) * sum_j (grad[i,j] -
/// mean[i,j])^2, VAR_FLOOR)`.
#[must_use]
pub fn mnd_rows(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let diff = Expr::sub(Expr::mat(0), Expr::mat(1));
    let inv_n = Expr::div(c(1.0), Expr::max(Expr::dim(n), c(1.0)));
    let beta = Expr::param(0);
    let next = Expr::fma(
        beta.clone(),
        Expr::buf(3),
        Expr::mul(Expr::sub(c(1.0), beta), Expr::RedVal),
    );
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mean", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_v", DType::F32, Shape::Vec(m), Access::Write),
            buf("row_v", DType::F32, Shape::Vec(m), Access::ReadWrite),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(sq_expr(diff), inv_n),
            out_buf: 2,
            post: vec![(3, Expr::max(next, c(VAR_FLOOR)))],
        },
    }
}

/// Centered column-variance EMA for Diagonal Matrix-Normal (`MND`, `[PGO26]`
/// `arXiv:2610.24839`) directly on row-major `[m, n]` (zero transpose copy):
/// `col_v[j] = max(beta * col_v[j] + (1 - beta) * (1/m) * sum_i (grad[i,j] -
/// mean[i,j])^2, VAR_FLOOR)`.
#[must_use]
pub fn mnd_cols(name: &'static str) -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    let diff = Expr::sub(Expr::load(0, idx.clone()), Expr::load(1, idx));
    let inv_m = Expr::div(c(1.0), Expr::max(Expr::dim(m), c(1.0)));
    let beta = Expr::param(0);
    let next = Expr::fma(
        beta.clone(),
        Expr::buf(3),
        Expr::mul(Expr::sub(c(1.0), beta), Expr::RedVal),
    );
    KernelSpec {
        name,
        dims: vec!["n", "m"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mean", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("batch_v", DType::F32, Shape::Vec(n), Access::Write),
            buf("col_v", DType::F32, Shape::Vec(n), Access::ReadWrite),
        ],
        scalars: vec![sp("beta")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(sq_expr(diff), inv_m),
            out_buf: 2,
            post: vec![(3, Expr::max(next, c(VAR_FLOOR)))],
        },
    }
}

/// Corrected Grothendieck--MND bi-diagonal operator `D_nu^{-1/2} mat
/// D_mu^{-1/2}` (Grothendieck 1953 Thm. 2 + `[PGO26]` `arXiv:2610.24839`):
/// scales `mat[i, j]` in-place by `(rn[i] * cn[j])^{-1/4}` using
/// mean-normalized `(row_v, col_v)`. Applying `mnd_scale` both before and after
/// `polar` gives `dW* = -eta D_nu^{-1/2} polar(D_nu^{-1/2} G D_mu^{-1/2})
/// D_mu^{-1/2}`, which is invariant under scalar gradient rescaling, applies
/// half-power (`A^{1/2}` / `B^{1/2}`) Shampoo/Adafactor bi-diagonal balancing
/// under anisotropic diagonal rescaling `W -> A W B`, and guarantees strict
/// descent `-<G, dW*> = eta ||G_tilde||_* > 0` for all `G != 0`.
#[must_use]
pub fn mnd_scale(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let r_mean = Expr::max(Expr::param(0), c(VAR_FLOOR));
    let c_mean = Expr::max(Expr::param(1), c(VAR_FLOOR));
    let eps = Expr::max(Expr::param(2), c(VAR_FLOOR));
    let rn = Expr::max(Expr::div(Expr::load(1, Expr::Row), r_mean), eps.clone());
    let cn = Expr::max(Expr::div(Expr::load(2, Expr::Col), c_mean), eps);
    let fac = Expr::un(UnOp::Rsqrt, Expr::un(UnOp::Sqrt, Expr::mul(rn, cn)));
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("mat", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("row_v", DType::F32, Shape::Vec(m), Access::Read),
            buf("col_v", DType::F32, Shape::Vec(n), Access::Read),
        ],
        scalars: vec![sp("row_mean"), sp("col_mean"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, Expr::mul(Expr::mat(0), fac))],
        },
    }
}

/// Non-smooth pointwise operators with exact closed-form 1D composite Moreau
/// proximal maps `argmin_y 0.5*g*(y - y0)^2 + 0.5*gp*(sigma(y) - z_star)^2`.
///
/// Strictly non-differential and non-Stein: produces finite threshold jumps
/// across flat zero-derivative plateaus and dead orthants without Gaussian
/// smoothing or empty preimages `sigma^{-1}(z_star)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProxKind {
    /// Bipolar step `sigma(y) = +1` if `y >= 0`, `-1` if `y < 0`.
    Sign,
    /// Rectifier `sigma(y) = max(0, y)`.
    Relu,
    /// Hard-tanh clamp `sigma(y) = clamp(y, -1, 1)`.
    Clamp,
}

fn prox_cost(g: Expr, gp: Expr, y: Expr, y0: Expr, resid: Expr) -> Expr {
    Expr::fma(g, sq_expr(Expr::sub(y, y0)), Expr::mul(gp, sq_expr(resid)))
}

fn prox_sign(y0: Expr, zs: Expr, g: Expr, gp: Expr) -> Expr {
    let yp = Expr::max(y0.clone(), c(0.0));
    let ym = Expr::bin(BinOp::Min, y0.clone(), c(-1.0e-4));
    let cp = prox_cost(
        g.clone(),
        gp.clone(),
        yp.clone(),
        y0.clone(),
        Expr::sub(c(1.0), zs.clone()),
    );
    let cm = prox_cost(g, gp, ym.clone(), y0, Expr::add(c(1.0), zs));
    Expr::sel(Expr::sub(cp, cm), ym, yp)
}

fn prox_relu(y0: Expr, zs: Expr, g: Expr, gp: Expr, blend: Expr) -> Expr {
    let yp = Expr::max(blend, c(0.0));
    let ym = Expr::bin(BinOp::Min, y0.clone(), c(0.0));
    let cp = prox_cost(
        g.clone(),
        gp.clone(),
        yp.clone(),
        y0.clone(),
        Expr::sub(yp.clone(), zs.clone()),
    );
    let cm = prox_cost(g, gp, ym.clone(), y0, zs);
    Expr::sel(Expr::sub(cp, cm), ym, yp)
}

fn prox_clamp(y0: Expr, zs: Expr, g: Expr, gp: Expr, blend: Expr) -> Expr {
    let ym = Expr::bin(BinOp::Min, y0.clone(), c(-1.0));
    let ymid = Expr::bin(BinOp::Min, Expr::max(blend, c(-1.0)), c(1.0));
    let yp = Expr::max(y0.clone(), c(1.0));
    let cm = prox_cost(
        g.clone(),
        gp.clone(),
        ym.clone(),
        y0.clone(),
        Expr::add(c(1.0), zs.clone()),
    );
    let cmid = prox_cost(
        g.clone(),
        gp.clone(),
        ymid.clone(),
        y0.clone(),
        Expr::sub(ymid.clone(), zs.clone()),
    );
    let cp = prox_cost(g, gp, yp.clone(), y0, Expr::sub(c(1.0), zs));
    let best_y = Expr::sel(Expr::sub(cmid.clone(), cm.clone()), ym, ymid);
    let best_c = Expr::bin(BinOp::Min, cm, cmid);
    Expr::sel(Expr::sub(best_c, cp), yp, best_y)
}

/// Exact closed-form 1D composite Moreau proximal kernel for [`ProxKind`].
///
/// Reads `y0: [m, n]` (forward pre-activation) and `z_star: [m, n]` (target
/// post-activation); writes `y_star: [m, n]` and displacement `delta = y_star
/// - y0: [m, n]`. Scalars: `[gamma, gamma_p]`.
#[must_use]
pub fn prox_step(kind: ProxKind, name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let y0 = Expr::mat(0);
    let zs = Expr::mat(1);
    let g = Expr::Param(0);
    let gp = Expr::Param(1);
    let inv_sum = Expr::div(
        c(1.0),
        Expr::max(Expr::add(g.clone(), gp.clone()), c(VAR_FLOOR)),
    );
    let blend = Expr::mul(
        Expr::fma(g.clone(), y0.clone(), Expr::mul(gp.clone(), zs.clone())),
        inv_sum,
    );
    let y_star = match kind {
        ProxKind::Sign => prox_sign(y0.clone(), zs, g, gp),
        ProxKind::Relu => prox_relu(y0.clone(), zs, g, gp, blend),
        ProxKind::Clamp => prox_clamp(y0.clone(), zs, g, gp, blend),
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("y0", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("z_star", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("y_star", DType::F32, Shape::Mat(m, n), Access::Write),
            buf("delta", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("gamma"), sp("gamma_p")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, y_star.clone()), (3, Expr::sub(y_star, y0))],
        },
    }
}

/// Device-resident pre-commit step-guard kernel updating `ema`, `bk`, `scale`,
/// and `acc` (`0.0` on step 0, `1.0` thereafter) with zero host readbacks.
///
/// Reads `loss_sum: [1]`, scales by `inv_t`, sets `scale = 0.0` when warmed
/// (`acc > 0`) and `loss > spike * max(ema, floor)`, otherwise updates `ema`
/// and writes `scale = 1.0`. Scalars: `[inv_t, beta, spike, floor]`.
#[must_use]
pub fn ctrl_guard(name: &'static str) -> KernelSpec {
    let one = Dim::Lit(1);
    let inv_t = Expr::Param(0);
    let beta = Expr::Param(1);
    let spike = Expr::Param(2);
    let floor = Expr::Param(3);
    let loss = Expr::mul(Expr::BufElem(0), inv_t);
    let ema = Expr::BufElem(1);
    let bk = Expr::BufElem(2);
    let acc = Expr::BufElem(4);
    let limit = Expr::mul(spike, Expr::max(ema.clone(), floor));
    let is_warm = Expr::sel(acc.clone(), c(1.0), c(0.0));
    // IEEE-754 NaN/Inf check: for finite `loss`, `(loss - loss) + 1 == 1 > 0`;
    // for NaN or +/-Inf, `(loss - loss) + 1` is NaN, so `sel` takes the false
    // branch.
    let is_fin = Expr::sel(
        Expr::add(Expr::sub(loss.clone(), loss.clone()), c(1.0)),
        c(1.0),
        c(0.0),
    );
    let is_hi = Expr::mul(
        is_warm,
        Expr::sel(Expr::sub(loss.clone(), limit), c(1.0), c(0.0)),
    );
    let is_spike = Expr::sub(c(1.0), Expr::mul(is_fin.clone(), Expr::sub(c(1.0), is_hi)));
    let next_ema = Expr::sel(
        is_fin.clone(),
        Expr::sel(
            acc.clone(),
            Expr::sel(
                is_spike.clone(),
                ema.clone(),
                Expr::fma(
                    beta.clone(),
                    ema.clone(),
                    Expr::mul(Expr::sub(c(1.0), beta), loss.clone()),
                ),
            ),
            loss,
        ),
        ema,
    );
    let next_bk = Expr::add(bk, is_spike.clone());
    let scale = Expr::sub(c(1.0), is_spike);
    let next_acc = Expr::sel(is_fin, c(1.0), acc);
    KernelSpec {
        name,
        dims: vec![],
        bufs: vec![
            buf("loss_sum", DType::F32, Shape::Vec(one), Access::Read),
            buf("ema", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("bk", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("scale", DType::F32, Shape::Vec(one), Access::Write),
            buf("acc", DType::F32, Shape::Vec(one), Access::ReadWrite),
        ],
        scalars: vec![sp("inv_t"), sp("beta"), sp("spike"), sp("floor")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: one,
            cols: one,
            stores: vec![(1, next_ema), (2, next_bk), (3, scale), (4, next_acc)],
        },
    }
}
