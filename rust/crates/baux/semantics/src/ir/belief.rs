//! Architecture-agnostic, zero-derivative Gaussian belief-propagation IR lift
//! (`baux::ir::belief`).
//!
//! Lifts arbitrary [`KernelSpec`] programs over the canonical `baux::ir`
//! patterns (`Map`, `RowReduce`, `Gemm`, `CsrAccum`) into centered `(r, rho)`
//! Gauss--Hermite Matrix-Normal Approximate Message Passing (AMP) kernels with
//! **zero** symbolic derivatives, **zero** activation-specific pullback tables,
//! and **zero** extra variance GEMMs:
//!
//! - **`Map` (`lift_map`):** evaluates any scalar `Expr` DAG `phi(x, ...)`
//!   (smooth or discontinuous: `ReLU`, `SiLU`, `GeLU`, `Tanh`, `Sign`,
//!   quantized `round`, `SwiGLU`, custom physics fluxes) at probabilists'
//!   Gauss--Hermite quadrature nodes `z_k = mu + sqrt(v) * t_k` inside
//!   registers, matching forward variance via Parseval's identity in the
//!   orthonormal probabilists' Hermite basis `{H_0, ..., H_{K-1}}` (zero
//!   catastrophic cancellation) and backward centered messages `(r, rho)` via
//!   exact Gaussian statistical linearization / Stein EP: `alpha = fhat_1 /
//!   sqrt(v_z)`, `v_res = sum_{j>=2} fhat_j^2 >= 0`, `r_in = alpha * r_out / (1
//!   + rho_out * v_res)`, `rho_in = alpha^2 * rho_out / (1 + rho_out * v_res)`.
//!   - Strictly scale-equivariant in `r_out` (immune to discrete-support
//!     softmax collapse at large `|r_out|`) with zero `exp()` in backward.
//!   - As `v -> 0` on smooth ops, `r_in -> phi'(mu) * r_out` without ever
//!     forming `phi'`.
//!   - At finite `v > 0`, automatically performs uncertainty-scaled non-local
//!     Gaussian smoothing (active even when `phi' == 0` almost everywhere).
//! - **`Gemm` (`lift_gemm`):** row-variance factorization (`v_W` per output
//!   row, `v_x` per input row) propagates forward variance with **0 extra
//!   GEMMs** (only `RowReduce` norms), keeping total linear cost at `1` fwd +
//!   `2` bwd GEMMs (`Route::Adjoint`, matching Backprop) or delegating backward
//!   activation routing to transpose-free operators (`Route::Kaczmarz`).
//! - **Multi-target:** emits standard [`KernelSpec`]s using existing `UnOp`,
//!   `BinOp`, `Fma`, and `Select` primitives, lowering automatically to Metal 4
//!   MSL, CUDA TileIR, StableHLO MLIR, `#![no_std]` CPU / Lean 4, and Hardcaml
//!   Verilog with zero backend changes.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, ScalarParam, Shape,
    TileSchedule, UnOp, buf, sp,
};

const VAR_FLOOR: f32 = 1.0e-7;
const OUT_FLOOR: f32 = 1.0e-6;
const PREC_FLOOR: f32 = 1.0e-4;
const PROBIT_K: f32 = 0.392_699_1;

/// Width-invariant spectral prior variance `sigma_p^2(d_in, d_out)` from
/// `[SHH25]` (Sommerfeld, Helms & Herbrich 2025, Sec. 4.3):
/// `(1.5 - 0.8041 * min(1, d_out / d_in)) / (0.8041 + 0.4496 * d_in)`.
#[must_use]
pub fn prior_var(d_in: u32, d_out: u32) -> f32 {
    let di = d_in.max(1) as f32;
    let ratio = (d_out as f32 / di).min(1.0);
    (1.5 - 0.8041 * ratio) / (0.8041 + 0.4496 * di)
}

/// Spectral prior precision `rho_p = 1 / sigma_p^2(d_in, d_out)` (`[SHH25]`).
#[must_use]
pub fn prior_prec(d_in: u32, d_out: u32) -> f32 {
    1.0 / prior_var(d_in, d_out)
}

/// Probabilists' Gauss--Hermite quadrature nodes `(t_k, w_k, ln w_k)` for
/// `Z ~ N(0, 1)` (`sum w_k = 1`, `sum w_k t_k^2 = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    /// 3-point rule (exact for polynomials up to degree 5).
    Gh3,
    /// 5-point rule (exact for polynomials up to degree 9).
    Gh5,
}

impl Order {
    /// Returns `(t_k, w_k, ln w_k)` triples symmetric around `t = 0`.
    #[must_use]
    pub const fn nodes(self) -> &'static [(f32, f32, f32)] {
        match self {
            // t = [-sqrt(3), 0, sqrt(3)], w = [1/6, 2/3, 1/6]
            Self::Gh3 => &[
                (-1.732_050_8, 0.166_666_67, -1.791_759_5),
                (0.0, 0.666_666_7, -0.405_465_07),
                (1.732_050_8, 0.166_666_67, -1.791_759_5),
            ],
            // t = +-sqrt(5 +- sqrt(10)), w = (7 -+ 2*sqrt(10))/60, w0 = 8/15
            Self::Gh5 => &[
                (-2.856_97, 0.011_257_411, -4.486_728_7),
                (-1.355_626_2, 0.222_075_92, -1.504_736),
                (0.0, 0.533_333_36, -0.628_608_6),
                (1.355_626_2, 0.222_075_92, -1.504_736),
                (2.856_97, 0.011_257_411, -4.486_728_7),
            ],
        }
    }

    /// Symmetric node pairs `(pos_idx, neg_idx)` ordered from outer to inner,
    /// plus center (`t = 0`) index.
    const fn pairs(self) -> (&'static [(usize, usize)], usize) {
        match self {
            Self::Gh3 => (&[(2, 0)], 1),
            Self::Gh5 => (&[(4, 0), (3, 1)], 2),
        }
    }

    /// Paired quadrature weights `w_k * H_j(t_k)` for orthonormal probabilists'
    /// Hermite modes `j = 1 .. K-1` on the positive nodes of [`Self::pairs`].
    /// Each entry is `(is_odd, coeffs)` so:
    /// - odd `j`:  `fhat_j = sum_p coeffs[p] * (f(z_+p) - f(z_-p))`
    /// - even `j`: `fhat_j = sum_p coeffs[p] * (f(z_+p) + f(z_-p) - 2*f(z_0))`
    /// cancelling any constant offset before accumulation.
    const fn hermite_modes(self) -> &'static [(bool, &'static [f32])] {
        match self {
            Self::Gh3 => &[
                // j=1: w_+*t_+ = sqrt(3)/6
                (true, &[0.288_675_13]),
                // j=2: w_+*(t_+^2 - 1)/sqrt(2) = sqrt(2)/6
                (false, &[0.235_702_26]),
            ],
            Self::Gh5 => &[
                // j=1..4 on positive nodes [t_4 (outer), t_3 (inner)]
                (true, &[0.032_162_085, 0.301_051_94]),
                (false, &[0.057_013_106, 0.131_548_7]),
                (true, &[0.067_781_31, -0.142_848_5]),
                (false, &[0.047_449_786, -0.210_749_1]),
            ],
        }
    }
}

/// Backward linear message routing strategy for lifted `Gemm` layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    /// Exact Gaussian factor-graph message `r_x = r_tilde @ M_W` (`2` bwd
    /// GEMMs per layer, matching Backprop's FLOP budget).
    Adjoint,
    /// Omit the `M_W` transpose GEMM so callers substitute a transpose-free
    /// operator (e.g. persistent Block Kaczmarz `KaczOperator`).
    Kaczmarz,
}

/// Forward and centered backward Gaussian belief kernels lifted from a
/// `Pattern::Map` kernel.
#[derive(Clone, Debug)]
pub struct MapBelief {
    /// Reads original inputs plus `var_in` (last read buffer); writes
    /// `(mu_out, var_out)` where `mu_out` reuses the original output slot and
    /// `var_out` is appended as the final write buffer.
    pub fwd: KernelSpec,
    /// Reads original inputs plus `(var_in, mu_out, r_out, rho_out)`; writes
    /// `(r_in, rho_in)` in centered coordinates (`r = tau - rho * mu`).
    pub bwd: KernelSpec,
}

/// Forward and centered backward Gaussian belief kernels lifted from a
/// `Pattern::RowReduce` kernel (`Sum`, `Max`, or `Min`).
#[derive(Clone, Debug)]
pub struct ReduceBelief {
    /// Reads original inputs plus `var_in`; writes reduced forward mean
    /// `mu_out: Vec(rows)` to the original output slot.
    pub fwd_mean: KernelSpec,
    /// Reads original inputs plus `var_in`; writes reduced forward variance
    /// (`Sum`: exact independent sum `sum_j v_j`; `Max`/`Min`: mean element
    /// variance `v_bar[i] = (1/cols) sum_j v_j` used as soft-argmax scale).
    pub fwd_var: KernelSpec,
    /// Present for `ReduceOp::Max | ReduceOp::Min`: computes the overflow-free
    /// Boltzmann partition sum `z_norm[i] = sum_j exp(sgn * (m1_ij - M[i]) /
    /// tau[i]) >= 1` for normalized finite-variance responsibility weights.
    pub norm_sum: Option<KernelSpec>,
    /// Centered backward `(r_in, rho_in)` map propagating `(r_out, rho_out)`
    /// across columns (`Sum`: uniform broadcast; `Max`/`Min`: normalized
    /// responsibility `p_ij` with exact tie symmetry) through the
    /// Gauss--Hermite Stein pre-map `map_in`.
    pub bwd: KernelSpec,
}

/// Forward and centered backward Gaussian belief kernels lifted from a
/// `Pattern::CsrAccum` kernel (`dst[r, tok] += scale * sum_{p in slot}
/// src[rows[p], r]`).
#[derive(Clone, Debug)]
pub struct CsrBelief {
    /// Zero-atomic CSR mean accumulation (`mu_dst += scale * sum mu_src`).
    pub fwd_mean: KernelSpec,
    /// Zero-atomic CSR variance accumulation (`var_dst += scale_sq * sum
    /// var_src`, scalar `scale_sq = scale^2`).
    pub fwd_var: KernelSpec,
    /// Zero-atomic backward gather map pulling damped `(r_dst, rho_dst)` into
    /// `(r_src, rho_src)` via `row_tok[row]`.
    pub bwd: KernelSpec,
}

/// Zero-extra-GEMM row-variance Matrix-Normal AMP kernel bundle for a
/// 2D linear `z = x @ w^T` (`x: [m, k]`, `w: [n, k]`, `z: [m, n]`).
#[derive(Clone, Debug)]
pub struct GemmBelief {
    /// `x_sq[row] = sum_l x[row, l]^2` (`[m, k] -> [m]`).
    pub row_sq_x: KernelSpec,
    /// `w_sq[col] = sum_l w[col, l]^2` (`[n, k] -> [n]`).
    pub row_sq_w: KernelSpec,
    /// `v_z[i, j] = x_sq[i] * v_w[j] + v_x[i] * w_sq[j] + k * v_x[i] * v_w[j]`.
    pub fwd_var: KernelSpec,
    /// `r_t = r_z / (1 + rho_z * v_z)`, `rho_t = rho_z / (1 + rho_z * v_z)`.
    pub damp: KernelSpec,
    /// `g_w = -scale * r_t^T @ x` (`[n, m] @ [m, k] -> [n, k]`).
    pub weight_stat: KernelSpec,
    /// `r_x = r_t @ w` (`[m, n] @ [n, k] -> [m, k]`), present for
    /// `Route::Adjoint`.
    pub act_pull: Option<KernelSpec>,
    /// `rho_w[j] = decay * rho_w[j] + gain * sum_i rho_t[i, j] * (x_sq[i]/k +
    /// v_x[i])`.
    pub prec_update: KernelSpec,
    /// Zero-extra-GEMM backward isotropic precision propagation (`[SHH25]`
    /// Table 1): `rho_x[i] = sum_j rho_t[i, j] * (w_sq[j] / k + 1 / rho_w[j])`.
    pub bwd_prec: KernelSpec,
    /// Prior-anchored streaming EP column precision update directly on
    /// row-major `rho_t: [m, n]` (no transpose copy).
    pub prec_col: KernelSpec,
}

fn c(v: f32) -> Expr {
    Expr::c(v)
}

fn subst_buf(e: &Expr, target: usize, repl: &Expr) -> Result<Expr, String> {
    Ok(match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) if *i == target => repl.clone(),
        Expr::Load(i, _) if *i == target => {
            return Err(format!(
                "belief::lift_map: indexed load from lifted buffer {target} is not pointwise"
            ));
        }
        Expr::Load(i, idx) => Expr::load(*i, subst_buf(idx, target, repl)?),
        Expr::Un(op, x) => Expr::un(*op, subst_buf(x, target, repl)?),
        Expr::Bin(op, a, b) => Expr::bin(
            *op,
            subst_buf(a, target, repl)?,
            subst_buf(b, target, repl)?,
        ),
        Expr::Fma(a, b, d) => Expr::fma(
            subst_buf(a, target, repl)?,
            subst_buf(b, target, repl)?,
            subst_buf(d, target, repl)?,
        ),
        Expr::Select(k, t, f) => Expr::sel(
            subst_buf(k, target, repl)?,
            subst_buf(t, target, repl)?,
            subst_buf(f, target, repl)?,
        ),
        Expr::Let(id, rhs, body) => Expr::let_in(
            *id,
            subst_buf(rhs, target, repl)?,
            subst_buf(body, target, repl)?,
        ),
        other => other.clone(),
    })
}

fn sum_exprs(items: Vec<Expr>) -> Expr {
    let mut it = items.into_iter();
    let first = it.next().unwrap_or_else(|| c(0.0));
    it.fold(first, Expr::add)
}

fn hermite_coeffs(order: Order, fz: &[Expr]) -> Vec<Expr> {
    let (pairs, center) = order.pairs();
    let f0 = &fz[center];
    let two_f0 = Expr::mul(c(2.0), f0.clone());
    let diffs: Vec<Expr> = pairs
        .iter()
        .map(|&(ip, im)| Expr::sub(fz[ip].clone(), fz[im].clone()))
        .collect();
    let curv: Vec<Expr> = pairs
        .iter()
        .map(|&(ip, im)| Expr::sub(Expr::add(fz[ip].clone(), fz[im].clone()), two_f0.clone()))
        .collect();
    order
        .hermite_modes()
        .iter()
        .map(|&(is_odd, coeffs)| {
            let basis = if is_odd { &diffs } else { &curv };
            let terms = coeffs
                .iter()
                .zip(basis)
                .map(|(&ck, bk)| Expr::mul(c(ck), bk.clone()))
                .collect();
            sum_exprs(terms)
        })
        .collect()
}

/// Lifts any single-output `Pattern::Map` kernel into fused forward `(mu_out,
/// var_out)` and centered backward `(r_in, rho_in)` Gauss--Hermite belief
/// kernels with respect to read buffer `in_buf`.
///
/// Works unchanged on smooth (`SiLU`, `GeLU`, `Tanh`), kinked (`ReLU`, `Abs`),
/// and discontinuous (`Sign`, quantized `round`) pointwise expressions, plus
/// multi-input fused maps (e.g. `SwiGLU(g, u) = SiLU(g) * u`) by lifting each
/// input buffer independently.
pub fn lift_map(
    spec: &KernelSpec,
    in_buf: usize,
    order: Order,
    fwd_name: &'static str,
    bwd_name: &'static str,
) -> Result<MapBelief, String> {
    spec.validate()?;
    let (rows, cols, out_buf, body) = match &spec.pattern {
        Pattern::Map { rows, cols, stores } if stores.len() == 1 => {
            (*rows, *cols, stores[0].0, &stores[0].1)
        }
        Pattern::Map { stores, .. } => {
            return Err(format!(
                "belief::lift_map({}): expected 1 store, found {}",
                spec.name,
                stores.len()
            ));
        }
        _ => {
            return Err(format!(
                "belief::lift_map({}): expected Pattern::Map",
                spec.name
            ));
        }
    };
    if in_buf >= spec.bufs.len() || spec.bufs[in_buf].access != Access::Read {
        return Err(format!(
            "belief::lift_map({}): in_buf {in_buf} must be a Read buffer",
            spec.name
        ));
    }

    let in_shape = spec.bufs[in_buf].shape;
    let out_shape = spec.bufs[out_buf].shape;
    let nodes = order.nodes();

    // --- Forward belief kernel: original bufs + [var_in (R), var_out (W)] ---
    let mut fwd_bufs = spec.bufs.clone();
    let f_var_in = fwd_bufs.len();
    fwd_bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let f_var_out = fwd_bufs.len();
    fwd_bufs.push(buf("var_out", DType::F32, out_shape, Access::Write));

    let mu_in_e = Expr::mat(in_buf);
    let std_in_f = Expr::un(UnOp::Sqrt, Expr::max(Expr::mat(f_var_in), c(VAR_FLOOR)));

    let mut fz_fwd = Vec::with_capacity(nodes.len());
    let mut m1_terms = Vec::with_capacity(nodes.len());
    for &(tk, wk, _) in nodes {
        let zk = if tk == 0.0 {
            mu_in_e.clone()
        } else {
            Expr::fma(c(tk), std_in_f.clone(), mu_in_e.clone())
        };
        let fzk = subst_buf(body, in_buf, &zk)?;
        m1_terms.push(Expr::mul(c(wk), fzk.clone()));
        fz_fwd.push(fzk);
    }
    let m1_expr = sum_exprs(m1_terms);
    let fhats_fwd = hermite_coeffs(order, &fz_fwd);
    let var_terms: Vec<Expr> = fhats_fwd
        .into_iter()
        .map(|fh| Expr::mul(fh.clone(), fh))
        .collect();
    let var_out_expr = Expr::max(sum_exprs(var_terms), c(OUT_FLOOR));

    let fwd = KernelSpec {
        name: fwd_name,
        dims: spec.dims.clone(),
        bufs: fwd_bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::Map {
            rows,
            cols,
            stores: vec![(out_buf, m1_expr), (f_var_out, var_out_expr)],
        },
    };
    fwd.validate()?;

    // --- Backward belief kernel: keep input bufs + (out_buf slot preserved as
    //     Read for ABI stability, unread because Parseval modes are
    // self-contained)
    //     + [var_in (R), r_out (R), rho_out (R), r_in (W), rho_in (W)] ---
    let mut bwd_bufs = spec.bufs.clone();
    bwd_bufs[out_buf].access = Access::Read;
    let b_var_in = bwd_bufs.len();
    bwd_bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let b_r_out = bwd_bufs.len();
    bwd_bufs.push(buf("r_out", DType::F32, out_shape, Access::Read));
    let b_rho_out = bwd_bufs.len();
    bwd_bufs.push(buf("rho_out", DType::F32, out_shape, Access::Read));
    let b_r_in = bwd_bufs.len();
    bwd_bufs.push(buf("r_in", DType::F32, in_shape, Access::Write));
    let b_rho_in = bwd_bufs.len();
    bwd_bufs.push(buf("rho_in", DType::F32, in_shape, Access::Write));

    let vz_e = Expr::max(Expr::mat(b_var_in), c(VAR_FLOOR));
    let std_in_b = Expr::un(UnOp::Sqrt, vz_e);
    let r_out_e = Expr::mat(b_r_out);
    let rho_out_e = Expr::max(Expr::mat(b_rho_out), c(0.0));

    let mut fz_bwd = Vec::with_capacity(nodes.len());
    for &(tk, _, _) in nodes {
        let zk = if tk == 0.0 {
            mu_in_e.clone()
        } else {
            Expr::fma(c(tk), std_in_b.clone(), mu_in_e.clone())
        };
        fz_bwd.push(subst_buf(body, in_buf, &zk)?);
    }

    // Exact Gauss--Hermite Stein / statistical-linearization backward message:
    //   alpha  = fhat_1 / sqrt(v_z)          = Cov(Z, phi(Z)) / v_z
    //   v_res  = sum_{j=2}^{K-1} fhat_j^2    = Var(phi(Z)) - alpha^2 * v_z >= 0
    //   denom  = 1 + rho_out * v_res
    //   r_in   = (alpha * r_out) / denom
    //   rho_in = (alpha^2 * rho_out) / denom
    let fhats_bwd = hermite_coeffs(order, &fz_bwd);
    let alpha = Expr::div(fhats_bwd[0].clone(), std_in_b);
    let v_res_terms: Vec<Expr> = fhats_bwd
        .into_iter()
        .skip(1)
        .map(|fh| Expr::mul(fh.clone(), fh))
        .collect();
    let v_res = sum_exprs(v_res_terms);
    let inv_denom = Expr::div(c(1.0), Expr::fma(rho_out_e.clone(), v_res, c(1.0)));

    let r_in_expr = Expr::mul(Expr::mul(alpha.clone(), r_out_e), inv_denom.clone());
    let rho_in_expr = Expr::mul(
        Expr::mul(Expr::mul(alpha.clone(), alpha), rho_out_e),
        inv_denom,
    );

    let bwd = KernelSpec {
        name: bwd_name,
        dims: spec.dims.clone(),
        bufs: bwd_bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::Map {
            rows,
            cols,
            stores: vec![(b_r_in, r_in_expr), (b_rho_in, rho_in_expr)],
        },
    };
    bwd.validate()?;

    Ok(MapBelief { fwd, bwd })
}

/// Lifts any `Pattern::RowReduce` kernel (`Sum`, `Max`, or `Min`, with empty
/// `post`) into zero-derivative Gauss--Hermite forward `(fwd_mean, fwd_var)`
/// and centered backward `(bwd)` belief kernels with respect to `in_buf`.
///
/// - `ReduceOp::Sum`: exact additive mean and independent variance sum, with
///   exact Stein statistical linearization backward through `map_in`.
/// - `ReduceOp::Max | ReduceOp::Min`: overflow-free finite-variance Boltzmann
///   responsibility weights `p_ij = exp(sgn * (m1_ij - M[i]) / tau[i]) /
///   z_norm[i]` (`sum_j p_ij = 1`), giving exact `1/k` symmetry at `k`-way ties
///   and recovering the exact subgradient as `v -> 0` with zero derivatives.
pub fn lift_reduce(
    spec: &KernelSpec,
    in_buf: usize,
    order: Order,
    names: [&'static str; 4],
) -> Result<ReduceBelief, String> {
    spec.validate()?;
    let (rows, cols, op, map_in, out_buf) = match &spec.pattern {
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } if post.is_empty() => (*rows, *cols, *op, map_in, *out_buf),
        Pattern::RowReduce { .. } => {
            return Err(format!(
                "belief::lift_reduce({}): post-reduction stores are not yet supported",
                spec.name
            ));
        }
        _ => {
            return Err(format!(
                "belief::lift_reduce({}): expected Pattern::RowReduce",
                spec.name
            ));
        }
    };
    if in_buf >= spec.bufs.len() || spec.bufs[in_buf].access != Access::Read {
        return Err(format!(
            "belief::lift_reduce({}): in_buf {in_buf} must be a Read buffer",
            spec.name
        ));
    }
    let in_shape = spec.bufs[in_buf].shape;
    let out_shape = spec.bufs[out_buf].shape;
    if !matches!(out_shape, Shape::Vec(_)) {
        return Err(format!(
            "belief::lift_reduce({}): out_buf {out_buf} must have Vec(rows) shape",
            spec.name
        ));
    }
    let nodes = order.nodes();
    let [nm_mean, nm_var, nm_norm, nm_bwd] = names;

    // Build Gauss-Hermite moments (m1, var_elem, alpha, v_res) for `map_in`.
    let gh_eval = |var_slot: usize| -> Result<(Expr, Expr, Expr, Expr), String> {
        let mu_e = Expr::mat(in_buf);
        let vz_e = Expr::max(Expr::mat(var_slot), c(VAR_FLOOR));
        let std_e = Expr::un(UnOp::Sqrt, vz_e);
        let mut fz = Vec::with_capacity(nodes.len());
        let mut m1_terms = Vec::with_capacity(nodes.len());
        for &(tk, wk, _) in nodes {
            let zk = if tk == 0.0 {
                mu_e.clone()
            } else {
                Expr::fma(c(tk), std_e.clone(), mu_e.clone())
            };
            let fzk = subst_buf(map_in, in_buf, &zk)?;
            m1_terms.push(Expr::mul(c(wk), fzk.clone()));
            fz.push(fzk);
        }
        let m1_e = sum_exprs(m1_terms);
        let fhats = hermite_coeffs(order, &fz);
        let v_elem = sum_exprs(
            fhats
                .iter()
                .map(|fh| Expr::mul(fh.clone(), fh.clone()))
                .collect(),
        );
        let alpha = Expr::div(fhats[0].clone(), std_e);
        let v_res = sum_exprs(
            fhats
                .into_iter()
                .skip(1)
                .map(|fh| Expr::mul(fh.clone(), fh))
                .collect(),
        );
        Ok((m1_e, v_elem, alpha, v_res))
    };

    // --- Forward mean kernel ---
    let mut fm_bufs = spec.bufs.clone();
    let fm_var_in = fm_bufs.len();
    fm_bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let (m1_fm, _, _, _) = gh_eval(fm_var_in)?;
    let fwd_mean = KernelSpec {
        name: nm_mean,
        dims: spec.dims.clone(),
        bufs: fm_bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in: m1_fm,
            out_buf,
            post: vec![],
        },
    };
    fwd_mean.validate()?;

    // --- Forward variance kernel ---
    let mut fv_bufs = spec.bufs.clone();
    fv_bufs[out_buf] = buf("var_out", DType::F32, out_shape, Access::Write);
    let fv_var_in = fv_bufs.len();
    fv_bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let (_, v_elem_fv, _, _) = gh_eval(fv_var_in)?;
    let var_map = match op {
        ReduceOp::Sum => v_elem_fv,
        ReduceOp::Max | ReduceOp::Min => Expr::div(v_elem_fv, Expr::max(Expr::dim(cols), c(1.0))),
    };
    let fwd_var = KernelSpec {
        name: nm_var,
        dims: spec.dims.clone(),
        bufs: fv_bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::RowReduce {
            rows,
            cols,
            op: ReduceOp::Sum,
            map_in: var_map,
            out_buf,
            post: vec![],
        },
    };
    fwd_var.validate()?;

    // --- Optional Boltzmann partition normalizer for Max/Min ---
    let (norm_sum, bwd) = match op {
        ReduceOp::Sum => {
            let mut b_bufs = spec.bufs.clone();
            b_bufs[out_buf].access = Access::Read;
            let b_var_in = b_bufs.len();
            b_bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
            let b_r_out = b_bufs.len();
            b_bufs.push(buf("r_out", DType::F32, out_shape, Access::Read));
            let b_rho_out = b_bufs.len();
            b_bufs.push(buf("rho_out", DType::F32, out_shape, Access::Read));
            let b_r_in = b_bufs.len();
            b_bufs.push(buf("r_in", DType::F32, in_shape, Access::Write));
            let b_rho_in = b_bufs.len();
            b_bufs.push(buf("rho_in", DType::F32, in_shape, Access::Write));

            let (_, _, alpha, v_res) = gh_eval(b_var_in)?;
            let r_out_e = Expr::load(b_r_out, Expr::Row);
            let rho_out_e = Expr::max(Expr::load(b_rho_out, Expr::Row), c(0.0));
            let inv_d = Expr::div(c(1.0), Expr::fma(rho_out_e.clone(), v_res, c(1.0)));
            let r_in_e = Expr::mul(Expr::mul(alpha.clone(), r_out_e), inv_d.clone());
            let rho_in_e = Expr::mul(Expr::mul(Expr::mul(alpha.clone(), alpha), rho_out_e), inv_d);
            let bwd = KernelSpec {
                name: nm_bwd,
                dims: spec.dims.clone(),
                bufs: b_bufs,
                scalars: spec.scalars.clone(),
                schedule: spec.schedule,
                pattern: Pattern::Map {
                    rows,
                    cols,
                    stores: vec![(b_r_in, r_in_e), (b_rho_in, rho_in_e)],
                },
            };
            bwd.validate()?;
            (None, bwd)
        }
        ReduceOp::Max | ReduceOp::Min => {
            let sgn = if matches!(op, ReduceOp::Max) {
                1.0f32
            } else {
                -1.0f32
            };
            // Partition normalizer: z_norm[i] = sum_j exp(sgn * (m1_ij - M[i])
            // / tau[i])
            let mut n_bufs = spec.bufs.clone();
            n_bufs[out_buf].access = Access::Read; // mu_out = M[i]
            let n_var_in = n_bufs.len();
            n_bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
            let n_v_bar = n_bufs.len();
            n_bufs.push(buf("var_out", DType::F32, out_shape, Access::Read));
            let n_z_out = n_bufs.len();
            n_bufs.push(buf("z_norm", DType::F32, out_shape, Access::Write));

            let (m1_n, _, _, _) = gh_eval(n_var_in)?;
            let tau_n = Expr::un(
                UnOp::Sqrt,
                Expr::max(Expr::load(n_v_bar, Expr::Row), c(VAR_FLOOR)),
            );
            let logit_n = Expr::div(
                Expr::mul(c(sgn), Expr::sub(m1_n, Expr::load(out_buf, Expr::Row))),
                tau_n,
            );
            let norm_spec = KernelSpec {
                name: nm_norm,
                dims: spec.dims.clone(),
                bufs: n_bufs,
                scalars: spec.scalars.clone(),
                schedule: spec.schedule,
                pattern: Pattern::RowReduce {
                    rows,
                    cols,
                    op: ReduceOp::Sum,
                    map_in: Expr::un(UnOp::Exp, logit_n),
                    out_buf: n_z_out,
                    post: vec![],
                },
            };
            norm_spec.validate()?;

            // Backward map: responsibility p_ij * (r_out, p_ij * rho_out)
            // through Stein pre-map.
            let mut b_bufs = spec.bufs.clone();
            b_bufs[out_buf].access = Access::Read; // mu_out = M[i]
            let b_var_in = b_bufs.len();
            b_bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
            let b_v_bar = b_bufs.len();
            b_bufs.push(buf("var_out", DType::F32, out_shape, Access::Read));
            let b_z_norm = b_bufs.len();
            b_bufs.push(buf("z_norm", DType::F32, out_shape, Access::Read));
            let b_r_out = b_bufs.len();
            b_bufs.push(buf("r_out", DType::F32, out_shape, Access::Read));
            let b_rho_out = b_bufs.len();
            b_bufs.push(buf("rho_out", DType::F32, out_shape, Access::Read));
            let b_r_in = b_bufs.len();
            b_bufs.push(buf("r_in", DType::F32, in_shape, Access::Write));
            let b_rho_in = b_bufs.len();
            b_bufs.push(buf("rho_in", DType::F32, in_shape, Access::Write));

            let (m1_b, _, alpha, v_res) = gh_eval(b_var_in)?;
            let tau_b = Expr::un(
                UnOp::Sqrt,
                Expr::max(Expr::load(b_v_bar, Expr::Row), c(VAR_FLOOR)),
            );
            let logit_b = Expr::div(
                Expr::mul(c(sgn), Expr::sub(m1_b, Expr::load(out_buf, Expr::Row))),
                tau_b,
            );
            let p_ij = Expr::div(
                Expr::un(UnOp::Exp, logit_b),
                Expr::max(Expr::load(b_z_norm, Expr::Row), c(1.0)),
            );
            let r_y = Expr::mul(p_ij.clone(), Expr::load(b_r_out, Expr::Row));
            let rho_y = Expr::mul(
                Expr::mul(p_ij.clone(), p_ij),
                Expr::max(Expr::load(b_rho_out, Expr::Row), c(0.0)),
            );
            let inv_d = Expr::div(c(1.0), Expr::fma(rho_y.clone(), v_res, c(1.0)));
            let r_in_e = Expr::mul(Expr::mul(alpha.clone(), r_y), inv_d.clone());
            let rho_in_e = Expr::mul(Expr::mul(Expr::mul(alpha.clone(), alpha), rho_y), inv_d);
            let bwd = KernelSpec {
                name: nm_bwd,
                dims: spec.dims.clone(),
                bufs: b_bufs,
                scalars: spec.scalars.clone(),
                schedule: spec.schedule,
                pattern: Pattern::Map {
                    rows,
                    cols,
                    stores: vec![(b_r_in, r_in_e), (b_rho_in, rho_in_e)],
                },
            };
            bwd.validate()?;
            (Some(norm_spec), bwd)
        }
    };

    Ok(ReduceBelief {
        fwd_mean,
        fwd_var,
        norm_sum,
        bwd,
    })
}

/// Lifts any `Pattern::CsrAccum` kernel into zero-atomic forward mean/variance
/// CSR accumulations and a zero-atomic backward indexed-gather belief map.
pub fn lift_csr(spec: &KernelSpec, names: [&'static str; 3]) -> Result<CsrBelief, String> {
    spec.validate()?;
    let (slots, width, vocab, dst_buf, uniq_buf, src_buf, off_buf, cnt_buf, rows_buf, scale_param) =
        match &spec.pattern {
            Pattern::CsrAccum {
                slots,
                width,
                vocab,
                dst_buf,
                uniq_buf,
                src_buf,
                off_buf,
                cnt_buf,
                rows_buf,
                scale_param,
            } => (
                *slots,
                *width,
                *vocab,
                *dst_buf,
                *uniq_buf,
                *src_buf,
                *off_buf,
                *cnt_buf,
                *rows_buf,
                *scale_param,
            ),
            _ => {
                return Err(format!(
                    "belief::lift_csr({}): expected Pattern::CsrAccum",
                    spec.name
                ));
            }
        };
    let tokens = match spec.bufs[src_buf].shape {
        Shape::Mat(t, _) => t,
        _ => {
            return Err(format!(
                "belief::lift_csr({}): src_buf {src_buf} must have Mat(tokens, width) shape",
                spec.name
            ));
        }
    };
    let [nm_mean, nm_var, nm_bwd] = names;

    let mut fwd_mean = spec.clone();
    fwd_mean.name = nm_mean;
    fwd_mean.validate()?;

    let mut fv_bufs = spec.bufs.clone();
    fv_bufs[dst_buf] = buf(
        "var_dst",
        DType::F32,
        spec.bufs[dst_buf].shape,
        Access::ReadWrite,
    );
    fv_bufs[src_buf] = buf(
        "var_src",
        DType::F32,
        spec.bufs[src_buf].shape,
        Access::Read,
    );
    let mut fv_scalars = spec.scalars.clone();
    fv_scalars[scale_param] = sp("scale_sq");
    let fwd_var = KernelSpec {
        name: nm_var,
        dims: spec.dims.clone(),
        bufs: fv_bufs,
        scalars: fv_scalars,
        schedule: spec.schedule,
        pattern: Pattern::CsrAccum {
            slots,
            width,
            vocab,
            dst_buf,
            uniq_buf,
            src_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            scale_param,
        },
    };
    fwd_var.validate()?;

    // Backward gather map over [tokens, width]:
    //   idx = Col * vocab + row_tok[Row]
    //   denom = 1 + max(rho_dst[idx], 0) * max(v_dst[idx], 0)
    //   r_src[Row, Col] = scale * r_dst[idx] / denom
    //   rho_src[Row, Col] = scale^2 * max(rho_dst[idx], 0) / denom
    // Full source dims list: Var indices in the copied pattern stay valid
    // (a filtered subset would renumber them).
    let bwd_dims: Vec<&'static str> = spec.dims.clone();
    let idx_e = Expr::fma(Expr::Col, Expr::dim(vocab), Expr::load(0, Expr::Row));
    let r_d = Expr::load(1, idx_e.clone());
    let rho_d = Expr::max(Expr::load(2, idx_e.clone()), c(0.0));
    let v_d = Expr::max(Expr::load(3, idx_e), c(0.0));
    let inv_d = Expr::div(c(1.0), Expr::fma(rho_d.clone(), v_d, c(1.0)));
    let sc = Expr::param(0);
    let r_src_e = Expr::mul(Expr::mul(sc.clone(), r_d), inv_d.clone());
    let rho_src_e = Expr::mul(Expr::mul(Expr::mul(sc.clone(), sc), rho_d), inv_d);
    let bwd = KernelSpec {
        name: nm_bwd,
        dims: bwd_dims,
        bufs: vec![
            buf("row_tok", DType::U32, Shape::Vec(tokens), Access::Read),
            buf("r_dst", DType::F32, Shape::Mat(width, vocab), Access::Read),
            buf(
                "rho_dst",
                DType::F32,
                Shape::Mat(width, vocab),
                Access::Read,
            ),
            buf("v_dst", DType::F32, Shape::Mat(width, vocab), Access::Read),
            buf(
                "r_src",
                DType::F32,
                Shape::Mat(tokens, width),
                Access::Write,
            ),
            buf(
                "rho_src",
                DType::F32,
                Shape::Mat(tokens, width),
                Access::Write,
            ),
        ],
        scalars: vec![sp("scale")],
        schedule: spec.schedule,
        pattern: Pattern::Map {
            rows: tokens,
            cols: width,
            stores: vec![(4, r_src_e), (5, rho_src_e)],
        },
    };
    bwd.validate()?;

    Ok(CsrBelief {
        fwd_mean,
        fwd_var,
        bwd,
    })
}

/// Row squared-norm reduction `out[i] = sum_l mat[i, l]^2` (`[m, k] -> [m]`)
/// supporting any input storage dtype (`F32`, `F16`, `Bf16`).
#[must_use]
pub fn row_sq(name: &'static str, dtype: DType) -> KernelSpec {
    let (m, k) = (Dim::Sym("m"), Dim::Sym("k"));
    KernelSpec {
        name,
        dims: vec!["m", "k"],
        bufs: vec![
            buf("mat", dtype, Shape::Mat(m, k), Access::Read),
            buf("sq", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Fused zero-extra-DRAM AMP cavity variance & message damping kernel for a
/// linear layer `z = x @ M_W` (`x: [m, k]`, `M_W: [k, n]`, `[SHH25]` Table 1):
/// computes `v_z = ((k - 1)/k) * (x_sq[i]*vw[j] + v_x[i]*w_sq[j] +
/// k*v_x[i]*vw[j])` in registers (`vw[j] = 1 / rho_w[j]`), and writes damped
/// `r_t = r_z / (1 + rho_z * v_z)` (cast to `out_dt`) and `rho_t = rho_z /
/// (1 + rho_z * v_z)`. Set `vec_rho = true` when incoming `rho_z` is per-row
/// isotropic `Vec(m)`, or `false` when elementwise `Mat(m, n)`.
#[must_use]
pub fn damp_linear(name: &'static str, out_dt: DType, vec_rho: bool) -> KernelSpec {
    let (m, n, k) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("k"));
    let rho_shape = if vec_rho {
        Shape::Vec(m)
    } else {
        Shape::Mat(m, n)
    };
    let kf = Expr::max(Expr::dim(k), c(1.0));
    let cav = Expr::div(Expr::max(Expr::sub(Expr::dim(k), c(1.0)), c(0.0)), kf);
    let vw = Expr::div(c(1.0), Expr::max(Expr::mat(5), c(PREC_FLOOR)));
    let v_raw = Expr::fma(
        Expr::mat(2),
        vw.clone(),
        Expr::fma(
            Expr::mat(3),
            Expr::mat(4),
            Expr::mul(Expr::dim(k), Expr::mul(Expr::mat(3), vw)),
        ),
    );
    let vz = Expr::max(Expr::mul(cav, v_raw), c(OUT_FLOOR));
    let rho = Expr::max(Expr::mat(1), c(0.0));
    let inv_d = Expr::div(c(1.0), Expr::fma(rho.clone(), vz, c(1.0)));
    let r_raw = Expr::mul(Expr::mat(0), inv_d.clone());
    let clip = if matches!(out_dt, DType::F16) {
        65504.0
    } else {
        1.0e6
    };
    let r_out = Expr::bin(BinOp::Min, Expr::max(r_raw, c(-clip)), c(clip));
    KernelSpec {
        name,
        dims: vec!["m", "n", "k"],
        bufs: vec![
            buf("r_z", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("rho_z", DType::F32, rho_shape, Access::Read),
            buf("x_sq", DType::F32, Shape::Vec(m), Access::Read),
            buf("v_x", DType::F32, Shape::Vec(m), Access::Read),
            buf("w_sq", DType::F32, Shape::Vec(n), Access::Read),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::Read),
            buf("r_t", out_dt, Shape::Mat(m, n), Access::Write),
            buf("rho_t", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(6, r_out), (7, Expr::mul(rho, inv_d))],
        },
    }
}

/// Zero-extra-GEMM backward isotropic precision propagation (`[SHH25]` Table
/// 1): `rho_x[i] = sum_j rho_t[i, j] * (w_sq[j] / k + 1 / rho_w[j])`.
#[must_use]
pub fn bwd_prec(name: &'static str) -> KernelSpec {
    let (m, n, k) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("k"));
    let inv_k = Expr::div(c(1.0), Expr::max(Expr::dim(k), c(1.0)));
    let ew2 = Expr::fma(
        Expr::mat(1),
        inv_k,
        Expr::div(c(1.0), Expr::max(Expr::mat(2), c(PREC_FLOOR))),
    );
    KernelSpec {
        name,
        dims: vec!["m", "n", "k"],
        bufs: vec![
            buf("rho_t", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("w_sq", DType::F32, Shape::Vec(n), Access::Read),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::Read),
            buf("rho_x", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), ew2),
            out_buf: 3,
            post: vec![],
        },
    }
}

/// Prior-anchored streaming EP column precision update directly on row-major
/// `rho_t: [m, n]` (zero transpose copy):
/// `rho_w[j] = max(rho_p + decay * (rho_w[j] - rho_p) + gain * sum_i rho_t[i,j]
/// * (x_sq[i]/k + v_x[i]), 1e-4)`.
#[must_use]
pub fn prec_col(name: &'static str) -> KernelSpec {
    let (n, m, k) = (Dim::Sym("n"), Dim::Sym("m"), Dim::Sym("k"));
    let inv_k = Expr::div(c(1.0), Expr::max(Expr::dim(k), c(1.0)));
    let rho_ij = Expr::load(0, Expr::fma(Expr::Col, Expr::dim(n), Expr::Row));
    let x_msq = Expr::fma(Expr::mat(1), inv_k, Expr::mat(2));
    let rho_p = Expr::param(0);
    let decay = Expr::param(1);
    let gain = Expr::param(2);
    let next = Expr::fma(
        decay,
        Expr::sub(Expr::buf(4), rho_p.clone()),
        Expr::fma(gain, Expr::RedVal, rho_p),
    );
    KernelSpec {
        name,
        dims: vec!["n", "m", "k"],
        bufs: vec![
            buf("rho_t", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("x_sq", DType::F32, Shape::Vec(m), Access::Read),
            buf("v_x", DType::F32, Shape::Vec(m), Access::Read),
            buf("d_rho", DType::F32, Shape::Vec(n), Access::Write),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::ReadWrite),
        ],
        scalars: vec![sp("rho_p"), sp("decay"), sp("gain")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(rho_ij, x_msq),
            out_buf: 3,
            post: vec![(4, Expr::max(next, c(PREC_FLOOR)))],
        },
    }
}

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
            map_in: Expr::mul(Expr::mul(diff.clone(), diff), inv_n),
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
            map_in: Expr::mul(Expr::mul(diff.clone(), diff), inv_m),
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

/// Scales columns of a weight cross-moment `grad[i, j]` in-place by relative
/// Bayesian posterior variance `rho_p / max(rho_w[j], 1e-4)` (`[SHH25]`).
#[must_use]
pub fn scale_cols(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let s = Expr::div(Expr::param(0), Expr::max(Expr::mat(1), c(PREC_FLOOR)));
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::Read),
        ],
        scalars: vec![sp("rho_p")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, Expr::mul(Expr::mat(0), s))],
        },
    }
}

/// Builds the canonical zero-extra-GEMM row-variance Matrix-Normal AMP kernel
/// bundle for any dense linear layer `z = x @ w^T` (`x: [m, k]`, `w: [n, k]`,
/// `z: [m, n]`).
#[must_use]
pub fn lift_gemm(route: Route, sched: TileSchedule) -> GemmBelief {
    let (m, n, k) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("k"));
    let rd = |nm, s| buf(nm, DType::F32, s, Access::Read);
    let wr = |nm, s| buf(nm, DType::F32, s, Access::Write);
    let rw = |nm, s| buf(nm, DType::F32, s, Access::ReadWrite);

    let row_sq_x = KernelSpec {
        name: "amp_row_sq_x",
        dims: vec!["m", "k"],
        bufs: vec![rd("x", Shape::Mat(m, k)), wr("x_sq", Shape::Vec(m))],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };

    let row_sq_w = KernelSpec {
        name: "amp_row_sq_w",
        dims: vec!["n", "k"],
        bufs: vec![rd("w", Shape::Mat(n, k)), wr("w_sq", Shape::Vec(n))],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };

    let fwd_var = KernelSpec {
        name: "amp_gemm_var",
        dims: vec!["m", "n", "k"],
        bufs: vec![
            rd("x_sq", Shape::Vec(m)),
            rd("v_x", Shape::Vec(m)),
            rd("w_sq", Shape::Vec(n)),
            rd("v_w", Shape::Vec(n)),
            wr("v_z", Shape::Mat(m, n)),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(
                4,
                Expr::max(
                    Expr::fma(
                        Expr::mat(0),
                        Expr::mat(3),
                        Expr::fma(
                            Expr::mat(1),
                            Expr::mat(2),
                            Expr::mul(Expr::dim(k), Expr::mul(Expr::mat(1), Expr::mat(3))),
                        ),
                    ),
                    c(OUT_FLOOR),
                ),
            )],
        },
    };

    let inv_d = Expr::div(c(1.0), Expr::fma(Expr::mat(1), Expr::mat(2), c(1.0)));
    let damp = KernelSpec {
        name: "amp_damp_msg",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("r_z", Shape::Mat(m, n)),
            rd("rho_z", Shape::Mat(m, n)),
            rd("v_z", Shape::Mat(m, n)),
            wr("r_t", Shape::Mat(m, n)),
            wr("rho_t", Shape::Mat(m, n)),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![
                (3, Expr::mul(Expr::mat(0), inv_d.clone())),
                (4, Expr::mul(Expr::mat(1), inv_d)),
            ],
        },
    };

    let weight_stat = KernelSpec {
        name: "amp_weight_stat",
        dims: vec!["m", "n", "k"],
        bufs: vec![
            rd("r_t", Shape::Mat(m, n)),
            rd("x", Shape::Mat(m, k)),
            wr("g_w", Shape::Mat(n, k)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::Gemm {
            m: n,
            n: k,
            k: m,
            batch: Dim::Lit(1),
            trans_a: true,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: Some(0),
            epilogue: None,
        },
    };

    let act_pull = match route {
        Route::Adjoint => Some(KernelSpec {
            name: "amp_act_pull",
            dims: vec!["m", "n", "k"],
            bufs: vec![
                rd("r_t", Shape::Mat(m, n)),
                rd("w", Shape::Mat(n, k)),
                wr("r_x", Shape::Mat(m, k)),
            ],
            scalars: vec![],
            schedule: sched,
            pattern: Pattern::Gemm {
                m,
                n: k,
                k: n,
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
        }),
        Route::Kaczmarz => None,
    };

    // rho_w[j] = decay * rho_w[j] + gain * sum_i rho_t_T[j, i] * x_msq[i]
    let prec_update = KernelSpec {
        name: "amp_prec_update",
        dims: vec!["n", "m"],
        bufs: vec![
            rd("rho_t_t", Shape::Mat(n, m)),
            rd("x_msq", Shape::Vec(m)),
            wr("d_rho", Shape::Vec(n)),
            rw("rho_w", Shape::Vec(n)),
        ],
        scalars: vec![
            ScalarParam {
                name: "decay",
                dtype: DType::F32,
            },
            ScalarParam {
                name: "gain",
                dtype: DType::F32,
            },
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![(
                3,
                Expr::max(
                    Expr::fma(
                        Expr::param(0),
                        Expr::mat(3),
                        Expr::mul(Expr::param(1), Expr::RedVal),
                    ),
                    c(1.0e-4),
                ),
            )],
        },
    };

    GemmBelief {
        row_sq_x,
        row_sq_w,
        fwd_var,
        damp,
        weight_stat,
        act_pull,
        prec_update,
        bwd_prec: bwd_prec("amp_bwd_prec"),
        prec_col: prec_col("amp_prec_col"),
    }
}

/// Zero-derivative centered probit-softmax readout belief message:
/// given probit probabilities `p = softmax(mu * kappa)`, one-hot `y`, and
/// logit variance `v_z` (`kappa = rsqrt(1 + (pi/8) * v_z)`), writes
/// `r_z = (y - p) * kappa` and `rho_z = max(p * (1 - p) * kappa^2, 1e-4)`.
#[must_use]
pub fn softmax_msg() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let kappa = Expr::un(UnOp::Rsqrt, Expr::fma(c(PROBIT_K), Expr::mat(2), c(1.0)));
    let p = Expr::mat(0);
    let y = Expr::mat(1);
    KernelSpec {
        name: "amp_softmax_msg",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("probs", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("targets", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("v_z", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("r_z", DType::F32, Shape::Mat(m, n), Access::Write),
            buf("rho_z", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![
                (3, Expr::mul(Expr::sub(y, p.clone()), kappa.clone())),
                (
                    4,
                    Expr::max(
                        Expr::mul(
                            Expr::mul(p.clone(), Expr::sub(c(1.0), p)),
                            Expr::mul(kappa.clone(), kappa),
                        ),
                        c(1.0e-4),
                    ),
                ),
            ],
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

fn sq_expr(x: Expr) -> Expr {
    Expr::mul(x.clone(), x)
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
        ProxKind::Sign => {
            let yp = Expr::max(y0.clone(), c(0.0));
            let ym = Expr::bin(BinOp::Min, y0.clone(), c(-1.0e-4));
            let cp = Expr::fma(
                g.clone(),
                sq_expr(Expr::sub(yp.clone(), y0.clone())),
                Expr::mul(gp.clone(), sq_expr(Expr::sub(c(1.0), zs.clone()))),
            );
            let cm = Expr::fma(
                g,
                sq_expr(Expr::sub(ym.clone(), y0.clone())),
                Expr::mul(gp, sq_expr(Expr::add(c(1.0), zs))),
            );
            Expr::sel(Expr::sub(cp, cm), ym, yp)
        }
        ProxKind::Relu => {
            let yp = Expr::max(blend, c(0.0));
            let ym = Expr::bin(BinOp::Min, y0.clone(), c(0.0));
            let cp = Expr::fma(
                g.clone(),
                sq_expr(Expr::sub(yp.clone(), y0.clone())),
                Expr::mul(gp.clone(), sq_expr(Expr::sub(yp.clone(), zs.clone()))),
            );
            let cm = Expr::fma(
                g,
                sq_expr(Expr::sub(ym.clone(), y0.clone())),
                Expr::mul(gp, sq_expr(zs)),
            );
            Expr::sel(Expr::sub(cp, cm), ym, yp)
        }
        ProxKind::Clamp => {
            let ym = Expr::bin(BinOp::Min, y0.clone(), c(-1.0));
            let ymid = Expr::bin(BinOp::Min, Expr::max(blend, c(-1.0)), c(1.0));
            let yp = Expr::max(y0.clone(), c(1.0));
            let cm = Expr::fma(
                g.clone(),
                sq_expr(Expr::sub(ym.clone(), y0.clone())),
                Expr::mul(gp.clone(), sq_expr(Expr::add(c(1.0), zs.clone()))),
            );
            let cmid = Expr::fma(
                g.clone(),
                sq_expr(Expr::sub(ymid.clone(), y0.clone())),
                Expr::mul(gp.clone(), sq_expr(Expr::sub(ymid.clone(), zs.clone()))),
            );
            let cp = Expr::fma(
                g,
                sq_expr(Expr::sub(yp.clone(), y0.clone())),
                Expr::mul(gp, sq_expr(Expr::sub(c(1.0), zs))),
            );
            let best_y = Expr::sel(Expr::sub(cmid.clone(), cm.clone()), ym, ymid);
            let best_c = Expr::bin(BinOp::Min, cm, cmid);
            Expr::sel(Expr::sub(best_c, cp), yp, best_y)
        }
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

/// Canonical `baux::ir::belief` kernel catalog shared by CPU, Metal 4, and
/// CUDA TileIR (`baux-cuda tile-audit`) verification suites.
#[must_use]
pub fn canonical_belief() -> Vec<KernelSpec> {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let silu = KernelSpec {
        name: "bel_silu",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("y", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(
                1,
                Expr::div(
                    Expr::mat(0),
                    Expr::add(
                        c(1.0),
                        Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, Expr::mat(0))),
                    ),
                ),
            )],
        },
    };
    let map_b = lift_map(&silu, 0, Order::Gh3, "bel_silu_fwd", "bel_silu_bwd")
        .expect("canonical silu lift_map");
    let red_sum = KernelSpec {
        name: "bel_rsum",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: sq_expr(Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };
    let rsum_b = lift_reduce(
        &red_sum,
        0,
        Order::Gh3,
        ["bel_rsum_fm", "bel_rsum_fv", "bel_rsum_nz", "bel_rsum_bw"],
    )
    .expect("canonical sum lift_reduce");
    let red_max = KernelSpec {
        name: "bel_rmax",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    };
    let rmax_b = lift_reduce(
        &red_max,
        0,
        Order::Gh3,
        ["bel_rmax_fm", "bel_rmax_fv", "bel_rmax_nz", "bel_rmax_bw"],
    )
    .expect("canonical max lift_reduce");
    let slots = Dim::Sym("slots");
    let width = Dim::Sym("width");
    let vocab = Dim::Sym("vocab");
    let rows = Dim::Sym("rows");
    let csr_spec = KernelSpec {
        name: "bel_csr",
        dims: vec!["slots", "width", "vocab", "rows"],
        bufs: vec![
            buf(
                "dst",
                DType::F32,
                Shape::Mat(width, vocab),
                Access::ReadWrite,
            ),
            buf("uniq", DType::U32, Shape::Vec(slots), Access::Read),
            buf("src", DType::F32, Shape::Mat(rows, width), Access::Read),
            buf("off", DType::U32, Shape::Vec(slots), Access::Read),
            buf("cnt", DType::U32, Shape::Vec(slots), Access::Read),
            buf("row_idx", DType::U32, Shape::Vec(rows), Access::Read),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::CsrAccum {
            slots,
            width,
            vocab,
            dst_buf: 0,
            uniq_buf: 1,
            src_buf: 2,
            off_buf: 3,
            cnt_buf: 4,
            rows_buf: 5,
            scale_param: 0,
        },
    };
    let csr_b = lift_csr(&csr_spec, ["bel_csr_fm", "bel_csr_fv", "bel_csr_bw"])
        .expect("canonical lift_csr");
    let mut out = vec![
        row_sq("bel_rsq_f32", DType::F32),
        row_sq("bel_rsq_f16", DType::F16),
        damp_linear("bel_damp", DType::F32, true),
        bwd_prec("bel_bwdp"),
        prec_col("bel_pcol"),
        bw_prox("bel_bwprox"),
        mona_blend("bel_mona"),
        snoo_dot("bel_snoodot"),
        snoo_step("bel_snoostep"),
        mnd_rows("bel_mndrows"),
        mnd_cols("bel_mndcols"),
        mnd_scale("bel_mndscale"),
        scale_cols("bel_scols"),
        softmax_msg(),
        prox_step(ProxKind::Sign, "bel_prox_sign"),
        prox_step(ProxKind::Relu, "bel_prox_relu"),
        prox_step(ProxKind::Clamp, "bel_prox_clamp"),
        ctrl_guard("bel_guard"),
        map_b.fwd,
        map_b.bwd,
        rsum_b.fwd_mean,
        rsum_b.fwd_var,
        rsum_b.bwd,
        rmax_b.fwd_mean,
        rmax_b.fwd_var,
        rmax_b.bwd,
        csr_b.fwd_mean,
        csr_b.fwd_var,
        csr_b.bwd,
    ];
    if let Some(nz) = rmax_b.norm_sum {
        out.push(nz);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::ir::cpu::eval_kernel;
    use crate::semantics::ir::uop::Program;
    use crate::semantics::ir::{hlo, metal, tileir};

    fn unary_map(name: &'static str, body: Expr) -> KernelSpec {
        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        KernelSpec {
            name,
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
                buf("y", DType::F32, Shape::Mat(m, n), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, body)],
            },
        }
    }

    #[test]
    fn prox_moreau() {
        let sign = prox_step(ProxKind::Sign, "p_sign");
        let mut bs = vec![
            vec![-0.5, -5.0, 0.4, 0.5],
            vec![1.0, 1.0, -1.0, 1.0],
            vec![0.0; 4],
            vec![0.0; 4],
        ];
        let z4 = vec![Vec::<u32>::new(); 4];
        let z5 = vec![Vec::<u32>::new(); 5];
        eval_kernel(&sign, &[("m", 2), ("n", 2)], &[1.0, 1.0], &mut bs, &z4).unwrap();
        assert!(
            (bs[2][0] - 0.0).abs() < 1e-6,
            "Sign jumps across 0 from -0.5"
        );
        assert!((bs[3][0] - 0.5).abs() < 1e-6, "Sign displacement +0.5");
        assert!(
            (bs[2][1] + 5.0).abs() < 1e-6,
            "Far Sign stays in trust region"
        );
        assert!(
            (bs[2][2] + 1.0e-4).abs() < 1e-6,
            "Positive Sign flips negative"
        );
        assert!((bs[2][3] - 0.5).abs() < 1e-6, "Aligned Sign unchanged");

        let relu = prox_step(ProxKind::Relu, "p_relu");
        let mut br = vec![
            vec![-0.5, -4.0, 1.0],
            vec![2.0, 0.5, 3.0],
            vec![0.0; 3],
            vec![0.0; 3],
        ];
        eval_kernel(&relu, &[("m", 1), ("n", 3)], &[1.0, 1.0], &mut br, &z4).unwrap();
        assert!((br[2][0] - 0.75).abs() < 1e-6, "Dead ReLU revived to +0.75");
        assert!((br[2][1] + 4.0).abs() < 1e-6, "Deep dead ReLU stays fixed");
        assert!((br[2][2] - 2.0).abs() < 1e-6, "Active ReLU blends midpoint");

        let clamp = prox_step(ProxKind::Clamp, "p_clamp");
        let mut bc = vec![vec![-1.5, 0.0], vec![1.0, 0.5], vec![0.0; 2], vec![0.0; 2]];
        eval_kernel(&clamp, &[("m", 1), ("n", 2)], &[1.0, 4.0], &mut bc, &z4).unwrap();
        assert!(
            (bc[2][0] - 0.5).abs() < 1e-6,
            "Saturated clamp escapes to 0.5"
        );
        assert!((bc[2][1] - 0.4).abs() < 1e-6, "Interior clamp blends 4/5");

        let guard = ctrl_guard("p_guard");
        let mut bg = vec![vec![10.0], vec![0.0], vec![0.0], vec![0.0], vec![0.0]];
        eval_kernel(&guard, &[], &[0.5, 0.9, 1.5, 1.0], &mut bg, &z5).unwrap();
        assert!(
            (bg[1][0] - 5.0).abs() < 1e-6
                && (bg[3][0] - 1.0).abs() < 1e-6
                && (bg[4][0] - 1.0).abs() < 1e-6
        );
        bg[0][0] = 20.0;
        eval_kernel(&guard, &[], &[0.5, 0.9, 1.5, 1.0], &mut bg, &z5).unwrap();
        assert!((bg[3][0] - 0.0).abs() < 1e-6, "Spike sets scale=0");
        assert!((bg[2][0] - 1.0).abs() < 1e-6, "Backoff incremented");
        assert!((bg[1][0] - 5.0).abs() < 1e-6, "EMA preserved on spike");
    }

    #[test]
    fn belief_tileir() {
        let specs = canonical_belief();
        assert!(specs.len() >= 28);
        let env = [
            ("m", 8u32),
            ("n", 8),
            ("k", 8),
            ("slots", 4),
            ("width", 8),
            ("vocab", 16),
            ("rows", 8),
        ];
        let mut errs = Vec::new();
        for spec in &specs {
            if let Err(e) = spec.validate() {
                errs.push(format!("validate {}: {e}", spec.name));
            }
            let msl = metal::emit_program(&Program {
                name: spec.name,
                kernels: vec![spec.clone()],
            })
            .unwrap_or_default();
            if msl.is_empty() {
                errs.push(format!("empty msl for {}", spec.name));
            }
            if let Err(e) = hlo::emit_hlo(spec, &env) {
                errs.push(format!("hlo {}: {e}", spec.name));
            }
            for (sm, ver) in [
                (80u32, tileir::TileIrVersion::V13_2),
                (90u32, tileir::TileIrVersion::V13_3),
                (100u32, tileir::TileIrVersion::V13_2),
            ] {
                match tileir::emit_bytecode(spec, sm, ver) {
                    Ok(bc) if bc.is_empty() => errs.push(format!("empty bc sm_{sm} {}", spec.name)),
                    Ok(_) => {}
                    Err(e) => errs.push(format!("tileir sm_{sm} {}: {e}", spec.name)),
                }
            }
        }
        assert!(
            errs.is_empty(),
            "canonical_belief emission failures:\n{}",
            errs.join("\n")
        );
    }

    #[test]
    fn quad_moments() {
        for order in [Order::Gh3, Order::Gh5] {
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut s4 = 0.0f64;
            for &(t, w, lw) in order.nodes() {
                let (td, wd) = (f64::from(t), f64::from(w));
                assert!((wd.ln() - f64::from(lw)).abs() < 1e-6);
                s0 += wd;
                s1 += wd * td;
                s2 += wd * td * td;
                s4 += wd * td.powi(4);
            }
            assert!((s0 - 1.0).abs() < 1e-6, "order={order:?} s0={s0}");
            assert!(s1.abs() < 1e-6, "order={order:?} s1={s1}");
            assert!((s2 - 1.0).abs() < 1e-6, "order={order:?} s2={s2}");
            assert!((s4 - 3.0).abs() < 1e-5, "order={order:?} s4={s4}");
        }
    }

    #[test]
    fn silu_adjoint() {
        // SiLU(x) = x / (1 + exp(-x))
        let x = Expr::mat(0);
        let sig = Expr::div(
            c(1.0),
            Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x.clone()))),
        );
        let silu = unary_map("silu", Expr::mul(x, sig));
        let lifted = lift_map(&silu, 0, Order::Gh3, "silu_bfwd", "silu_bbwd").unwrap();

        let env = [("m", 1u32), ("n", 5u32)];
        let mu = vec![-1.5f32, -0.3, 0.0, 0.6, 1.8];
        let var = vec![1.0e-5f32; 5];
        let r_out = vec![0.8f32, -0.4, 1.2, 0.3, -0.9];
        let rho_out = vec![0.5f32, 0.8, 0.6, 0.4, 1.0];

        let mut bf = vec![mu.clone(), vec![0.0; 5], var.clone(), vec![0.0; 5]];
        eval_kernel(&lifted.fwd, &env, &[], &mut bf, &vec![Vec::new(); 4]).unwrap();

        let mut bb = vec![
            mu.clone(),
            bf[1].clone(),
            var,
            r_out.clone(),
            rho_out,
            vec![0.0; 5],
            vec![0.0; 5],
        ];
        eval_kernel(&lifted.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();

        for i in 0..5 {
            let z = mu[i];
            let s = 1.0 / (1.0 + (-z).exp());
            let dsilu = s * (1.0 + z * (1.0 - s));
            let want = dsilu * r_out[i];
            let got = bb[5][i];
            assert!(
                (got - want).abs() < 2.0e-3,
                "i={i} z={z}: got={got} want={want}"
            );
            assert!(bb[6][i] >= 0.0);
        }
    }

    #[test]
    fn sign_credit() {
        let sign = unary_map("sign", Expr::sel(Expr::mat(0), c(1.0), c(-1.0)));
        let lifted = lift_map(&sign, 0, Order::Gh5, "sign_bfwd", "sign_bbwd").unwrap();

        let env = [("m", 1u32), ("n", 4u32)];
        let mu = vec![-0.4f32, 0.0, 0.3, 0.8];
        let var = vec![0.6f32; 4];
        let r_out = vec![1.0f32, -1.0, 0.8, -0.5];
        let rho_out = vec![0.5f32; 4];

        let mut bf = vec![mu.clone(), vec![0.0; 4], var.clone(), vec![0.0; 4]];
        eval_kernel(&lifted.fwd, &env, &[], &mut bf, &vec![Vec::new(); 4]).unwrap();

        let mut bb = vec![
            mu,
            bf[1].clone(),
            var,
            r_out.clone(),
            rho_out,
            vec![0.0; 4],
            vec![0.0; 4],
        ];
        eval_kernel(&lifted.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();

        for i in 0..4 {
            // Backward residual must match the sign of r_out and be strictly
            // nonzero
            assert!(
                bb[5][i] * r_out[i] > 0.05,
                "i={i}: sign credit collapsed got={} r_out={}",
                bb[5][i],
                r_out[i]
            );
        }
    }

    #[test]
    fn stein_linear() {
        // 1. Scale equivariance on SiLU even at r_out = 50.0 (where discrete 3-point
        //    softmax collapsed cv -> 1e-3 and exploded by 201x).
        let x = Expr::mat(0);
        let sig = Expr::div(
            c(1.0),
            Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x.clone()))),
        );
        let silu = unary_map("silu", Expr::mul(x, sig));
        for order in [Order::Gh3, Order::Gh5] {
            let lifted = lift_map(&silu, 0, order, "silu_bfwd", "silu_bbwd").unwrap();
            let env = [("m", 1u32), ("n", 3u32)];
            let mu = vec![-1.2f32, 0.8, 10.0];
            let var = vec![0.04f32, 0.04, 1.0e-5];
            let rho = vec![0.05f32; 3];
            let mut b1 = vec![
                mu.clone(),
                vec![0.0; 3],
                var.clone(),
                vec![1.0; 3],
                rho.clone(),
                vec![0.0; 3],
                vec![0.0; 3],
            ];
            let mut b50 = vec![
                mu.clone(),
                vec![0.0; 3],
                var.clone(),
                vec![50.0; 3],
                rho,
                vec![0.0; 3],
                vec![0.0; 3],
            ];
            eval_kernel(&lifted.bwd, &env, &[], &mut b1, &vec![Vec::new(); 7]).unwrap();
            eval_kernel(&lifted.bwd, &env, &[], &mut b50, &vec![Vec::new(); 7]).unwrap();
            for i in 0..3 {
                assert!(
                    (b50[5][i] - 50.0 * b1[5][i]).abs() < 1.0e-4,
                    "order={order:?} i={i}: r50={} 50*r1={}",
                    b50[5][i],
                    50.0 * b1[5][i]
                );
                assert!((b50[6][i] - b1[6][i]).abs() < 1.0e-6);
            }
            // Large-offset small-variance forward variance avoids m2 - m1^2
            // cancellation.
            let mut bf = vec![mu, vec![0.0; 3], var, vec![0.0; 3]];
            eval_kernel(&lifted.fwd, &env, &[], &mut bf, &vec![Vec::new(); 4]).unwrap();
            assert!(
                (bf[3][2] - 1.0e-5).abs() < 5.0e-7,
                "order={order:?}: var_out at z=10,v=1e-5 got {}",
                bf[3][2]
            );
        }

        // 2. Exact affine identity: v_res == 0, r_in == a * r_out, rho_in == a^2 *
        //    rho_out.
        let aff = unary_map("aff", Expr::fma(c(2.5), Expr::mat(0), c(-1.3)));
        let lifted = lift_map(&aff, 0, Order::Gh3, "aff_bfwd", "aff_bbwd").unwrap();
        let env = [("m", 1u32), ("n", 2u32)];
        let mut bb = vec![
            vec![0.4, -3.1],
            vec![0.0; 2],
            vec![0.25, 1.5],
            vec![-7.0, 42.0],
            vec![0.8, 3.0],
            vec![0.0; 2],
            vec![0.0; 2],
        ];
        eval_kernel(&lifted.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();
        assert!((bb[5][0] - (-17.5)).abs() < 1.0e-4);
        assert!((bb[5][1] - 105.0).abs() < 1.0e-3);
        assert!((bb[6][0] - 5.0).abs() < 1.0e-4);
        assert!((bb[6][1] - 18.75).abs() < 1.0e-3);
    }

    #[test]
    fn gemm_lower() {
        let relu = unary_map("relu", Expr::max(Expr::mat(0), c(0.0)));
        let mb = lift_map(&relu, 0, Order::Gh3, "relu_bfwd", "relu_bbwd").unwrap();
        let gb = lift_gemm(Route::Adjoint, TileSchedule::default());
        let sm = softmax_msg();

        let env_mk = [("m", 2u32), ("k", 3u32)];
        let env_nk = [("n", 2u32), ("k", 3u32)];
        let env_mnk = [("m", 2u32), ("n", 2u32), ("k", 3u32)];
        let x = vec![1.0f32, 2.0, 0.0, -1.0, 0.0, 3.0];
        let w = vec![1.0f32, -1.0, 2.0, 0.5, 0.5, 0.0];
        let mut bx = vec![x, vec![0.0; 2]];
        let mut bw = vec![w, vec![0.0; 2]];
        eval_kernel(&gb.row_sq_x, &env_mk, &[], &mut bx, &vec![Vec::new(); 2]).unwrap();
        eval_kernel(&gb.row_sq_w, &env_nk, &[], &mut bw, &vec![Vec::new(); 2]).unwrap();
        assert!((bx[1][0] - 5.0).abs() < 1e-6);
        assert!((bx[1][1] - 10.0).abs() < 1e-6);
        assert!((bw[1][0] - 6.0).abs() < 1e-6);
        assert!((bw[1][1] - 0.5).abs() < 1e-6);

        let vx = vec![0.1f32, 0.2];
        let vw = vec![0.5f32, 0.25];
        let mut bvz = vec![bx[1].clone(), vx, bw[1].clone(), vw, vec![0.0; 4]];
        eval_kernel(&gb.fwd_var, &env_mnk, &[], &mut bvz, &vec![Vec::new(); 5]).unwrap();
        // v_z[0,0] = 5*0.5 + 0.1*6 + 3*0.1*0.5 = 2.5 + 0.6 + 0.15 = 3.25
        assert!((bvz[4][0] - 3.25).abs() < 1e-5, "got {}", bvz[4][0]);

        // Verify zero-backend-change emission to Metal 4 MSL, StableHLO, and
        // CUDA TileIR.
        let env_mn = [("m", 2u32), ("n", 2u32)];
        let mlir_fwd = hlo::emit_hlo(&mb.fwd, &env_mn).unwrap();
        let mlir_bwd = hlo::emit_hlo(&mb.bwd, &env_mn).unwrap();
        let mlir_sm = hlo::emit_hlo(&sm, &env_mn).unwrap();
        assert!(mlir_fwd.contains("relu_bfwd") && mlir_bwd.contains("relu_bbwd"));
        assert!(mlir_sm.contains("amp_softmax_msg"));

        // Verify [SHH25] spectral prior + fused linear AMP damping + bwd_prec +
        // prec_col.
        let vp = prior_var(512, 512);
        assert!((vp - 0.003_012_6).abs() < 1e-5, "vp={vp}");
        let dl = damp_linear("amp_damp_lin", DType::F32, true);
        let sc = scale_cols("amp_scale_cols");
        let rsq_h = row_sq("amp_rsq_h16", DType::F16);
        let mut bdl = vec![
            vec![2.0f32, -4.0, 1.0, 3.0], // r_z [2, 2]
            vec![0.5f32, 2.0],            // rho_z [2]
            vec![3.0f32, 6.0],            // x_sq [2]
            vec![0.1f32, 0.2],            // v_x [2]
            vec![3.0f32, 1.5],            // w_sq [2]
            vec![2.0f32, 4.0],            // rho_w [2] -> vw = [0.5, 0.25]
            vec![0.0f32; 4],              // r_t
            vec![0.0f32; 4],              // rho_t
        ];
        eval_kernel(&dl, &env_mnk, &[], &mut bdl, &vec![Vec::new(); 8]).unwrap();
        // i=0, j=0: cav = 2/3, v_raw = 3*0.5 + 0.1*3 + 3*0.1*0.5 = 1.95, vz =
        // 1.3 inv_d = 1 / (1 + 0.5*1.3) = 1 / 1.65
        assert!((bdl[6][0] - (2.0 / 1.65)).abs() < 1e-5, "r_t={}", bdl[6][0]);
        assert!(
            (bdl[7][0] - (0.5 / 1.65)).abs() < 1e-5,
            "rho_t={}",
            bdl[7][0]
        );
        let mut bbp = vec![
            bdl[7].clone(),
            vec![3.0f32, 1.5],
            vec![2.0f32, 4.0],
            vec![0.0f32; 2],
        ];
        eval_kernel(&gb.bwd_prec, &env_mnk, &[], &mut bbp, &vec![Vec::new(); 4]).unwrap();
        // i=0: rho_t[0,0]*(3/3 + 0.5) + rho_t[0,1]*(1.5/3 + 0.25)
        let want_bp0 = bdl[7][0] * 1.5 + bdl[7][1] * 0.75;
        assert!(
            (bbp[3][0] - want_bp0).abs() < 1e-5,
            "bp0={} want={want_bp0}",
            bbp[3][0]
        );
        let mut bpc = vec![
            bdl[7].clone(),
            vec![3.0f32, 6.0],
            vec![0.1f32, 0.2],
            vec![0.0f32; 2],
            vec![2.0f32, 4.0],
        ];
        eval_kernel(
            &gb.prec_col,
            &[("n", 2u32), ("m", 2u32), ("k", 3u32)],
            &[10.0, 0.9, 1.0],
            &mut bpc,
            &vec![Vec::new(); 5],
        )
        .unwrap();
        let dr0 = bdl[7][0] * 1.1 + bdl[7][2] * 2.2;
        assert!((bpc[4][0] - (10.0 + 0.9 * (2.0 - 10.0) + dr0)).abs() < 1e-4);

        let bwp = bw_prox("amp_bw_prox");
        let mona = mona_blend("amp_mona");
        let sdot = snoo_dot("amp_snoo_dot");
        let sstp = snoo_step("amp_snoo_step");

        // Verify BW proximal Nesterov stays strictly positive even for negative
        // m.
        let mut bwb = vec![vec![0.1f32, 1.0], vec![2.0, 0.5], vec![10.0, 0.5]];
        eval_kernel(
            &bwp,
            &[("m", 1u32), ("n", 2u32)],
            &[0.8, 0.25],
            &mut bwb,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        assert!(bwb[0][0] > 0.0 && bwb[0][1] > 0.0);
        assert!((bwb[1][0] - 0.1).abs() < 1e-6);

        // Verify exact MONA 50/50 dual-EMA blend.
        let mut bmb = vec![vec![2.0f32, -4.0], vec![0.0, 2.0]];
        eval_kernel(
            &mona,
            &[("m", 1u32), ("n", 2u32)],
            &[0.9],
            &mut bmb,
            &vec![Vec::new(); 2],
        )
        .unwrap();
        assert!((bmb[0][0] - 1.0).abs() < 1e-6 && (bmb[0][1] - (-1.0)).abs() < 1e-6);
        assert!((bmb[1][0] - 0.2).abs() < 1e-6 && (bmb[1][1] - 1.4).abs() < 1e-6);

        // Verify SNOO dot + angle restart.
        let mut bsd = vec![
            vec![10.0f32, 0.0],
            vec![8.0, 1.0],
            vec![1.0, 3.0],
            vec![0.0],
        ];
        eval_kernel(
            &sdot,
            &[("m", 1u32), ("n", 2u32)],
            &[],
            &mut bsd,
            &vec![Vec::new(); 4],
        )
        .unwrap();
        assert!((bsd[3][0] - (-1.0)).abs() < 1e-6);
        let mut bss = vec![vec![8.0f32], vec![10.0], vec![5.0], vec![0.0]];
        eval_kernel(
            &sstp,
            &[("m", 1u32), ("n", 1u32)],
            &[0.7, 0.6, 1.0], // restart = 1 -> b_new = s = 2, w_new = 10 - 0.6*(1.4 + 2) = 7.96
            &mut bss,
            &vec![Vec::new(); 4],
        )
        .unwrap();
        assert!((bss[2][0] - 2.0).abs() < 1e-5);
        assert!((bss[0][0] - 7.96).abs() < 1e-4);

        let prog = Program::new("belief_smoke")
            .with_kernel(mb.fwd)
            .with_kernel(mb.bwd)
            .with_kernel(gb.row_sq_x)
            .with_kernel(gb.row_sq_w)
            .with_kernel(gb.fwd_var)
            .with_kernel(gb.damp)
            .with_kernel(gb.weight_stat)
            .with_kernel(gb.act_pull.unwrap())
            .with_kernel(gb.prec_update)
            .with_kernel(gb.bwd_prec)
            .with_kernel(gb.prec_col)
            .with_kernel(dl)
            .with_kernel(sc)
            .with_kernel(rsq_h)
            .with_kernel(bwp)
            .with_kernel(mona)
            .with_kernel(sdot)
            .with_kernel(sstp)
            .with_kernel(sm);
        let msl = metal::emit_program(&prog).unwrap();
        assert!(msl.contains("relu_bfwd") && msl.contains("relu_bbwd"));
        assert!(msl.contains("amp_gemm_var") && msl.contains("amp_softmax_msg"));
        let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
        assert!(tir.contains("relu_bfwd") && tir.contains("amp_softmax_msg"));
    }

    #[test]
    fn reduce_lift() {
        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        // 1. Quadratic RowReduce::Sum (norm-like): E[Z^2] = mu^2 + v, Var(Z^2) =
        //    4*mu^2*v + 2*v^2, alpha = 2*mu, v_res = 2*v^2.
        let sq_sum = KernelSpec {
            name: "sq_sum",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
                buf("y", DType::F32, Shape::Vec(m), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: m,
                cols: n,
                op: ReduceOp::Sum,
                map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
                out_buf: 1,
                post: vec![],
            },
        };
        let rb = lift_reduce(
            &sq_sum,
            0,
            Order::Gh3,
            ["sq_rfwd_m", "sq_rfwd_v", "sq_rnorm", "sq_rbwd"],
        )
        .unwrap();
        assert!(rb.norm_sum.is_none());
        let env = [("m", 2u32), ("n", 2u32)];
        let x = vec![1.0f32, -2.0, 0.5, 3.0];
        let v = vec![0.25f32, 0.5, 0.1, 0.2];
        let mut bm = vec![x.clone(), vec![0.0; 2], v.clone()];
        eval_kernel(&rb.fwd_mean, &env, &[], &mut bm, &vec![Vec::new(); 3]).unwrap();
        // row 0: (1 + 0.25) + (4 + 0.5) = 5.75; row 1: (0.25 + 0.1) + (9 + 0.2)
        // = 9.55
        assert!((bm[1][0] - 5.75).abs() < 1e-4, "m0={}", bm[1][0]);
        assert!((bm[1][1] - 9.55).abs() < 1e-4, "m1={}", bm[1][1]);
        let mut bv = vec![x.clone(), vec![0.0; 2], v.clone()];
        eval_kernel(&rb.fwd_var, &env, &[], &mut bv, &vec![Vec::new(); 3]).unwrap();
        // row 0: (4*1*0.25 + 2*0.0625) + (4*4*0.5 + 2*0.25) = 1.125 + 8.5 =
        // 9.625
        assert!((bv[1][0] - 9.625).abs() < 1e-3, "v0={}", bv[1][0]);
        let mut bb = vec![
            x,
            bm[1].clone(),
            v,
            vec![2.0, -1.0],
            vec![0.5, 0.25],
            vec![0.0; 4],
            vec![0.0; 4],
        ];
        eval_kernel(&rb.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();
        // (0,0): alpha=2, v_res=2*0.25^2=0.125, denom=1+0.5*0.125=1.0625
        assert!(
            (bb[5][0] - (4.0 / 1.0625)).abs() < 1e-3,
            "r_in0={}",
            bb[5][0]
        );
        assert!(
            (bb[6][0] - (2.0 / 1.0625)).abs() < 1e-3,
            "rho_in0={}",
            bb[6][0]
        );

        // 2. RowReduce::Max: symmetric tie split + sharp argmax limit.
        let rmax = KernelSpec {
            name: "row_max",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
                buf("y", DType::F32, Shape::Vec(m), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: m,
                cols: n,
                op: ReduceOp::Max,
                map_in: Expr::mat(0),
                out_buf: 1,
                post: vec![],
            },
        };
        let mb = lift_reduce(
            &rmax,
            0,
            Order::Gh3,
            ["mx_rfwd_m", "mx_rfwd_v", "mx_rnorm", "mx_rbwd"],
        )
        .unwrap();
        let norm_k = mb.norm_sum.as_ref().unwrap();
        let env2 = [("m", 2u32), ("n", 3u32)];
        // row 0: exact 2-way tie (2.0, 2.0, -5.0); row 1: unique max at col 2
        // with small v
        let xm = vec![2.0f32, 2.0, -5.0, -1.0, 0.0, 3.0];
        let vm = vec![0.25f32, 0.25, 0.25, 1.0e-4, 1.0e-4, 1.0e-4];
        let mut mm = vec![xm.clone(), vec![0.0; 2], vm.clone()];
        eval_kernel(&mb.fwd_mean, &env2, &[], &mut mm, &vec![Vec::new(); 3]).unwrap();
        assert!((mm[1][0] - 2.0).abs() < 1e-5 && (mm[1][1] - 3.0).abs() < 1e-5);
        let mut mv = vec![xm.clone(), vec![0.0; 2], vm.clone()];
        eval_kernel(&mb.fwd_var, &env2, &[], &mut mv, &vec![Vec::new(); 3]).unwrap();
        let mut mn = vec![
            xm.clone(),
            mm[1].clone(),
            vm.clone(),
            mv[1].clone(),
            vec![0.0; 2],
        ];
        eval_kernel(norm_k, &env2, &[], &mut mn, &vec![Vec::new(); 5]).unwrap();
        let mut mbw = vec![
            xm,
            mm[1].clone(),
            vm,
            mv[1].clone(),
            mn[4].clone(),
            vec![1.0, 1.0],
            vec![0.5, 0.5],
            vec![0.0; 6],
            vec![0.0; 6],
        ];
        eval_kernel(&mb.bwd, &env2, &[], &mut mbw, &vec![Vec::new(); 9]).unwrap();
        // Row 0 tie: cols 0 and 1 split credit equally (~0.5 each)
        assert!((mbw[7][0] - 0.5).abs() < 1e-3 && (mbw[7][1] - 0.5).abs() < 1e-3);
        assert!(mbw[7][2] < 1e-4);
        // Row 1 sharp max: col 2 takes ~1.0, others ~0.0
        assert!((mbw[7][5] - 1.0).abs() < 1e-4 && mbw[7][3] < 1e-4 && mbw[7][4] < 1e-4);

        // Verify zero-backend-change emission to HLO, Metal 4 MSL, and CUDA
        // TileIR.
        let _ = hlo::emit_hlo(&rb.fwd_mean, &env).unwrap();
        let _ = hlo::emit_hlo(&rb.fwd_var, &env).unwrap();
        let _ = hlo::emit_hlo(&rb.bwd, &env).unwrap();
        let _ = hlo::emit_hlo(&mb.fwd_mean, &env2).unwrap();
        let _ = hlo::emit_hlo(norm_k, &env2).unwrap();
        let _ = hlo::emit_hlo(&mb.bwd, &env2).unwrap();
        let prog = Program::new("reduce_belief")
            .with_kernel(rb.fwd_mean)
            .with_kernel(rb.fwd_var)
            .with_kernel(rb.bwd)
            .with_kernel(mb.fwd_mean)
            .with_kernel(mb.fwd_var)
            .with_kernel(mb.norm_sum.unwrap())
            .with_kernel(mb.bwd);
        let msl = metal::emit_program(&prog).unwrap();
        assert!(msl.contains("sq_rfwd_m") && msl.contains("mx_rbwd"));
        let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
        assert!(tir.contains("sq_rfwd_m") && tir.contains("mx_rnorm"));
    }

    #[test]
    fn csr_lift() {
        let base = crate::semantics::ir::ops::lbl_accum();
        let cb = lift_csr(&base, ["emb_cfwd_m", "emb_cfwd_v", "emb_cbwd"]).unwrap();
        let env = [
            ("width", 2u32),
            ("vocab", 4u32),
            ("slots", 2u32),
            ("tokens", 3u32),
            ("pairs", 3u32),
        ];
        // Rows [0, 2] -> tok 1, row [1] -> tok 3
        let u32_f = vec![
            Vec::new(),
            vec![1u32, 3],
            Vec::new(),
            vec![0u32, 2],
            vec![2u32, 1],
            vec![0u32, 2, 1],
        ];
        let src_m = vec![1.0f32, 2.0, -3.0, 4.0, 5.0, -1.0];
        let src_v = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let mut bm = vec![
            vec![0.0; 8],
            Vec::new(),
            src_m,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        let mut bv = vec![
            vec![0.0; 8],
            Vec::new(),
            src_v,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        eval_kernel(&cb.fwd_mean, &env, &[2.0], &mut bm, &u32_f).unwrap();
        eval_kernel(&cb.fwd_var, &env, &[4.0], &mut bv, &u32_f).unwrap();
        // tok 1 (rows 0, 2): col 0 -> 2*(1+5)=12, col 1 -> 2*(2-1)=2; var:
        // 4*(0.1+0.5)=2.4
        assert!((bm[0][1] - 12.0).abs() < 1e-5 && (bm[0][4 + 1] - 2.0).abs() < 1e-5);
        assert!((bv[0][1] - 2.4).abs() < 1e-5 && (bv[0][4 + 3] - 1.6).abs() < 1e-5);

        let bwd_env = [("tokens", 3u32), ("width", 2u32), ("vocab", 4u32)];
        let r_dst = vec![0.0, 1.0, 0.0, -2.0, 0.0, 3.0, 0.0, 4.0];
        let rho_dst = vec![0.0, 0.5, 0.0, 1.0, 0.0, 0.5, 0.0, 1.0];
        let mut bb = vec![
            Vec::new(),
            r_dst,
            rho_dst,
            bv[0].clone(),
            vec![0.0; 6],
            vec![0.0; 6],
        ];
        let u32_b = vec![
            vec![1u32, 3, 1],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        eval_kernel(&cb.bwd, &bwd_env, &[2.0], &mut bb, &u32_b).unwrap();
        // row 0, col 0 -> tok 1: denom = 1 + 0.5 * 2.4 = 2.2, r_src = 2 * 1.0 /
        // 2.2
        assert!((bb[4][0] - (2.0 / 2.2)).abs() < 1e-4, "r0={}", bb[4][0]);
        assert!((bb[5][0] - (2.0 / 2.2)).abs() < 1e-4, "rho0={}", bb[5][0]);

        let _ = hlo::emit_hlo(&cb.fwd_mean, &env).unwrap();
        let _ = hlo::emit_hlo(&cb.fwd_var, &env).unwrap();
        let _ = hlo::emit_hlo(&cb.bwd, &bwd_env).unwrap();
        let prog = Program::new("csr_belief")
            .with_kernel(cb.fwd_mean)
            .with_kernel(cb.fwd_var)
            .with_kernel(cb.bwd);
        let msl = metal::emit_program(&prog).unwrap();
        assert!(msl.contains("emb_cfwd_m") && msl.contains("emb_cbwd"));
        let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
        assert!(tir.contains("emb_cfwd_v") && tir.contains("emb_cbwd"));
    }

    #[test]
    fn mnd_gauge() {
        let mr = mnd_rows("mnd_r");
        let mc = mnd_cols("mnd_c");
        let ms = mnd_scale("mnd_s");
        let env_mn = [("m", 2u32), ("n", 3u32)];
        let env_nm = [("n", 3u32), ("m", 2u32)];
        // Anisotropic 2x3 gradient (row 0 is 10x larger than row 1).
        let g = vec![10.0f32, -20.0, 30.0, 1.0, 2.0, -3.0];
        let mean = vec![0.0f32; 6];
        let mut br = vec![g.clone(), mean.clone(), vec![0.0; 2], vec![0.0; 2]];
        eval_kernel(&mr, &env_mn, &[0.0], &mut br, &vec![Vec::new(); 4]).unwrap();
        let mut bc = vec![g.clone(), mean, vec![0.0; 3], vec![0.0; 3]];
        eval_kernel(&mc, &env_nm, &[0.0], &mut bc, &vec![Vec::new(); 4]).unwrap();
        let r_mean = (br[3][0] + br[3][1]) * 0.5;
        let c_mean = (bc[3][0] + bc[3][1] + bc[3][2]) / 3.0;
        let mut bg = vec![g.clone(), br[3].clone(), bc[3].clone()];
        eval_kernel(
            &ms,
            &env_mn,
            &[r_mean, c_mean, 1.0e-6],
            &mut bg,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        // Verify double pullback strict descent:
        // <G, D^{-1/2} G_tilde D^{-1/2}> == ||G_tilde||_F^2 > 0
        let g_tilde = bg[0].clone();
        let mut bp = vec![g_tilde.clone(), br[3].clone(), bc[3].clone()];
        eval_kernel(
            &ms,
            &env_mn,
            &[r_mean, c_mean, 1.0e-6],
            &mut bp,
            &vec![Vec::new(); 3],
        )
        .unwrap();
        let inner: f32 = g.iter().zip(&bp[0]).map(|(a, b)| a * b).sum();
        let sq: f32 = g_tilde.iter().map(|v| v * v).sum();
        assert!(
            inner > 0.0 && (inner - sq).abs() / sq.max(1.0) < 1.0e-4,
            "inner={inner} sq={sq}"
        );
        // Verify row-balance reduction: scaled row RMS ratio << raw 10.0x.
        let r0 = (g_tilde[0].powi(2) + g_tilde[1].powi(2) + g_tilde[2].powi(2)).sqrt();
        let r1 = (g_tilde[3].powi(2) + g_tilde[4].powi(2) + g_tilde[5].powi(2)).sqrt();
        assert!(
            (r0 / r1) < 3.5,
            "expected MND bi-diagonal balancing to cut 10x row ratio, got {}",
            r0 / r1
        );
        // Verify multi-target lowering (HLO, Metal 4 MSL, CUDA TileIR).
        let _ = hlo::emit_hlo(&mr, &env_mn).unwrap();
        let _ = hlo::emit_hlo(&mc, &env_nm).unwrap();
        let _ = hlo::emit_hlo(&ms, &env_mn).unwrap();
        let prog = Program::new("mnd_belief")
            .with_kernel(mr)
            .with_kernel(mc)
            .with_kernel(ms);
        let msl = metal::emit_program(&prog).unwrap();
        assert!(msl.contains("mnd_r") && msl.contains("mnd_c") && msl.contains("mnd_s"));
        let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
        assert!(tir.contains("mnd_r") && tir.contains("mnd_s"));
    }
}
