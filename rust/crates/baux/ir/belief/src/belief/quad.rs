//! Spectral priors, probabilists' Gauss--Hermite quadrature, orthonormal
//! Hermite basis projection, and Stein statistical linearization primitives.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::uop::{Expr, UnOp};

pub(super) const VAR_FLOOR: f32 = 1.0e-7;
pub(super) const OUT_FLOOR: f32 = 1.0e-6;
pub(super) const PREC_FLOOR: f32 = 1.0e-4;
pub(super) const PROBIT_K: f32 = 0.392_699_1;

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
    ///   - odd `j`: `fhat_j = sum_p coeffs[p] * (f(z_+p) - f(z_-p))`
    ///   - even `j`: `fhat_j = sum_p coeffs[p] * (f(z_+p) + f(z_-p) -
    ///     2*f(z_0))`
    ///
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

pub(super) fn c(v: f32) -> Expr {
    Expr::c(v)
}

pub(super) fn sq_expr(x: Expr) -> Expr {
    Expr::mul(x.clone(), x)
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

/// Gauss--Hermite moments `(m1, var_elem, alpha, v_res)` for a scalar `Expr`.
pub(super) struct GhMoments {
    pub(super) m1: Expr,
    pub(super) var_elem: Expr,
    pub(super) alpha: Expr,
    pub(super) v_res: Expr,
}

/// Evaluates Gauss--Hermite Parseval moments and Stein linearization terms for
/// `body` with respect to input buffer `in_buf` and variance buffer `var_slot`.
pub(super) fn gh_moments(
    body: &Expr,
    in_buf: usize,
    var_slot: usize,
    order: Order,
) -> Result<GhMoments, String> {
    let nodes = order.nodes();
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
        let fzk = subst_buf(body, in_buf, &zk)?;
        m1_terms.push(Expr::mul(c(wk), fzk.clone()));
        fz.push(fzk);
    }
    let m1 = sum_exprs(m1_terms);
    let fhats = hermite_coeffs(order, &fz);
    let var_elem = sum_exprs(fhats.iter().map(|fh| sq_expr(fh.clone())).collect());
    let alpha = Expr::div(fhats[0].clone(), std_e);
    let v_res = sum_exprs(fhats.into_iter().skip(1).map(sq_expr).collect());
    Ok(GhMoments {
        m1,
        var_elem,
        alpha,
        v_res,
    })
}

/// Exact Gauss--Hermite Stein / statistical-linearization centered backward
/// message:
/// - `denom = 1 + rho_out * v_res`
/// - `r_in = (alpha * r_out) / denom`
/// - `rho_in = (alpha^2 * rho_out) / denom`
pub(super) fn stein_pull(alpha: Expr, v_res: Expr, r_out: Expr, rho_out: Expr) -> (Expr, Expr) {
    let inv_d = Expr::div(c(1.0), Expr::fma(rho_out.clone(), v_res, c(1.0)));
    let r_in = Expr::mul(Expr::mul(alpha.clone(), r_out), inv_d.clone());
    let rho_in = Expr::mul(Expr::mul(sq_expr(alpha), rho_out), inv_d);
    (r_in, rho_in)
}
