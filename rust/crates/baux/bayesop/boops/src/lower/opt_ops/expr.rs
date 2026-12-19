//! Shared constants, [`OptMode`] taxonomy, and expression builders for
//! `opt_ops`.

use ::uop::uop::{BinOp, Expr, UnOp};

pub const VAR_FLOOR: f32 = 1.0e-6;
pub const MND_FLOOR: f32 = 1.0e-18;
pub const MND_EPS: f32 = 1.0e-2;
pub const MND_HI: f32 = 1.0e2;
pub const TIED_RIDGE: f32 = 1.0e-10;
pub const REL_ALPHA: f32 = 0.25;
pub const REL_SEC: f32 = 0.25;

/// Optimizer conditioning family lowered identically across CPU, Metal, and
/// CUDA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptMode {
    /// Factored row/column RMS equilibration (`[PGO26]`, `[SWL26]`) around
    /// Polar Express (`[APM+25]`).
    #[default]
    EquilPolar,
    /// Non-iterative factored row/column RMS equilibration with RMS norm
    /// normalization.
    EquilDiag,
    /// Rectangular Polar Express (`[APM+25]`) without row/column equilibration.
    Polar,
    /// Non-iterative deterministic diagonal column-precision scaling.
    ColScale,
    /// Two-sided Randomized Nyström preconditioning (`[FTU23]`) + Polar
    /// Express.
    NystromPolar,
    /// Non-iterative two-sided Randomized Nyström preconditioning (`[FTU23]`)
    /// with RMS Frobenius scaling matching Polar's step scale.
    NystromDiag,
    /// Input-only Randomized Nyström preconditioning (`[FTU23]`, `[DS26]`) on
    /// input activations + Polar Express.
    NystromLeft,
    /// [BAUX-experimental] Rank-`k` spiked subspace + scalar bulk polar hybrid
    /// (`SublinearRmt.lean`, related to `[DLNR25]`, `[LPJ+24]`, `[CEMT25]`):
    /// 7 GEMMs + `k x k` SPD solve and 1-step online subspace tracking.
    SpikedPolar,
    /// [BAUX-experimental] Composite secant-extrapolated momentum + row/column
    /// RMS equilibration + adaptive Frobenius scaling + rank-`k` spiked polar
    /// hybrid (`RelFaml.lean`).
    SecantSpiked,
    /// [BAUX-experimental] Stateless factored Walsh-Hadamard strip polar
    /// approximation (`StripPolar.lean`): zero extra persistent optimizer
    /// state, falling back to `emit_polar` when `side` has no valid
    /// factorization.
    HadamardPolar,
    /// [BAUX-experimental] Zero-lag DCT-II spiked-block polar hybrid
    /// (`PolyPolar.lean`): orthonormal DCT-II initial frame, 1-step zero-lag
    /// subspace refresh, top-`k` spike polar, and contiguous block-damped bulk.
    BlockPolar,
}

pub(super) fn c(v: f32) -> Expr {
    Expr::c(v)
}

pub(super) fn fin_mask(x: Expr) -> Expr {
    Expr::add(Expr::sub(x.clone(), x), c(1.0))
}

pub(super) fn clamp_sym(x: Expr, lim: f32) -> Expr {
    Expr::bin(BinOp::Min, Expr::max(x, c(-lim)), c(lim))
}

pub(super) fn ada_next(ssq: Expr, c_old: Expr, gs: Expr, beta: Expr) -> Expr {
    let gnrm = Expr::un(UnOp::Sqrt, Expr::max(ssq.clone(), c(0.0)));
    let ema = Expr::fma(
        beta.clone(),
        c_old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), gnrm.clone()),
    );
    let cand = Expr::sel(c_old.clone(), ema, gnrm);
    let ok = fin_mask(Expr::add(ssq, cand.clone()));
    Expr::sel(gs, Expr::sel(ok, cand, c_old.clone()), c_old)
}

pub(super) fn anorm_inv(ssq_raw: Expr, c_val: Expr, eps: Expr) -> Expr {
    let ssq = Expr::max(ssq_raw, c(0.0));
    let nrm = Expr::un(UnOp::Sqrt, ssq);
    let denom = Expr::max(c_val, Expr::max(nrm, eps));
    Expr::div(c(1.0), denom)
}

pub(super) fn gated_ema(beta: Expr, old: Expr, val: Expr, gs: Expr, floor: f32) -> Expr {
    let cand = Expr::fma(
        beta.clone(),
        old.clone(),
        Expr::mul(Expr::sub(c(1.0), beta), val),
    );
    Expr::sel(
        gs,
        Expr::sel(
            fin_mask(cand.clone()),
            Expr::max(cand, c(floor)),
            old.clone(),
        ),
        old,
    )
}

pub(super) fn mnd_prod(rv: Expr, cv: Expr, rm_raw: Expr, cm_raw: Expr, eps_in: Expr) -> Expr {
    let rm = Expr::max(rm_raw, c(MND_FLOOR));
    let cm = Expr::max(cm_raw, c(MND_FLOOR));
    let eps = Expr::max(eps_in, c(MND_FLOOR));
    let hi = c(MND_HI);
    let rn = Expr::bin(
        BinOp::Min,
        Expr::max(Expr::div(rv, rm), eps.clone()),
        hi.clone(),
    );
    let cn = Expr::bin(BinOp::Min, Expr::max(Expr::div(cv, cm), eps), hi);
    Expr::mul(rn, cn)
}

pub(super) fn gs_out(num: Expr, den: Expr, eps: Expr) -> Expr {
    let raw_a = Expr::div(num, Expr::max(den.clone(), eps));
    let alpha = Expr::sel(
        den,
        Expr::sel(fin_mask(raw_a.clone()), raw_a, c(0.0)),
        c(0.0),
    );
    Expr::sub(Expr::mat(0), Expr::mul(alpha, Expr::mat(1)))
}

pub(super) fn rmt_invseff(csq: Expr, s2: Expr, inv_bulk: Expr) -> Expr {
    let rem = Expr::max(Expr::sub(c(1.0), csq), c(0.0));
    Expr::un(
        UnOp::Rsqrt,
        Expr::max(Expr::fma(rem, inv_bulk, s2), c(1.0e-12)),
    )
}
