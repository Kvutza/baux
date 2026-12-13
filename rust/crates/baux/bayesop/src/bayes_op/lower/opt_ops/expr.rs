//! Shared constants, [`OptMode`] taxonomy, and expression builders for
//! `opt_ops`.

use baux_ir::uop::{BinOp, Expr, UnOp};

pub(crate) const VAR_FLOOR: f32 = 1.0e-6;
pub(crate) const MND_FLOOR: f32 = 1.0e-18;
pub(crate) const MND_EPS: f32 = 1.0e-2;
pub(crate) const MND_HI: f32 = 1.0e2;
pub(crate) const TIED_RIDGE: f32 = 1.0e-10;
pub(crate) const REL_ALPHA: f32 = 0.25;
pub(crate) const REL_SEC: f32 = 0.25;

/// Optimizer conditioning family lowered identically across CPU, Metal, and
/// CUDA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptMode {
    /// Corrected Grothendieck--MND bi-diagonal scaling (`[PGO26]`) around
    /// Polar Express (`[AM+25]`).
    #[default]
    MndPolar,
    /// Pure `0-NS5` centered bi-diagonal MND scaling with RMS norm
    /// normalization.
    MndDiag,
    /// Rectangular Polar Express without MND bi-diagonal scaling.
    Polar,
    /// Pure `0-NS5` diagonal Polya--Gamma precision update.
    Polya,
    /// Two-sided `[FTU23]` `SpikeWhitener` (`KronScreen`) + Polar Express.
    KronPolar,
    /// Pure `0-NS5` two-sided `[FTU23]` `SpikeWhitener` (`KronScreen`) with
    /// RMS Frobenius scaling matching Polar's step scale.
    KronDiag,
    /// Input-only tail-floored Woodbury Newton--Muon (`[DS26]`): single-side
    /// `[FTU23]` `SpikeWhitener` on input activations (`spike_l` only) +
    /// Polar Express.
    NewtonPolar,
    /// Zero `D x D`-inversion RMT Relativistic Polar (`SublinearRmt.lean`,
    /// `[DLNR25]`, `[LPJ+24]`, `[CEMT25]`): zero covariance, zero `O(d^3)`
    /// Newton--Schulz, `7` GEMMs (`3` thin `k x m x n` + `2` `k x k x side` +
    /// `2` tiny `k x k x k`) + `k x k` `spd_tiny` and `1`-step online subspace
    /// tracking (`k = spike_rank`).
    RmtPolar,
    /// Sub-cubic Relativistic Spiked FAML (`RelFaml.lean`): optional
    /// 1-eval/step secant-optimistic momentum (`secant > 0`, default `0`),
    /// single-matrix bi-diagonal MND preconditioning (omitted on stacked MoE
    /// experts), fitting-free per-matrix `AdaNs` scale (`RelFaml.mat_ada`),
    /// and calibrated `7`-GEMM `spikedRel` (`k = spike_rank`).
    RelFaml,
    /// Stateless factored Hadamard Strip-Polar (`StripPolar.lean`): zero extra
    /// persistent optimizer state, unconditional unit spectral ball
    /// (`StripPolar.strip_ball`), exact inner-block Kronecker cancellation
    /// (`StripPolar.polar_left`), and exact balanced rank-1 Polar recovery
    /// (`StripPolar.strip_rankone`). Lowers 1- or 2-stage factored Hadamard
    /// (`p = p_1 * p_2 <= 1024`, strip height `b = strip_width <= 32`,
    /// `side <= 32,768`, `4 m n (b + p_1 + p_2)` FLOPs), falling back to
    /// `emit_polar` when `side` has no valid factorization.
    StripPolar,
    /// Zero-lag Spiked-Block Relativistic Polar (`PolyPolar.lean`):
    /// delocalized orthonormal DCT-II initial frame, 1-step zero-lag subspace
    /// refresh (`PolyPolar.refresh_mono`, `refresh_exact`), exact top-`k`
    /// relativistic spike polar, and full-rank contiguous block-relativistic
    /// bulk (`PolyPolar.relstrip_lin`, `relstrip_iso`, `exact_diag`,
    /// `sb_orth`, `sb_ball`) in `O(m n (k + b)) = O(m n polylog D)` FLOPs with
    /// zero `O(D^3)` Newton--Schulz and zero `sqrt(p)` width collapse.
    PolyPolar,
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
