//! Pure `#![no_std]` Local Ordinary Kriging (`laGP`, Gramacy & Apley 2015) with
//! Matérn-5/2 and Squared-Exponential kernels, jitter-escalating Cholesky,
//! signed-weight extrapolation, exact duplicate-point immunity, and closed-form
//! Dubrule (1983) leave-one-out cross-validation.
//!
//! Uses fixed-capacity stack buffers (`k <= MAX_K = 32`) with zero heap
//! allocation and zero `std` dependency.

use super::super::real::Real;

/// Maximum local neighborhood size supported on the stack.
pub const MAX_K: usize = 32;

const SQRT_5: f64 = 2.236_067_977_499_789_8;
const PIVOT_FLOOR: f64 = 1.0e-15;
const JITTER_LADDER: [f64; 9] = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0];

/// Isotropic stationary correlation kernel (`k(0) = 1`) for Local Ordinary
/// Kriging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KrigKernel {
    /// Matérn-5/2: `(1 + sqrt(5) u + 5/3 u^2) exp(-sqrt(5) u)`, `u = r / ell`.
    #[default]
    Matern52,
    /// Squared-Exponential (RBF): `exp(-u^2 / 2)`, `u = r / ell`.
    SquaredExp,
}

impl KrigKernel {
    /// Evaluates the correlation kernel at Euclidean distance `dist >= 0`.
    #[inline]
    pub fn eval(self, dist: f64, lengthscale: f64) -> f64 {
        let u = dist.max(0.0) / lengthscale;
        match self {
            Self::Matern52 => {
                let s = SQRT_5 * u;
                (1.0 + s + (5.0 / 3.0) * u * u) * Real::exp(-s)
            }
            Self::SquaredExp => Real::exp(-0.5 * u * u),
        }
    }

    /// Evaluates the correlation kernel at squared Euclidean distance `dist_sq
    /// >= 0`.
    #[inline]
    pub fn eval_sq(self, dist_sq: f64, lengthscale: f64) -> f64 {
        let d2 = dist_sq.max(0.0);
        match self {
            Self::Matern52 => self.eval(Real::sqrt(d2), lengthscale),
            Self::SquaredExp => {
                let denom = 2.0 * lengthscale * lengthscale;
                Real::exp(-d2 / denom)
            }
        }
    }
}

/// Configuration for Local Ordinary Kriging (`laGP`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KrigConfig {
    /// Stationary correlation kernel (`Matern52` or `SquaredExp`).
    pub kernel: KrigKernel,
    /// Local neighborhood size `1 <= k <= MAX_K`.
    pub k: usize,
    /// Initial/fixed correlation lengthscale `ell > 0`.
    pub lengthscale: f64,
    /// Base diagonal nugget `eta >= 0` (observation noise-to-signal ratio).
    pub nugget: f64,
    /// Enable automatic Dubrule LOO `(lengthscale, nugget)` selection on fit.
    pub auto_tune: bool,
}

impl Default for KrigConfig {
    fn default() -> Self {
        Self {
            kernel: KrigKernel::Matern52,
            k: 16,
            lengthscale: 1.0,
            nugget: 1.0e-8,
            auto_tune: true,
        }
    }
}

impl KrigConfig {
    pub fn validate(self) -> Result<Self, &'static str> {
        if self.k == 0
            || self.k > MAX_K
            || !self.lengthscale.is_finite()
            || self.lengthscale <= 0.0
            || !self.nugget.is_finite()
            || self.nugget < 0.0
        {
            return Err("invalid kriging configuration");
        }
        Ok(self)
    }
}

/// Ordinary Kriging posterior prediction `(mean, variance, std)` at a query.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KrigPred {
    pub mean: f64,
    pub variance: f64,
    pub std: f64,
}

/// Closed-form Dubrule (1983) leave-one-out cross-validation diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LooStats {
    pub mse: f64,
    pub nll: f64,
    pub errors: [f64; MAX_K],
    pub count: usize,
}

impl Default for LooStats {
    fn default() -> Self {
        Self {
            mse: 0.0,
            nll: 0.0,
            errors: [0.0; MAX_K],
            count: 0,
        }
    }
}

/// Squared Euclidean distance between two equal-length slices.
#[inline]
pub fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let d = ai - bi;
        sum += d * d;
    }
    sum
}

/// Attempts in-place lower-triangular Cholesky `L L^T = mat + diag_add * I`.
fn chol_factor(
    mat: &[[f64; MAX_K]; MAX_K],
    k: usize,
    diag_add: f64,
    chol: &mut [[f64; MAX_K]; MAX_K],
) -> bool {
    for i in 0..k {
        for j in 0..=i {
            let mut sum = mat[i][j];
            if i == j {
                sum += diag_add;
            }
            for p in 0..j {
                sum -= chol[i][p] * chol[j][p];
            }
            if i == j {
                if !sum.is_finite() || sum <= PIVOT_FLOOR {
                    return false;
                }
                chol[i][j] = Real::sqrt(sum);
            } else {
                let v = sum / chol[j][j];
                if !v.is_finite() {
                    return false;
                }
                chol[i][j] = v;
            }
        }
    }
    true
}

/// Solves `(L L^T) x = rhs` via forward and backward substitution.
fn solve_chol(chol: &[[f64; MAX_K]; MAX_K], k: usize, rhs: &[f64]) -> [f64; MAX_K] {
    let mut z = [0.0; MAX_K];
    for i in 0..k {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= chol[i][j] * z[j];
        }
        z[i] = sum / chol[i][i];
    }
    let mut x = [0.0; MAX_K];
    for i in (0..k).rev() {
        let mut sum = z[i];
        for j in (i + 1)..k {
            sum -= chol[j][i] * x[j];
        }
        x[i] = sum / chol[i][i];
    }
    x
}

/// Computes the exact diagonal of `A^{-1} = (L L^T)^{-1}` in `O(k^3 / 6)`:
/// `(A^{-1})_{jj} = ||L^{-1} e_j||_2^2`.
fn chol_invdiag(chol: &[[f64; MAX_K]; MAX_K], k: usize) -> [f64; MAX_K] {
    let mut diag = [0.0; MAX_K];
    let mut z = [0.0; MAX_K];
    for j in 0..k {
        let inv_jj = 1.0 / chol[j][j];
        z[j] = inv_jj;
        let mut norm_sq = inv_jj * inv_jj;
        for r in (j + 1)..k {
            let mut sum = 0.0;
            for c in j..r {
                sum -= chol[r][c] * z[c];
            }
            let zr = sum / chol[r][r];
            z[r] = zr;
            norm_sq += zr * zr;
        }
        diag[j] = norm_sq;
    }
    diag
}

/// Factored stack-allocated Local Ordinary Kriging model (`k <= MAX_K`).
#[derive(Clone, Debug)]
pub struct LocalKrig {
    k: usize,
    kernel: KrigKernel,
    lengthscale: f64,
    nugget: f64,
    jitter: f64,
    chol: [[f64; MAX_K]; MAX_K],
    inv_diag: [f64; MAX_K],
    ones_sol: [f64; MAX_K],
    ones_sum: f64,
    mean_hat: f64,
    alpha: [f64; MAX_K],
    tau_sq: f64,
    df_eff: f64,
}

impl LocalKrig {
    /// Fits Local Ordinary Kriging from a row-major `k x k` squared-distance
    /// matrix `dist_sq` and target vector `y`.
    pub fn fit_dist(
        dist_sq: &[f64],
        y: &[f64],
        k: usize,
        kernel: KrigKernel,
        lengthscale: f64,
        nugget: f64,
    ) -> Result<Self, &'static str> {
        if k == 0
            || k > MAX_K
            || dist_sq.len() < k * k
            || y.len() < k
            || !lengthscale.is_finite()
            || lengthscale <= 0.0
            || !nugget.is_finite()
            || nugget < 0.0
        {
            return Err("invalid local kriging inputs");
        }
        if y[..k].iter().any(|v| !v.is_finite()) {
            return Err("non-finite target in local kriging");
        }

        let mut k_mat = [[0.0; MAX_K]; MAX_K];
        for i in 0..k {
            k_mat[i][i] = 1.0;
            for j in (i + 1)..k {
                let d2 = dist_sq[i * k + j];
                if !d2.is_finite() {
                    return Err("non-finite distance in local kriging");
                }
                let val = kernel.eval_sq(d2, lengthscale);
                k_mat[i][j] = val;
                k_mat[j][i] = val;
            }
        }

        let mut chol = [[0.0; MAX_K]; MAX_K];
        let mut jitter = JITTER_LADDER[JITTER_LADDER.len() - 1];
        let mut factored = false;
        for &jit in &JITTER_LADDER {
            if chol_factor(&k_mat, k, nugget + jit, &mut chol) {
                jitter = jit;
                factored = true;
                break;
            }
        }
        if !factored {
            return Err("cholesky factorization failed");
        }

        let ones = [1.0; MAX_K];
        let ones_sol = solve_chol(&chol, k, &ones[..k]);
        let mut ones_sum = 0.0;
        let mut ones_y = 0.0;
        for i in 0..k {
            ones_sum += ones_sol[i];
            ones_y += ones_sol[i] * y[i];
        }
        if !ones_sum.is_finite() || ones_sum <= PIVOT_FLOOR {
            return Err("degenerate kriging precision sum");
        }
        let mean_hat = ones_y / ones_sum;

        let mut resid = [0.0; MAX_K];
        for i in 0..k {
            resid[i] = y[i] - mean_hat;
        }
        let alpha = solve_chol(&chol, k, &resid[..k]);

        let inv_diag = chol_invdiag(&chol, k);
        let eta_eff = nugget + jitter;
        let mut tr_inv = 0.0;
        let mut quad = 0.0;
        for i in 0..k {
            tr_inv += inv_diag[i];
            quad += resid[i] * alpha[i];
        }
        // Effective degrees of freedom: tr(K_corr (K_corr + eta I)^{-1}) = k -
        // eta tr(A^{-1}). Invariant under exact duplicate observations, giving
        // 1.000x duplicate immunity.
        let df_eff = (k as f64 - eta_eff * tr_inv).max(1.0);
        let tau_sq = (quad.max(0.0)) / df_eff;

        Ok(Self {
            k,
            kernel,
            lengthscale,
            nugget,
            jitter,
            chol,
            inv_diag,
            ones_sol,
            ones_sum,
            mean_hat,
            alpha,
            tau_sq,
            df_eff,
        })
    }

    /// Fits Local Ordinary Kriging directly from a flat row-major `k x dim`
    /// neighbor matrix `xs` and target slice `y`.
    pub fn fit_flat(
        xs: &[f64],
        dim: usize,
        k: usize,
        y: &[f64],
        kernel: KrigKernel,
        lengthscale: f64,
        nugget: f64,
    ) -> Result<Self, &'static str> {
        if dim == 0 || k == 0 || k > MAX_K || xs.len() < k * dim {
            return Err("invalid point matrix for local kriging");
        }
        let mut dist_sq = [0.0; MAX_K * MAX_K];
        for i in 0..k {
            let xi = &xs[i * dim..(i + 1) * dim];
            for j in (i + 1)..k {
                let xj = &xs[j * dim..(j + 1) * dim];
                let d2 = sq_dist(xi, xj);
                dist_sq[i * k + j] = d2;
                dist_sq[j * k + i] = d2;
            }
        }
        Self::fit_dist(&dist_sq[..k * k], y, k, kernel, lengthscale, nugget)
    }

    pub const fn k(&self) -> usize {
        self.k
    }

    pub const fn kernel(&self) -> KrigKernel {
        self.kernel
    }

    pub const fn lengthscale(&self) -> f64 {
        self.lengthscale
    }

    pub const fn nugget(&self) -> f64 {
        self.nugget
    }

    pub const fn jitter(&self) -> f64 {
        self.jitter
    }

    pub const fn mean_hat(&self) -> f64 {
        self.mean_hat
    }

    pub const fn tau_sq(&self) -> f64 {
        self.tau_sq
    }

    pub const fn df_eff(&self) -> f64 {
        self.df_eff
    }

    /// Predicts `(mean, variance, std)` from the correlation vector
    /// `k_q[0..k]`.
    pub fn predict_corr(&self, k_q: &[f64]) -> KrigPred {
        let mut mean_delta = 0.0;
        for i in 0..self.k {
            mean_delta += k_q[i] * self.alpha[i];
        }
        let mean = self.mean_hat + mean_delta;

        let w = solve_chol(&self.chol, self.k, &k_q[..self.k]);
        let mut quad_q = 0.0;
        let mut one_w = 0.0;
        for i in 0..self.k {
            quad_q += k_q[i] * w[i];
            one_w += w[i];
        }
        let u = 1.0 - one_w;
        let corr_var = (1.0 - quad_q + (u * u) / self.ones_sum).max(0.0);
        let variance = (self.tau_sq * corr_var).max(0.0);
        let std = Real::sqrt(variance);
        KrigPred {
            mean,
            variance,
            std,
        }
    }

    /// Predicts `(mean, variance, std)` from squared distances
    /// `q_dist_sq[0..k]` between the query and the `k` local neighbors.
    pub fn predict_sq(&self, q_dist_sq: &[f64]) -> KrigPred {
        let mut k_q = [0.0; MAX_K];
        for i in 0..self.k {
            k_q[i] = self.kernel.eval_sq(q_dist_sq[i], self.lengthscale);
        }
        self.predict_corr(&k_q[..self.k])
    }

    /// Predicts `(mean, variance, std)` at query `q` given the flat row-major
    /// `k x dim` neighbor matrix `xs`.
    pub fn predict_point(&self, xs: &[f64], dim: usize, q: &[f64]) -> KrigPred {
        let mut q_dist_sq = [0.0; MAX_K];
        for i in 0..self.k {
            let xi = &xs[i * dim..(i + 1) * dim];
            q_dist_sq[i] = sq_dist(xi, q);
        }
        self.predict_sq(&q_dist_sq[..self.k])
    }

    /// Closed-form Dubrule (1983) exact Ordinary Kriging Leave-One-Out error:
    /// `e_i = (K^{-1} (y - m_hat 1))_i / ((K^{-1})_{ii} - (K^{-1} 1)_i^2 / (1^T
    /// K^{-1} 1))` in `O(k^3)` with zero per-fold re-factorization.
    pub fn dubrule_loo(&self) -> LooStats {
        if self.k < 2 {
            return LooStats::default();
        }
        let mut errors = [0.0; MAX_K];
        let mut sum_sq = 0.0;
        let mut sum_nll = 0.0;
        let mut valid = 0usize;
        for i in 0..self.k {
            let v_i = self.ones_sol[i];
            let b_ii = self.inv_diag[i] - (v_i * v_i) / self.ones_sum;
            if b_ii > PIVOT_FLOOR {
                let e_i = self.alpha[i] / b_ii;
                errors[i] = e_i;
                sum_sq += e_i * e_i;
                let var_i = (self.tau_sq / b_ii).max(1.0e-18);
                sum_nll += 0.5 * (Real::ln(var_i) + (e_i * e_i) / var_i);
                valid += 1;
            }
        }
        if valid == 0 {
            return LooStats {
                mse: f64::INFINITY,
                nll: f64::INFINITY,
                errors,
                count: self.k,
            };
        }
        let inv_v = 1.0 / valid as f64;
        LooStats {
            mse: sum_sq * inv_v,
            nll: sum_nll * inv_v,
            errors,
            count: self.k,
        }
    }
}

/// Tunes `(lengthscale, nugget)` on a local `k`-neighborhood by minimizing
/// closed-form Dubrule (1983) LOO MSE over a compact log-spaced grid.
pub fn tune_local(
    dist_sq: &[f64],
    y: &[f64],
    k: usize,
    kernel: KrigKernel,
    base_ell: f64,
    base_nugget: f64,
) -> Result<LocalKrig, &'static str> {
    const ELL_MULT: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
    const NUGGETS: [f64; 4] = [1.0e-8, 1.0e-5, 1.0e-3, 1.0e-1];

    let mut best: Option<(f64, LocalKrig)> = None;
    let ell_scale = if base_ell.is_finite() && base_ell > 0.0 {
        base_ell
    } else {
        1.0
    };
    for &mult in &ELL_MULT {
        let ell = ell_scale * mult;
        for &nug in &NUGGETS {
            let eta = nug.max(base_nugget);
            if let Ok(model) = LocalKrig::fit_dist(dist_sq, y, k, kernel, ell, eta) {
                let score = model.dubrule_loo().mse;
                if score.is_finite() {
                    let replace = match &best {
                        Some((best_mse, _)) => score < *best_mse,
                        None => true,
                    };
                    if replace {
                        best = Some((score, model));
                    }
                }
            }
        }
    }
    match best {
        Some((_, model)) => Ok(model),
        None => LocalKrig::fit_dist(dist_sq, y, k, kernel, ell_scale, base_nugget),
    }
}
