//! No-dimensional online signed `L1`-variation kernel coreset
//! (`NoDim.norma_core`) and noise-robust dead-zone RKHS Kaczmarz tilted-cone
//! bounds (`SecantOnline.kacz_noisy`, `SecantOnline.cone_cert`).
//!
//! Compiles in `#![no_std]` with `alloc` and zero Gram-matrix allocation.

use alloc::vec::Vec;

use super::super::real::Real;

/// Configuration for [`SignedCoreset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignedCoresetConfig {
    /// Maximum number of signed coreset support points `r >= 1` (`O(r)` eval).
    pub coreset_size: usize,
    /// Strong-convexity regularization parameter `lambda > 0` for `normaIter`.
    pub lambda: f64,
    /// Isotropic RBF kernel lengthscale `ell > 0` (`k(x, x) = 1`).
    pub lengthscale: f64,
    /// Bounded observation noise `eta >= 0` for dead-zone Kaczmarz and cones.
    pub noise_eta: f64,
    /// Initial RKHS error radius `R_0 >= 0` (`||f - f_hat||_H <= R_0`).
    pub initial_radius: f64,
}

impl Default for SignedCoresetConfig {
    fn default() -> Self {
        Self {
            coreset_size: 32,
            lambda: 0.1,
            lengthscale: 1.0,
            noise_eta: 0.0,
            initial_radius: 1.0,
        }
    }
}

impl SignedCoresetConfig {
    pub fn validate(self) -> Result<Self, &'static str> {
        if self.coreset_size == 0
            || !self.lambda.is_finite()
            || self.lambda <= 0.0
            || !self.lengthscale.is_finite()
            || self.lengthscale <= 0.0
            || !self.noise_eta.is_finite()
            || self.noise_eta < 0.0
            || !self.initial_radius.is_finite()
            || self.initial_radius < 0.0
        {
            return Err("invalid signed coreset configuration");
        }
        Ok(self)
    }
}

/// Tilted RKHS cone certificate (`SecantOnline.cone_cert`) at a query `q`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConeBound {
    pub center: f64,
    pub radius: f64,
    pub lower: f64,
    pub upper: f64,
}

/// Unit-norm RBF kernel `k(x, q) = exp(-||x - q||^2 / (2 * ell^2))` with
/// `||phi(x)||_H = sqrt(k(x, x)) = 1`.
#[inline]
pub fn rbf_kernel(x: &[f64], q: &[f64], lengthscale: f64) -> f64 {
    let mut sq = 0.0;
    for (&xi, &qi) in x.iter().zip(q.iter()) {
        let d = xi - qi;
        sq += d * d;
    }
    let denom = 2.0 * lengthscale * lengthscale;
    Real::exp(-sq / denom)
}

/// RKHS kernel metric distance `d_k(q, x) = ||psi(q) - psi(x)||_H = sqrt(2 - 2
/// k(q, x))`.
#[inline]
pub fn kernel_distance(x: &[f64], q: &[f64], lengthscale: f64) -> f64 {
    let k = rbf_kernel(x, q, lengthscale);
    let sq = (2.0 - 2.0 * k).max(0.0);
    Real::sqrt(sq)
}

/// Online `normaIter` + `r`-point signed `L1`-variation kernel coreset with
/// dead-zone RKHS Kaczmarz and tilted-cone bounds. Never forms a Gram matrix.
#[derive(Clone, Debug)]
pub struct SignedCoreset {
    config: SignedCoresetConfig,
    dim: usize,
    // Online normaIter state: f_t = -(1 / (lambda * t)) * sum_{s < t} e_s *
    // phi_s
    step: usize,
    norma_points: Vec<f64>,
    norma_residuals: Vec<f64>,
    max_abs_residual: f64,
    // Compressed r-point signed L1 coreset: (L1 / m) * sum_{s < m} sgn_s *
    // k(c_s, q)
    coreset_points: Vec<f64>,
    coreset_signs: Vec<f64>,
    l1_weight: f64,
    coreset_len: usize,
    // Dead-zone RKHS Kaczmarz state (SecantOnline.kacz_noisy)
    kacz_points: Vec<f64>,
    kacz_weights: Vec<f64>,
    anchor_points: Vec<f64>,
    anchor_values: Vec<f64>,
    radius_sq: f64,
    kacz_updates: usize,
}

impl SignedCoreset {
    pub fn new(dim: usize, config: SignedCoresetConfig) -> Result<Self, &'static str> {
        let config = config.validate()?;
        if dim == 0 {
            return Err("signed coreset dimension must be positive");
        }
        Ok(Self {
            config,
            dim,
            step: 0,
            norma_points: Vec::new(),
            norma_residuals: Vec::new(),
            max_abs_residual: 0.0,
            coreset_points: Vec::new(),
            coreset_signs: Vec::new(),
            l1_weight: 0.0,
            coreset_len: 0,
            kacz_points: Vec::new(),
            kacz_weights: Vec::new(),
            anchor_points: Vec::new(),
            anchor_values: Vec::new(),
            radius_sq: config.initial_radius * config.initial_radius,
            kacz_updates: 0,
        })
    }

    pub const fn config(&self) -> SignedCoresetConfig {
        self.config
    }

    pub const fn dim(&self) -> usize {
        self.dim
    }

    pub const fn step(&self) -> usize {
        self.step
    }

    pub const fn coreset_len(&self) -> usize {
        self.coreset_len
    }

    pub const fn l1_weight(&self) -> f64 {
        self.l1_weight
    }

    pub const fn max_residual(&self) -> f64 {
        self.max_abs_residual
    }

    pub const fn kacz_updates(&self) -> usize {
        self.kacz_updates
    }

    pub fn kacz_radius(&self) -> f64 {
        Real::sqrt(self.radius_sq.max(0.0))
    }

    /// Uniform `NoDim.norma_core` coreset approximation bound `L1 / sqrt(r)`.
    pub fn error_bound(&self) -> f64 {
        if self.coreset_len == 0 {
            return 0.0;
        }
        self.l1_weight / Real::sqrt(self.coreset_len as f64)
    }

    /// Exact `O(r)` evaluation of the signed `L1` coreset at query `q`.
    pub fn predict_coreset(&self, q: &[f64]) -> f64 {
        if self.coreset_len == 0 || self.l1_weight == 0.0 {
            return 0.0;
        }
        let mut sum = 0.0;
        for s in 0..self.coreset_len {
            let start = s * self.dim;
            let pt = &self.coreset_points[start..start + self.dim];
            sum += self.coreset_signs[s] * rbf_kernel(pt, q, self.config.lengthscale);
        }
        (self.l1_weight / self.coreset_len as f64) * sum
    }

    /// Exact evaluation of the unrolled `normaIter` iterate at query `q`.
    pub fn predict_exact(&self, q: &[f64]) -> f64 {
        if self.step == 0 {
            return 0.0;
        }
        let scale = -1.0 / (self.config.lambda * self.step as f64);
        let mut sum = 0.0;
        for s in 0..self.step {
            let start = s * self.dim;
            let pt = &self.norma_points[start..start + self.dim];
            sum += self.norma_residuals[s] * rbf_kernel(pt, q, self.config.lengthscale);
        }
        scale * sum
    }

    /// Online `normaIter` update with residual `e_t = f_t(x) - y`, followed by
    /// `O(t + r)` deterministic signed `L1` coreset compression (zero Gram
    /// matrix).
    #[must_use]
    pub fn update_norma(mut self, x: &[f64], y: f64) -> Result<(Self, f64), &'static str> {
        if x.len() != self.dim || !y.is_finite() || x.iter().any(|v| !v.is_finite()) {
            return Err("invalid observation for normaIter update");
        }
        let pred = self.predict_coreset(x);
        let residual = pred - y;
        self.norma_points.extend_from_slice(x);
        self.norma_residuals.push(residual);
        self.step += 1;
        let abs_e = residual.abs();
        if abs_e > self.max_abs_residual {
            self.max_abs_residual = abs_e;
        }
        let next = self.compress_coreset();
        Ok((next, residual))
    }

    fn herding_atoms(&self, inv_lt: f64, l1: f64) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
        // Precompute signed target inner products `<mu, s_j K(x_j, .)>` for
        // each nonzero-weight support atom so each Frank-Wolfe / herding step
        // runs in `O(step)` with zero Gram-matrix storage.
        let mut signs = alloc::vec![0.0f64; self.step];
        let mut mu_dot = alloc::vec![0.0f64; self.step];
        let mut active: Vec<usize> = Vec::with_capacity(self.step);
        for j in 0..self.step {
            let alpha = -self.norma_residuals[j] * inv_lt;
            if alpha == 0.0 {
                continue;
            }
            let sj = if alpha >= 0.0 { 1.0 } else { -1.0 };
            signs[j] = sj;
            let pj = &self.norma_points[j * self.dim..(j + 1) * self.dim];
            mu_dot[j] = sj * (self.predict_exact(pj) / l1);
            active.push(j);
        }
        (signs, mu_dot, active)
    }

    fn best_atom(active: &[usize], mu_dot: &[f64], sum_dot: &[f64], scale: f64) -> usize {
        let mut best_pos = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (pos, &j) in active.iter().enumerate() {
            let score = scale * mu_dot[j] - sum_dot[pos];
            if score > best_score {
                best_score = score;
                best_pos = pos;
            }
        }
        best_pos
    }

    /// Compresses the `normaIter` weights `alpha_s = -e_s / (lambda * t)` into
    /// `r` signed unit-magnitude support points via greedy RKHS herding
    /// (`NoDim.lean::carath_step`), guaranteeing the uniform `L1 / sqrt(r)`
    /// approximation bound (`NoDim.norma_core`).
    #[must_use]
    pub fn compress_coreset(mut self) -> Self {
        self.coreset_points.clear();
        self.coreset_signs.clear();
        self.coreset_len = 0;
        self.l1_weight = 0.0;
        if self.step == 0 {
            return self;
        }
        let inv_lt = 1.0 / (self.config.lambda * self.step as f64);
        let l1: f64 = self.norma_residuals.iter().map(|&e| e.abs() * inv_lt).sum();
        self.l1_weight = l1;
        let r = self.config.coreset_size;
        if l1 <= 0.0 || r == 0 {
            return self;
        }
        self.coreset_points.reserve(r * self.dim);
        self.coreset_signs.reserve(r);

        let (signs, mu_dot, active) = self.herding_atoms(inv_lt, l1);
        if active.is_empty() {
            return self;
        }

        let mut sum_dot = alloc::vec![0.0f64; active.len()];
        for t in 0..r {
            let best_pos = Self::best_atom(&active, &mu_dot, &sum_dot, (t + 1) as f64);
            let j_star = active[best_pos];
            let s_star = signs[j_star];
            let p_star = &self.norma_points[j_star * self.dim..(j_star + 1) * self.dim];
            self.coreset_points.extend_from_slice(p_star);
            self.coreset_signs.push(s_star);
            for (pos, &j) in active.iter().enumerate() {
                let pj = &self.norma_points[j * self.dim..(j + 1) * self.dim];
                sum_dot[pos] += signs[j] * s_star * rbf_kernel(pj, p_star, self.config.lengthscale);
            }
        }
        self.coreset_len = r;
        self
    }

    /// Evaluates the dead-zone RKHS Kaczmarz predictor `f_hat(q)`.
    pub fn predict_kaczmarz(&self, q: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (i, &w) in self.kacz_weights.iter().enumerate() {
            let start = i * self.dim;
            let pt = &self.kacz_points[start..start + self.dim];
            sum += w * rbf_kernel(pt, q, self.config.lengthscale);
        }
        sum
    }

    /// Dead-zone RKHS Kaczmarz update (`SecantOnline.kacz_noisy`).
    ///
    /// Returns the updated coreset and the soft-thresholded step from the
    /// Lean-generated `kacz` kernel (`TensorIr.kaczKernel`, proved by
    /// `kacz_sound`). Updates the representation and shrinks `R_t^2` by
    /// `s^2` only when `s != 0`.
    #[must_use]
    pub fn update_kaczmarz(mut self, x: &[f64], y: f64) -> Result<(Self, f64), &'static str> {
        if x.len() != self.dim || !y.is_finite() || x.iter().any(|v| !v.is_finite()) {
            return Err("invalid observation for dead-zone Kaczmarz update");
        }
        self.anchor_points.extend_from_slice(x);
        self.anchor_values.push(y);

        // Generated kacz step (n=1, unit diag): step = dead-zone(y-pred, eta).
        // Radius stays f64 from the same s (certificate precision); the
        // kernel f32 next_rad output is not used for state.
        let pred = self.predict_kaczmarz(x);
        let mut step = [0.0f32; 1];
        let mut rad = [0.0f32; 1];
        let mut buf = [0.0f32; 13];
        super::lean_kernels::kacz(
            1,
            &[y as f32],
            &[pred as f32],
            &[self.config.noise_eta as f32],
            &[1.0],
            &[self.radius_sq as f32],
            &mut step,
            &mut rad,
            &mut buf,
        );
        let s = f64::from(step[0]);
        if s != 0.0 {
            self.kacz_points.extend_from_slice(x);
            self.kacz_weights.push(s);
            self.radius_sq = (self.radius_sq - s * s).max(0.0);
            self.kacz_updates += 1;
        }
        Ok((self, s))
    }

    /// Combined online observation update for both `normaIter` coreset and
    /// dead-zone RKHS Kaczmarz.
    #[must_use]
    pub fn observe(self, x: &[f64], y: f64) -> Result<(Self, (f64, f64)), &'static str> {
        let (next, norma_res) = self.update_norma(x, y)?;
        let (next, kacz_step) = next.update_kaczmarz(x, y)?;
        Ok((next, (norma_res, kacz_step)))
    }

    /// Noise-robust multi-anchor tilted RKHS cone certificate
    /// (`SecantOnline.cone_cert`) at query `q`: intersects `y_j + f_hat(q) -
    /// f_hat(x_j) ± (R_t d_k(q, x_j) + eta)` across all stored anchors.
    pub fn cone_bounds(&self, q: &[f64]) -> ConeBound {
        let f_q = self.predict_kaczmarz(q);
        let r_t = self.kacz_radius();
        let eta = self.config.noise_eta;
        if self.anchor_values.is_empty() {
            return ConeBound {
                center: f_q,
                radius: r_t + eta,
                lower: f_q - (r_t + eta),
                upper: f_q + (r_t + eta),
            };
        }
        let mut best_lower = f64::NEG_INFINITY;
        let mut best_upper = f64::INFINITY;
        for (j, &y_j) in self.anchor_values.iter().enumerate() {
            let start = j * self.dim;
            let x_j = &self.anchor_points[start..start + self.dim];
            let f_xj = self.predict_kaczmarz(x_j);
            let dist = kernel_distance(x_j, q, self.config.lengthscale);
            let center_j = y_j + f_q - f_xj;
            let rad_j = r_t * dist + eta;
            let lo = center_j - rad_j;
            let hi = center_j + rad_j;
            if lo > best_lower {
                best_lower = lo;
            }
            if hi < best_upper {
                best_upper = hi;
            }
        }
        if best_lower > best_upper {
            let mid = 0.5 * (best_lower + best_upper);
            return ConeBound {
                center: mid,
                radius: 0.0,
                lower: mid,
                upper: mid,
            };
        }
        let center = 0.5 * (best_lower + best_upper);
        let radius = 0.5 * (best_upper - best_lower);
        ConeBound {
            center,
            radius,
            lower: best_lower,
            upper: best_upper,
        }
    }
}
