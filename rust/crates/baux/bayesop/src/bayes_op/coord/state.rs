use super::super::exec::StepGuard;
use super::super::protocol::BoepConfig;
use super::bounds::{COORD_DIM, CoordBounds};
use baux_semantics::key::Key;
use baux_semantics::optimizer::krig::{
    KrigKernel, KrigPred, LocalKrig, MAX_K, sq_dist, tune_local,
};
use baux_semantics::real::Real;

/// Candidate pool size evaluated per [`BoepCoord::ask`] call.
pub const POOL_SIZE: usize = 64;

const INIT_TRIALS: usize = 6;

const DEFAULT_BETA: f64 = 1.5;

const DEFAULT_RADIUS: f64 = 0.25;

const DUP_EPS: f64 = 1.0e-20;

/// 5D generalized golden-ratio R-sequence steps (`phi_5^{-k}`, `phi_5^6 = phi_5
/// + 1`).
const R5_ALPHA: [f64; COORD_DIM] = [
    0.881_271_461_630_829_5,
    0.776_639_389_064_663_5,
    0.684_430_133_443_235_6,
    0.603_168_731_285_886_5,
    0.531_555_389_614_492_6,
];

/// Pure FBIP `[Cat 5]` global coordinator over `[Cat 3]` [`LocalKrig`].
#[derive(Clone, Debug)]
pub struct BoepCoord {
    pub(crate) bounds: CoordBounds,
    pub(crate) xs: Vec<[f64; COORD_DIM]>,
    pub(crate) configs: Vec<BoepConfig>,
    pub(crate) raw_y: Vec<f64>,
    pub(crate) best_idx: Option<usize>,
    pub(crate) guard: StepGuard,
    pub(crate) beta: f64,
    pub(crate) radius: f64,
}

impl Default for BoepCoord {
    fn default() -> Self {
        Self::new(CoordBounds::default())
    }
}

struct LocalFit {
    model: LocalKrig,
    x_flat: [f64; MAX_K * COORD_DIM],
}

fn frac_unit(v: f64) -> f64 {
    let f = v - (v as i64 as f64);
    if f < 0.0 {
        (f + 1.0).clamp(0.0, 1.0)
    } else {
        f.clamp(0.0, 1.0)
    }
}

pub(crate) fn rseq_point(seed: u64, idx: usize) -> [f64; COORD_DIM] {
    let base_key = Key::new(seed).fold(0x5235_4551_u64);
    let step = (idx + 1) as f64;
    let mut out = [0.0; COORD_DIM];
    for (d, slot) in out.iter_mut().enumerate() {
        let shift: f64 = base_key.fold(d as u64).uniform();
        *slot = frac_unit(shift + step * R5_ALPHA[d]);
    }
    out
}

fn med_dist(xs: &[[f64; COORD_DIM]], idxs: &[usize]) -> f64 {
    let k = idxs.len();
    let mut uniq = [true; MAX_K];
    for i in 0..k {
        for p in 0..i {
            if uniq[p] && sq_dist(&xs[idxs[i]], &xs[idxs[p]]) <= DUP_EPS {
                uniq[i] = false;
                break;
            }
        }
    }
    let mut dists = [0.0; (MAX_K * (MAX_K - 1)) / 2];
    let mut count = 0usize;
    for i in 0..k {
        if !uniq[i] {
            continue;
        }
        for j in (i + 1)..k {
            if !uniq[j] {
                continue;
            }
            let d2 = sq_dist(&xs[idxs[i]], &xs[idxs[j]]);
            if d2 > DUP_EPS {
                dists[count] = d2;
                count += 1;
            }
        }
    }
    if count == 0 {
        return 0.5;
    }
    let slice = &mut dists[..count];
    slice.sort_unstable_by(|a, b| a.total_cmp(b));
    let med = Real::sqrt(slice[count / 2]);
    if med.is_finite() && med > 1.0e-6 {
        med
    } else {
        0.5
    }
}

impl BoepCoord {
    /// Creates an empty coordinator over `bounds`.
    #[must_use]
    pub fn new(bounds: CoordBounds) -> Self {
        Self {
            bounds,
            xs: Vec::new(),
            configs: Vec::new(),
            raw_y: Vec::new(),
            best_idx: None,
            guard: StepGuard::new(),
            beta: DEFAULT_BETA,
            radius: DEFAULT_RADIUS,
        }
    }

    /// Sets the LCB exploration weight `beta >= 0` (`mu - beta * sigma`).
    #[must_use]
    pub fn with_beta(mut self, beta: f64) -> Self {
        if beta.is_finite() && beta >= 0.0 {
            self.beta = beta;
        }
        self
    }

    /// Sets the local trust-region half-width `radius` in `(0, 1]`.
    #[must_use]
    pub fn with_radius(mut self, radius: f64) -> Self {
        if radius.is_finite() && radius > 0.0 {
            self.radius = radius.clamp(1.0e-3, 1.0);
        }
        self
    }

    /// Returns the number of recorded trials (finite and diverged).
    #[must_use]
    pub fn len(&self) -> usize {
        self.xs.len()
    }

    /// Returns `true` if no trials have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.xs.is_empty()
    }

    /// Returns the coordinate bounds.
    #[must_use]
    pub const fn bounds(&self) -> CoordBounds {
        self.bounds
    }

    /// Returns the internal [`StepGuard`] divergence tracker.
    #[must_use]
    pub const fn guard(&self) -> StepGuard {
        self.guard
    }

    /// Pure FBIP observation update: consumes `self`, records `(cfg, val_nll)`,
    /// updates [`StepGuard`] and incumbent, and returns the updated
    /// coordinator. Non-finite or diverged `val_nll` values are safely
    /// quarantined via a finite penalty cap during surrogate fitting and never
    /// become incumbent.
    #[must_use]
    pub fn tell(mut self, cfg: &BoepConfig, val_nll: f64) -> Self {
        let unit = self.bounds.encode(cfg);
        self.xs.push(unit);
        self.configs.push(*cfg);
        self.raw_y.push(val_nll);
        let (next_guard, _scale) = self.guard.observe(val_nll);
        self.guard = next_guard;
        if val_nll.is_finite() {
            let idx = self.raw_y.len() - 1;
            let better = match self.best_idx {
                Some(b) => val_nll < self.raw_y[b],
                None => true,
            };
            if better {
                self.best_idx = Some(idx);
            }
        }
        self
    }

    /// Returns the lowest finite `(BoepConfig, val_nll)` observed so far.
    #[must_use]
    pub fn best(&self) -> Option<(&BoepConfig, f64)> {
        self.best_idx.map(|i| (&self.configs[i], self.raw_y[i]))
    }

    /// Evaluates the local Kriging posterior `(mean, variance, std)` at `cfg`.
    #[must_use]
    pub fn predict(&self, cfg: &BoepConfig) -> Option<KrigPred> {
        let b_idx = self.best_idx?;
        let center = self.xs[b_idx];
        let fit = self.fit_local(&center)?;
        let q = self.bounds.encode(cfg);
        Some(fit.model.predict_point(&fit.x_flat, COORD_DIM, &q))
    }

    /// Proposes the next [`BoepConfig`] by fitting `LocalKrig` (`Matern52`,
    /// Dubrule LOO via `tune_local`) over the `k <= 32` nearest observations
    /// around the incumbent and minimizing LCB (`mu - beta * sigma`) across a
    /// `Q = 64` local trust-region + full-space candidate pool, clipped to
    /// `[0, 1]^5`.
    #[must_use]
    pub fn ask(&self, seed: u64, base: &BoepConfig) -> BoepConfig {
        let n = self.xs.len();
        let Some(b_idx) = self.best_idx else {
            let u = rseq_point(seed, n);
            return self.bounds.decode(&u, base);
        };
        if n < INIT_TRIALS {
            let u = rseq_point(seed, n);
            return self.bounds.decode(&u, base);
        }

        let center = self.xs[b_idx];
        let Some(fit) = self.fit_local(&center) else {
            let u = rseq_point(seed, n);
            return self.bounds.decode(&u, base);
        };

        let cands = self.pool_cands(&center, seed);
        let mut best_u = cands[0];
        let mut best_lcb = f64::INFINITY;
        let mut found_fresh = false;

        for cand in &cands {
            let pred = fit.model.predict_point(&fit.x_flat, COORD_DIM, cand);
            let lcb = pred.mean - self.beta * pred.std;
            if !lcb.is_finite() {
                continue;
            }
            let fresh = self.xs.iter().all(|x| sq_dist(x, cand) > 1.0e-10);
            if fresh && (!found_fresh || lcb < best_lcb) {
                found_fresh = true;
                best_lcb = lcb;
                best_u = *cand;
            } else if !found_fresh && lcb < best_lcb {
                best_lcb = lcb;
                best_u = *cand;
            }
        }

        for slot in &mut best_u {
            *slot = slot.clamp(0.0, 1.0);
        }
        self.bounds.decode(&best_u, base)
    }

    fn pen_cap(&self) -> Option<f64> {
        let mut min_y = f64::INFINITY;
        for &y in &self.raw_y {
            if y.is_finite() && y < min_y {
                min_y = y;
            }
        }
        if !min_y.is_finite() {
            return None;
        }
        let mut max_ok = min_y;
        for &y in &self.raw_y {
            if y.is_finite() && y <= min_y + 50.0 && y > max_ok {
                max_ok = y;
            }
        }
        let spread = (max_ok - min_y).max(1.0);
        Some(max_ok + 0.5 * spread)
    }

    fn capped_y(&self, idx: usize, cap: f64) -> f64 {
        let y = self.raw_y[idx];
        if y.is_finite() && y <= cap { y } else { cap }
    }

    fn nearest_k(&self, center: &[f64; COORD_DIM], cap: f64) -> ([usize; MAX_K], usize) {
        let n = self.xs.len();
        let mut pairs: Vec<(usize, f64)> =
            (0..n).map(|i| (i, sq_dist(&self.xs[i], center))).collect();
        pairs.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut out = [0usize; MAX_K];
        let mut k = 0usize;
        for &(idx, _) in &pairs {
            if k >= MAX_K {
                break;
            }
            let yi = self.capped_y(idx, cap);
            let mut is_dup = false;
            for &prev in &out[..k] {
                if sq_dist(&self.xs[idx], &self.xs[prev]) <= DUP_EPS
                    && (yi - self.capped_y(prev, cap)).abs() <= 1.0e-12
                {
                    is_dup = true;
                    break;
                }
            }
            if !is_dup {
                out[k] = idx;
                k += 1;
            }
        }
        (out, k)
    }

    fn fit_local(&self, center: &[f64; COORD_DIM]) -> Option<LocalFit> {
        let cap = self.pen_cap()?;
        let (idxs, k) = self.nearest_k(center, cap);
        if k == 0 {
            return None;
        }
        let mut x_flat = [0.0; MAX_K * COORD_DIM];
        let mut dist_sq = [0.0; MAX_K * MAX_K];
        let mut y_loc = [0.0; MAX_K];

        for i in 0..k {
            let xi = &self.xs[idxs[i]];
            let dst = &mut x_flat[i * COORD_DIM..(i + 1) * COORD_DIM];
            dst.copy_from_slice(xi);
            y_loc[i] = self.capped_y(idxs[i], cap);
            for j in (i + 1)..k {
                let d2 = sq_dist(xi, &self.xs[idxs[j]]);
                dist_sq[i * k + j] = d2;
                dist_sq[j * k + i] = d2;
            }
        }

        let base_ell = med_dist(&self.xs, &idxs[..k]);
        let model = if k >= 3 {
            tune_local(
                &dist_sq[..k * k],
                &y_loc[..k],
                k,
                KrigKernel::Matern52,
                base_ell,
                1.0e-8,
            )
            .ok()?
        } else {
            LocalKrig::fit_dist(
                &dist_sq[..k * k],
                &y_loc[..k],
                k,
                KrigKernel::Matern52,
                base_ell,
                1.0e-8,
            )
            .ok()?
        };

        Some(LocalFit { model, x_flat })
    }

    fn pool_cands(&self, center: &[f64; COORD_DIM], seed: u64) -> [[f64; COORD_DIM]; POOL_SIZE] {
        let mut out = [[0.0; COORD_DIM]; POOL_SIZE];
        let step_key = Key::new(seed).fold(self.xs.len() as u64);
        let guard_scale = (self.guard.scale as f64).clamp(0.25, 1.0);
        let rad = self.radius * guard_scale;

        // First half: local trust-region candidates around the incumbent.
        for (q, slot) in out.iter_mut().take(POOL_SIZE / 2).enumerate() {
            let ck = step_key.fold(q as u64);
            let scale = if q < POOL_SIZE / 4 { 0.5 * rad } else { rad };
            let sparse = q < POOL_SIZE / 8;
            let focus = ck.fold(99).bounded_idx(COORD_DIM);
            for d in 0..COORD_DIM {
                let dk = ck.fold(d as u64);
                let active = !sparse || d == focus || (dk.seed() & 3) == 0;
                if active {
                    let z: f64 = dk.normal();
                    let delta = (z * 0.5 * scale).clamp(-scale, scale);
                    slot[d] = (center[d] + delta).clamp(0.0, 1.0);
                } else {
                    slot[d] = center[d].clamp(0.0, 1.0);
                }
            }
        }

        // Second half: full-space R-sequence + SplitMix64 global candidates.
        let global_seed = step_key.fold(0x474C_4F42_u64).seed();
        for (j, slot) in out.iter_mut().skip(POOL_SIZE / 2).enumerate() {
            *slot = rseq_point(global_seed, self.xs.len() * (POOL_SIZE / 2) + j);
        }
        out
    }
}
