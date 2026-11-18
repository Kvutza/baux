//! Pure `#![no_std]` FBIP `[Cat 5]` global Kriging coordinator (`BoepCoord`)
//! driving `[Cat 4]` BO-EP hyperparameters on held-out validation NLL.
//!
//! Operates directly in normalized `[0, 1]^5` hyperparameter space over
//! `BoepConfig` (`lr`, `lr_embed`, `ridge`, `forgetting`, `decay`) using
//! `[Cat 3]` Local Ordinary Kriging (`LocalKrig`, `KrigKernel::Matern52`,
//! closed-form Dubrule 1983 LOO via `tune_local`), `StepGuard`-style
//! non-finite penalty capping, and `Q = 64` local-trust-region + full-space
//! R-sequence/SplitMix64 LCB acquisition.

use alloc::vec::Vec;

use super::super::key::Key;
use super::super::optimizer::krig::{KrigKernel, KrigPred, LocalKrig, MAX_K, sq_dist, tune_local};
use super::super::real::Real;
use super::exec::StepGuard;
use super::protocol::BoepConfig;

/// Number of continuous BO-EP hyperparameters coordinated by [`BoepCoord`].
pub const COORD_DIM: usize = 5;

/// Candidate pool size evaluated per [`BoepCoord::ask`] call.
pub const POOL_SIZE: usize = 64;

const INIT_TRIALS: usize = 6;
const DEFAULT_BETA: f64 = 1.5;
const DEFAULT_RADIUS: f64 = 0.25;
const LOG_FLOOR: f64 = 1.0e-12;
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

/// Coordinate bounds for BO-EP's 5 continuous hyperparameters:
/// log-scaled `lr`, `lr_embed`, `ridge`, `decay`, and linear `forgetting`
/// (mapped to [`BoepConfig::momentum`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoordBounds {
    pub lr: (f64, f64),
    pub lr_embed: (f64, f64),
    pub ridge: (f64, f64),
    pub forgetting: (f64, f64),
    pub decay: (f64, f64),
}

impl Default for CoordBounds {
    fn default() -> Self {
        Self {
            lr: (1.0e-4, 5.0e-2),
            lr_embed: (1.0e-4, 5.0e-2),
            ridge: (1.0e-3, 5.0),
            forgetting: (0.50, 0.995),
            decay: (1.0e-6, 1.0e-1),
        }
    }
}

#[inline]
fn log_enc(val: f64, lo: f64, hi: f64) -> f64 {
    let l = lo.max(LOG_FLOOR);
    let h = hi.max(l * (1.0 + 1.0e-9));
    let c = if val.is_finite() { val.clamp(l, h) } else { l };
    let ln_l = Real::ln(l);
    let span = Real::ln(h) - ln_l;
    ((Real::ln(c) - ln_l) / span).clamp(0.0, 1.0)
}

#[inline]
fn log_dec(u: f64, lo: f64, hi: f64) -> f64 {
    let l = lo.max(LOG_FLOOR);
    let h = hi.max(l * (1.0 + 1.0e-9));
    let uc = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let ln_l = Real::ln(l);
    let span = Real::ln(h) - ln_l;
    Real::exp(ln_l + uc * span).clamp(l, h)
}

#[inline]
fn lin_enc(val: f64, lo: f64, hi: f64) -> f64 {
    let h = if hi > lo { hi } else { lo + 1.0e-9 };
    let c = if val.is_finite() {
        val.clamp(lo, h)
    } else {
        lo
    };
    ((c - lo) / (h - lo)).clamp(0.0, 1.0)
}

#[inline]
fn lin_dec(u: f64, lo: f64, hi: f64) -> f64 {
    let h = if hi > lo { hi } else { lo + 1.0e-9 };
    let uc = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    };
    (lo + uc * (h - lo)).clamp(lo, h)
}

#[inline]
fn clip_f32(val: f64, lo: f64, hi: f64) -> f32 {
    let l = lo as f32;
    let h = hi as f32;
    (val as f32).clamp(l, h)
}

impl CoordBounds {
    /// Encodes a [`BoepConfig`] into normalized `[0, 1]^5` unit coordinates.
    #[must_use]
    pub fn encode(&self, cfg: &BoepConfig) -> [f64; COORD_DIM] {
        [
            log_enc(cfg.lr as f64, self.lr.0, self.lr.1),
            log_enc(cfg.lr_embed as f64, self.lr_embed.0, self.lr_embed.1),
            log_enc(cfg.ridge as f64, self.ridge.0, self.ridge.1),
            lin_enc(cfg.momentum as f64, self.forgetting.0, self.forgetting.1),
            log_enc(cfg.decay as f64, self.decay.0, self.decay.1),
        ]
    }

    /// Decodes normalized `[0, 1]^5` unit coordinates into a [`BoepConfig`]
    /// inheriting non-coordinated fields from `base`.
    #[must_use]
    pub fn decode(&self, unit: &[f64; COORD_DIM], base: &BoepConfig) -> BoepConfig {
        let mut out = *base;
        out.lr = clip_f32(log_dec(unit[0], self.lr.0, self.lr.1), self.lr.0, self.lr.1);
        out.lr_embed = clip_f32(
            log_dec(unit[1], self.lr_embed.0, self.lr_embed.1),
            self.lr_embed.0,
            self.lr_embed.1,
        );
        out.ridge = clip_f32(
            log_dec(unit[2], self.ridge.0, self.ridge.1),
            self.ridge.0,
            self.ridge.1,
        );
        out.momentum = clip_f32(
            lin_dec(unit[3], self.forgetting.0, self.forgetting.1),
            self.forgetting.0,
            self.forgetting.1,
        );
        out.decay = clip_f32(
            log_dec(unit[4], self.decay.0, self.decay.1),
            self.decay.0,
            self.decay.1,
        );
        out
    }

    /// Checks whether all 5 coordinated knobs of `cfg` lie within `self`.
    #[must_use]
    pub fn contains(&self, cfg: &BoepConfig) -> bool {
        let in_box = |v: f32, (lo, hi): (f64, f64)| -> bool {
            v.is_finite() && v >= lo as f32 && v <= hi as f32
        };
        in_box(cfg.lr, self.lr)
            && in_box(cfg.lr_embed, self.lr_embed)
            && in_box(cfg.ridge, self.ridge)
            && in_box(cfg.momentum, self.forgetting)
            && in_box(cfg.decay, self.decay)
    }
}

/// Pure FBIP `[Cat 5]` global coordinator over `[Cat 3]` [`LocalKrig`].
#[derive(Clone, Debug)]
pub struct BoepCoord {
    bounds: CoordBounds,
    xs: Vec<[f64; COORD_DIM]>,
    configs: Vec<BoepConfig>,
    raw_y: Vec<f64>,
    best_idx: Option<usize>,
    guard: StepGuard,
    beta: f64,
    radius: f64,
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

fn rseq_point(seed: u64, idx: usize) -> [f64; COORD_DIM] {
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

#[cfg(test)]
mod tests {
    extern crate std;
    use std::println;
    use std::vec::Vec;

    use super::*;

    /// Realistic non-smooth BO-EP validation-NLL surrogate landscape:
    /// - Smooth log-LR / log-ridge valley with coupled optimum around `lr ≈
    ///   0.004`, `lr_embed ≈ 0.0025`, `ridge ≈ 0.12`, `forgetting ≈ 0.92`,
    ///   `decay ≈ 3e-4` (minimum NLL ≈ `6.45`).
    /// - Sharp non-smooth divergence cliff when `lr / sqrt(ridge)` is too high
    ///   (returns `f64::NAN` or `f64::INFINITY`).
    /// - Non-smooth piecewise kink in `forgetting` and `ridge`.
    fn boep_nll(cfg: &BoepConfig) -> f64 {
        let lr = cfg.lr as f64;
        let lre = cfg.lr_embed as f64;
        let ridge = cfg.ridge as f64;
        let forg = cfg.momentum as f64;
        let decay = (cfg.decay as f64).max(1.0e-6);

        // Sharp stability cliff: high lr + low ridge diverges.
        let ratio = lr / Real::sqrt(ridge.max(1.0e-9));
        if ratio > 0.18 {
            return f64::NAN;
        }
        if ratio > 0.14 {
            return f64::INFINITY;
        }

        let log_lr = Real::ln(lr / 0.0040);
        let log_lre = Real::ln(lre / 0.0025);
        let log_r = Real::ln(ridge / 0.12);
        let log_d = Real::ln(decay / 3.0e-4);

        // Coupled curved valley between lr and ridge + non-smooth L1 kink.
        let coupled = log_lr - 0.55 * log_r;
        let valley = 0.85 * coupled * coupled
            + 0.28 * log_r * log_r
            + 0.35 * (log_lre - 0.3 * log_lr) * (log_lre - 0.3 * log_lr)
            + 0.12 * log_d * log_d
            + 0.25 * (log_r.abs());

        // Asymmetric forgetting penalty (steeper near 1.0).
        let df = forg - 0.92;
        let forg_pen = if df > 0.0 {
            18.0 * df * df + 0.6 * df
        } else {
            4.5 * df * df
        };

        // Soft warning wall just before the cliff.
        let wall = if ratio > 0.10 {
            let excess = (ratio - 0.10) / 0.04;
            2.5 * excess * excess
        } else {
            0.0
        };

        6.45 + valley + forg_pen + wall
    }

    fn vec_med(vals: &[f64]) -> f64 {
        let mut s = vals.to_vec();
        s.sort_unstable_by(|a, b| a.total_cmp(b));
        let m = s.len() / 2;
        if s.len().is_multiple_of(2) {
            0.5 * (s[m - 1] + s[m])
        } else {
            s[m]
        }
    }

    fn vec_iqr(vals: &[f64]) -> f64 {
        let mut s = vals.to_vec();
        s.sort_unstable_by(|a, b| a.total_cmp(b));
        s[(3 * s.len()) / 4] - s[s.len() / 4]
    }

    #[test]
    fn coord_bounds() {
        let bounds = CoordBounds::default();
        let base = BoepConfig::seeded(42);
        let u = bounds.encode(&base);
        for &v in &u {
            assert!((0.0..=1.0).contains(&v), "encoded coord out of [0,1]: {v}");
        }
        let dec = bounds.decode(&u, &base);
        assert!(bounds.contains(&dec));
        assert!((dec.lr - base.lr).abs() < 1.0e-5);
        assert!((dec.lr_embed - base.lr_embed).abs() < 1.0e-5);
        assert!((dec.ridge - base.ridge).abs() < 1.0e-5);
        assert!((dec.momentum - base.momentum).abs() < 1.0e-5);

        // Out-of-bounds unit coordinates must clip cleanly to [0, 1]^5.
        let clipped = bounds.decode(&[-0.5, 1.8, f64::NAN, 2.0, -3.0], &base);
        assert!(bounds.contains(&clipped));
    }

    #[test]
    fn coord_diverged() {
        let bounds = CoordBounds::default();
        let base = BoepConfig::seeded(7);
        let mut coord = BoepCoord::new(bounds);

        // Feed pure NaN / +Inf / -Inf first: best() stays None and ask() stays
        // finite.
        coord = coord.tell(&base, f64::NAN);
        coord = coord.tell(&base, f64::INFINITY);
        coord = coord.tell(&base, f64::NEG_INFINITY);
        assert!(coord.best().is_none());
        assert_eq!(coord.guard().backoffs, 3);
        let c0 = coord.ask(11, &base);
        assert!(bounds.contains(&c0));

        // Now mix finite trials with diverged trials and confirm no NaN poisons
        // LocalKrig.
        for i in 0..10 {
            let cand = coord.ask(100 + i as u64, &base);
            assert!(bounds.contains(&cand));
            let y = if i % 3 == 0 {
                f64::NAN
            } else {
                7.0 + 0.1 * i as f64
            };
            coord = coord.tell(&cand, y);
        }
        let (_, best_y) = coord.best().expect("expected finite incumbent");
        assert!(best_y.is_finite());
        let pred = coord
            .predict(&base)
            .expect("expected finite Kriging prediction");
        assert!(pred.mean.is_finite() && pred.variance.is_finite() && pred.std.is_finite());
    }

    #[test]
    fn coord_dup() {
        let bounds = CoordBounds::default();
        let base = BoepConfig::seeded(19);
        let mut orig = BoepCoord::new(bounds);
        let mut dup = BoepCoord::new(bounds);

        let mut samples = Vec::new();
        for i in 0..10 {
            let u = rseq_point(2026, i);
            let cfg = bounds.decode(&u, &base);
            let y = 6.5 + 0.4 * (u[0] - 0.5) * (u[0] - 0.5) + 0.3 * (u[2] - 0.4) * (u[2] - 0.4);
            samples.push((cfg, y));
            orig = orig.tell(&cfg, y);
        }

        // Insert 6 exact duplicate copies of trial 0 into `dup` (total 16 <=
        // MAX_K).
        for _ in 0..6 {
            dup = dup.tell(&samples[0].0, samples[0].1);
        }
        for (cfg, y) in &samples {
            dup = dup.tell(cfg, *y);
        }

        let mut max_ratio_err = 0.0_f64;
        for q_idx in 0..8 {
            let q_u = rseq_point(9001, q_idx);
            let q_cfg = bounds.decode(&q_u, &base);
            let pa = orig.predict(&q_cfg).expect("orig pred");
            let pb = dup.predict(&q_cfg).expect("dup pred");
            assert!(pa.std > 0.0 && pb.std > 0.0);
            let ratio = pb.std / pa.std;
            max_ratio_err = max_ratio_err.max((ratio - 1.0).abs());
            assert!(
                (pa.mean - pb.mean).abs() < 1.0e-5,
                "duplicate mean drift: orig={} dup={}",
                pa.mean,
                pb.mean
            );
            assert!(
                (ratio - 1.0).abs() < 1.0e-4,
                "duplicate variance ratio drift: orig_std={} dup_std={} ratio={ratio}",
                pa.std,
                pb.std
            );
        }
        println!("coord_dup (6x copy): std_ratio=1.000±{max_ratio_err:.3e}");
    }

    #[test]
    fn coord_regret() {
        const SEEDS: [u64; 5] = [11, 22, 33, 44, 55];
        const BUDGET: usize = 36;
        const OPT_NLL: f64 = 6.45;

        let bounds = CoordBounds::default();
        let mut krig_regrets = Vec::with_capacity(SEEDS.len());
        let mut rand_regrets = Vec::with_capacity(SEEDS.len());

        for &seed in &SEEDS {
            let base = BoepConfig::seeded(seed);
            let mut coord = BoepCoord::new(bounds);
            for t in 0..BUDGET {
                let cand = coord.ask(seed.wrapping_mul(1000) + t as u64, &base);
                assert!(bounds.contains(&cand), "candidate escaped bounds at t={t}");
                let y = boep_nll(&cand);
                coord = coord.tell(&cand, y);
            }
            let (_, k_best) = coord
                .best()
                .expect("krig coordinator must find finite trial");
            krig_regrets.push((k_best - OPT_NLL).max(0.0));

            // Matched-budget uniform random search over the same CoordBounds.
            let r_key = Key::new(seed).fold(0x5241_4E44_u64);
            let mut r_best = f64::INFINITY;
            for t in 0..BUDGET {
                let tk = r_key.fold(t as u64);
                let mut u = [0.0; COORD_DIM];
                for (d, slot) in u.iter_mut().enumerate() {
                    *slot = tk.fold(d as u64).uniform();
                }
                let cand = bounds.decode(&u, &base);
                let y = boep_nll(&cand);
                if y.is_finite() && y < r_best {
                    r_best = y;
                }
            }
            rand_regrets.push((r_best - OPT_NLL).max(0.0));
        }

        let k_mean = krig_regrets.iter().sum::<f64>() / krig_regrets.len() as f64;
        let k_med = vec_med(&krig_regrets);
        let k_iqr = vec_iqr(&krig_regrets);

        let r_mean = rand_regrets.iter().sum::<f64>() / rand_regrets.len() as f64;
        let r_med = vec_med(&rand_regrets);
        let r_iqr = vec_iqr(&rand_regrets);

        println!(
            "coord_regret (5 seeds, budget={BUDGET}):\n  BoepCoord: mean={k_mean:.5}, median={k_med:.5}, IQR={k_iqr:.5}, per_seed={krig_regrets:.5?}\n  Random:    mean={r_mean:.5}, median={r_med:.5}, IQR={r_iqr:.5}, per_seed={rand_regrets:.5?}"
        );

        assert!(
            k_mean < r_mean,
            "BoepCoord mean regret ({k_mean:.5}) must beat Random ({r_mean:.5})"
        );
        assert!(
            k_med < r_med,
            "BoepCoord median regret ({k_med:.5}) must beat Random ({r_med:.5})"
        );
    }
}
