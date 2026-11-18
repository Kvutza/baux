//! Pure `#![no_std]` local-scale ENN multi-chart hidden-state transport
//! specification and FP64 reference semantics (`BayesOp.enn_center`,
//! `enn_align`, `enn_woodbury`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::abi::ChartArg;
use crate::semantics::neighbor::{Dissimilarity, metric_delta};

/// Maximum local-scale neighborhood order supported by the chart GPU kernel.
pub const MAX_SCALEK: usize = 16;

/// Validated specification for pure standalone `ENN-Charts` hidden-state
/// transport over BAUX's canonical [`Dissimilarity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChartSpec {
    charts: u32,
    cutoff: u32,
    metric: Dissimilarity,
    s0_sq: f32,
    c_e: f32,
    gamma: f32,
}

impl Default for ChartSpec {
    fn default() -> Self {
        Self {
            charts: 8,
            cutoff: 1024,
            metric: Dissimilarity::Hyperbolic { local_k: 8 },
            s0_sq: 0.5,
            c_e: 2.0,
            gamma: 0.25,
        }
    }
}

impl ChartSpec {
    /// Construct and validate a multi-chart ENN transport specification.
    pub fn new(
        charts: u32,
        cutoff: u32,
        metric: Dissimilarity,
        s0_sq: f32,
        c_e: f32,
        gamma: f32,
    ) -> Result<Self, String> {
        if charts == 0 || charts > 64 {
            return Err("chart count must be in 1..=64".into());
        }
        if !s0_sq.is_finite()
            || s0_sq <= 0.0
            || !c_e.is_finite()
            || c_e < 0.0
            || !gamma.is_finite()
            || gamma < 0.0
        {
            return Err("chart ENN hyperparameters must be finite and nonnegative".into());
        }
        let scale_k = metric.scale_k();
        if scale_k == 0 || scale_k > MAX_SCALEK {
            return Err("chart local scale_k must be in 1..=16".into());
        }
        Ok(Self {
            charts,
            cutoff,
            metric,
            s0_sq,
            c_e,
            gamma,
        })
    }

    #[inline(always)]
    pub const fn charts(self) -> u32 {
        self.charts
    }

    #[inline(always)]
    pub const fn cutoff(self) -> u32 {
        self.cutoff
    }

    #[inline(always)]
    pub const fn metric(self) -> Dissimilarity {
        self.metric
    }

    #[inline(always)]
    pub const fn s0_sq(self) -> f32 {
        self.s0_sq
    }

    #[inline(always)]
    pub const fn c_e(self) -> f32 {
        self.c_e
    }

    #[inline(always)]
    pub const fn gamma(self) -> f32 {
        self.gamma
    }

    #[must_use]
    pub fn with_charts(self, charts: u32) -> Result<Self, String> {
        Self::new(
            charts,
            self.cutoff,
            self.metric,
            self.s0_sq,
            self.c_e,
            self.gamma,
        )
    }

    #[must_use]
    pub const fn with_cutoff(mut self, cutoff: u32) -> Self {
        self.cutoff = cutoff;
        self
    }

    #[must_use]
    pub fn with_metric(self, metric: Dissimilarity) -> Result<Self, String> {
        Self::new(
            self.charts,
            self.cutoff,
            metric,
            self.s0_sq,
            self.c_e,
            self.gamma,
        )
    }

    #[must_use]
    pub fn with_gamma(self, gamma: f32) -> Result<Self, String> {
        Self::new(
            self.charts,
            self.cutoff,
            self.metric,
            self.s0_sq,
            self.c_e,
            gamma,
        )
    }

    /// Pack this specification into the single-source GPU ABI [`ChartArg`].
    #[inline(always)]
    #[must_use]
    pub const fn to_abi(self, rows: u32) -> ChartArg {
        ChartArg {
            rows,
            charts: self.charts,
            cutoff: self.cutoff,
            scale_k: self.metric.scale_k() as u32,
            metric: self.metric.code(),
            s0_sq: self.s0_sq,
            c_e: self.c_e,
            gamma: self.gamma,
        }
    }
}

/// Deterministic farthest-point landmark anchors seeded from the medoid of
/// `d2[rows, rows]` under `metric` and per-row radii `scales`.
#[must_use]
pub fn select_anchors(
    d2: &[f64],
    scales: &[f64],
    rows: usize,
    charts: usize,
    metric: Dissimilarity,
) -> Vec<usize> {
    let m = charts.max(1).min(rows);
    let mut best_med = 0usize;
    let mut best_sum = f64::INFINITY;
    for i in 0..rows {
        let sum: f64 = d2[i * rows..(i + 1) * rows].iter().sum();
        if sum < best_sum {
            best_sum = sum;
            best_med = i;
        }
    }
    let mut anchors = Vec::with_capacity(m);
    anchors.push(best_med);
    let mut min_d = vec![f64::INFINITY; rows];
    for _ in 1..m {
        let last = anchors[anchors.len() - 1];
        let s_last = scales[last];
        let mut far_i = 0usize;
        let mut far_d = -1.0f64;
        for i in 0..rows {
            let dm = metric_delta(metric, d2[i * rows + last], scales[i], s_last);
            if dm < min_d[i] {
                min_d[i] = dm;
            }
            if min_d[i] > far_d {
                far_d = min_d[i];
                far_i = i;
            }
        }
        anchors.push(far_i);
    }
    anchors
}

/// Per-chart finite-`K` ENN weights normalized to sum to `1.0` per chart,
/// paired with untruncated raw anchor precisions `[M, T]`.
#[must_use]
pub fn chart_weights(
    d2: &[f64],
    scales: &[f64],
    anchors: &[usize],
    rows: usize,
    spec: ChartSpec,
) -> (Vec<f64>, Vec<f64>) {
    let m = anchors.len();
    let k_cut = (spec.cutoff as usize).min(rows);
    let s0 = f64::from(spec.s0_sq);
    let ce = f64::from(spec.c_e);
    let mut raw_w = vec![0.0f64; m * rows];
    let mut fit_w = vec![0.0f64; m * rows];
    for (a, &anc) in anchors.iter().enumerate() {
        let sa = scales[anc];
        let mut dms: Vec<(f64, usize)> = (0..rows)
            .map(|s| {
                let dm = metric_delta(spec.metric, d2[anc * rows + s], sa, scales[s]).max(0.0);
                raw_w[a * rows + s] = 1.0 / (s0 + ce * dm).max(1.0e-12);
                (dm, s)
            })
            .collect();
        if k_cut > 0 && k_cut < rows {
            dms.select_nth_unstable_by(k_cut - 1, |x, y| x.0.total_cmp(&y.0));
            dms.truncate(k_cut);
        }
        let mut sum = 0.0f64;
        for &(_, s) in &dms {
            let w = raw_w[a * rows + s];
            fit_w[a * rows + s] = w;
            sum += w;
        }
        let inv = 1.0 / sum.max(1.0e-30);
        for v in &mut fit_w[a * rows..(a + 1) * rows] {
            *v *= inv;
        }
    }
    (raw_w, fit_w)
}

/// Epistemic-damped chart blending coefficients `[M, T]` matching the GPU
/// `enn_epi_stats` + `enn_blend_delta` pass.
#[must_use]
pub fn epi_blend(raw_w: &[f64], m: usize, rows: usize, gamma: f64) -> (Vec<f64>, Vec<f64>) {
    let mut epi = vec![0.0f64; rows];
    let mut sum_e = 0.0f64;
    for t in 0..rows {
        let mut ws = 0.0f64;
        for a in 0..m {
            ws += raw_w[a * rows + t];
        }
        let ev = 1.0 / ws.max(1.0e-30);
        epi[t] = ev;
        sum_e += ev;
    }
    let mean_e = (sum_e / (rows.max(1) as f64)).max(1.0e-12);
    let mut blend = vec![0.0f64; m * rows];
    for t in 0..rows {
        let damp = 1.0 / (1.0 + gamma * (epi[t] / mean_e));
        let base = damp * epi[t];
        for a in 0..m {
            blend[a * rows + t] = raw_w[a * rows + t] * base;
        }
    }
    (epi, blend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_invariants() {
        let spec = ChartSpec::default();
        assert_eq!(spec.charts(), 8);
        assert_eq!(spec.cutoff(), 1024);
        assert!(ChartSpec::new(0, 16, Dissimilarity::Euclidean, 0.5, 2.0, 0.25).is_err());
        assert!(
            ChartSpec::new(
                4,
                16,
                Dissimilarity::Hyperbolic { local_k: 0 },
                0.5,
                2.0,
                0.25
            )
            .is_err()
        );
        let abi = spec.to_abi(64);
        assert_eq!(abi.rows, 64);
        assert_eq!(abi.charts, 8);
        assert_eq!(abi.metric, crate::semantics::abi::METRIC_HYPERBOLIC);
    }

    #[test]
    fn chart_norm() {
        let rows = 8usize;
        let pts = [0.0f64, 0.1, 0.2, 0.3, 4.0, 4.1, 4.2, 4.3];
        let mut d2 = vec![0.0f64; rows * rows];
        for i in 0..rows {
            for j in 0..rows {
                let d = pts[i] - pts[j];
                d2[i * rows + j] = d * d;
            }
        }
        let scales = vec![0.2f64; rows];
        let spec = ChartSpec::default().with_charts(2).unwrap().with_cutoff(4);
        let anc = select_anchors(&d2, &scales, rows, 2, spec.metric());
        assert_eq!(anc.len(), 2);
        assert_ne!(anc[0], anc[1]);
        let (raw, fit) = chart_weights(&d2, &scales, &anc, rows, spec);
        for a in 0..2 {
            let sum: f64 = fit[a * rows..(a + 1) * rows].iter().sum();
            assert!((sum - 1.0).abs() < 1.0e-12);
        }
        let (epi, blend) = epi_blend(&raw, 2, rows, 0.25);
        assert!(epi.iter().all(|&v| v > 0.0 && v.is_finite()));
        for t in 0..rows {
            let s: f64 = (0..2).map(|a| blend[a * rows + t]).sum();
            assert!(s > 0.0 && s <= 1.0 + 1.0e-12);
        }
    }
}
