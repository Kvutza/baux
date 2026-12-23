//! Shared host/device ABI for native Muon, Variance-Adaptive Muon, and AdamW
//! updates.
//!
//! Imported as a crate dependency by both host and device implementations.
//! References:
//! - Keller Jordan et al., "Muon: An optimizer for hidden layers in neural networks"
//!   (2024, https://github.com/KellerJordan/Muon).
//! - Noah Amsel, David Persson, Christopher Musco, and Robert M. Gower, "The
//!   Polar Express: Optimal Matrix Sign Methods and Their Application to the
//!   Muon Algorithm", arXiv:2505.16932 (2025).
//! - Ilya Loshchilov and Frank Hutter, "Decoupled Weight Decay Regularization",
//!   ICLR 2019 (arXiv:1711.05101).
//! - Jingru Li, Yibo Fan, and Huan Li, "Variance-Adaptive Muon:
//!   Pre-Orthogonalization Variance Modulation for Efficient Language Model
//!   Pretraining", arXiv:2601.14603 (2026).
//! - Chang-Wei Shi, Xu Wang, and Wu-Jun Li, "MeqMuon: Matrix-Equilibrating Muon
//!   for LLM Pretraining", arXiv:2609.35701 (2026).

#[path = "muon/exec.rs"]
pub mod exec;
#[path = "muon/reference.rs"]
pub mod reference;

// SAFETY: scalar repr(C) records with no ownership or references.
#[cfg(feature = "cuda")]
unsafe impl cuda_core::DeviceCopy for Shape {}
#[cfg(feature = "cuda")]
unsafe impl cuda_core::DeviceCopy for Step {}
#[cfg(feature = "cuda")]
unsafe impl cuda_core::DeviceCopy for Polynomial {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub rows: u32,
    pub cols: u32,
    pub batch: u32,
}

impl Shape {
    pub fn new(rows: u32, cols: u32, batch: u32) -> Result<Self, String> {
        let elements = u64::from(rows)
            .checked_mul(u64::from(cols))
            .and_then(|n| n.checked_mul(u64::from(batch)));
        if rows == 0
            || cols == 0
            || batch == 0
            || batch > 65535
            || elements.is_none_or(|n| n > u64::from(u32::MAX) - 8192)
        {
            return Err("optimizer matrix dimensions must be nonzero and fit u32".into());
        }
        Ok(Self { rows, cols, batch })
    }

    pub fn elements(self) -> usize {
        self.rows as usize * self.cols as usize * self.batch as usize
    }

    pub fn wide(self) -> Self {
        Self {
            rows: self.rows.min(self.cols),
            cols: self.rows.max(self.cols),
            batch: self.batch,
        }
    }

    pub fn chunks(self) -> u32 {
        (self.rows * self.cols).div_ceil(8192)
    }

    #[must_use]
    pub fn norm_groups(self) -> u32 {
        self.chunks() * self.batch
    }

    #[must_use]
    pub fn tri_tiles(self, tile: u32) -> u32 {
        let count = self.rows.div_ceil(tile);
        count * (count + 1) / 2
    }

    #[must_use]
    pub fn row_rms(self) -> usize {
        self.wide().rows as usize * self.batch as usize
    }

    #[must_use]
    pub fn col_rms(self) -> usize {
        self.wide().cols as usize * self.batch as usize
    }
}

/// Zero-RMS floor for MeqMuon row/column/vector equilibration
/// (`delta = 1e-7`, Shi et al., arXiv:2609.35701 §3.1).
pub const MEQ_FLOOR: f32 = 1.0e-7;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub rate: f32,
    pub momentum: f32,
    pub decay: f32,
    pub epsilon: f32,
    pub beta2: f32,
    pub bias1: f32,
    pub bias2: f32,
    pub scale: f32,
}

impl Default for Step {
    fn default() -> Self {
        Self {
            rate: 0.02,
            momentum: 0.95,
            decay: 0.0,
            epsilon: 1.0e-8,
            beta2: 0.95,
            bias1: 1.0,
            bias2: 1.0,
            scale: 1.0,
        }
    }
}

impl Step {
    pub fn muon() -> Self {
        Self {
            rate: 0.0015,
            ..Self::default()
        }
    }

    /// Variance-Adaptive Matrix-Equilibrated Muon (`Muon-VS` + `MeqMuon`).
    /// Uses the same base learning rate and momentum as `Step::muon()`;
    /// equilibrated updates multiply `scale` by `0.2` (unit-RMS alignment)
    /// without `sqrt(max(m, n))`.
    pub fn muon_vs() -> Self {
        Self::muon()
    }

    /// AdamW settings used by the PISA from-scratch runs. Muon is reserved
    /// for matrix projections; embeddings, norms, biases, and controls retain
    /// the paper's smaller AdamW step.
    pub fn adamw() -> Self {
        Self {
            rate: 3.0e-4,
            momentum: 0.9,
            decay: 0.1,
            epsilon: 1.0e-8,
            beta2: 0.95,
            bias1: 1.0,
            bias2: 1.0,
            scale: 1.0,
        }
    }

    pub fn validate(self) -> Result<(), String> {
        if [self.rate, self.decay, self.scale]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || !self.momentum.is_finite()
            || !(0.0..1.0).contains(&self.momentum)
            || !self.beta2.is_finite()
            || !(0.0..1.0).contains(&self.beta2)
            || [self.bias1, self.bias2]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
            || self.rate * self.decay > 1.0
        {
            return Err("invalid optimizer step".into());
        }
        Ok(())
    }

    #[must_use]
    pub fn muon_scaled(mut self, shape: Shape) -> Self {
        self.scale *= 0.2 * (shape.rows.max(shape.cols) as f32).sqrt();
        self
    }

    /// MeqMuon RMS alignment (`rho = 0.2`, arXiv:2609.35701 Eq. 11). Row,
    /// column, and vector RMS equilibration already produce unit-RMS updates
    /// independent of matrix shape, so `sqrt(max(rows, cols))` is omitted.
    #[must_use]
    pub fn equilibrated(mut self) -> Self {
        self.scale *= 0.2;
        self
    }

    /// Bias correction `1 - beta^t` for `Muon-VS` centered online variance
    /// tracking (`arXiv:2601.14603` Alg. 1). Requires `updates >= 1` and
    /// strictly positive EMA rate `0 < momentum < 1`.
    pub fn variance_step(mut self, updates: u32) -> Result<Self, String> {
        if updates == 0 {
            return Err("Muon-VS update count starts at one".into());
        }
        if !self.momentum.is_finite() || !(0.0 < self.momentum && self.momentum < 1.0) {
            return Err("Muon-VS requires momentum strictly in (0, 1)".into());
        }
        self.bias1 = bias_corr(self.momentum, updates);
        self.validate()?;
        Ok(self)
    }

    /// AdamW bias correction uses the actual number of updates to this tensor.
    /// The caller supplies the learning-rate schedule; no hidden schedule
    /// exists. Computed in `f64` via `-expm1(t * ln(beta))` to prevent `f32`
    /// rounding and `u32 -> f32` truncation drift at large update counts.
    pub fn adam(mut self, updates: u32) -> Result<Self, String> {
        if updates == 0 {
            return Err("AdamW update count starts at one".into());
        }
        if !self.momentum.is_finite()
            || !(0.0..1.0).contains(&self.momentum)
            || !self.beta2.is_finite()
            || !(0.0..1.0).contains(&self.beta2)
        {
            return Err("invalid optimizer step".into());
        }
        self.bias1 = bias_corr(self.momentum, updates);
        self.bias2 = bias_corr(self.beta2, updates);
        self.validate()?;
        Ok(self)
    }
}

fn bias_corr(beta: f32, updates: u32) -> f32 {
    if beta == 0.0 {
        return 1.0;
    }
    let b = f64::from(beta);
    let val = if updates == 1 {
        1.0 - b
    } else {
        -(f64::from(updates) * b.ln()).exp_m1()
    };
    val as f32
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Polynomial {
    pub a: f32,
    pub b: f32,
    pub c: f32,
}

/// Stationary quintic Newton--Schulz polynomial (Keller Jordan et al., 2024).
/// Maps `[0, 1]` into `[0, 1.21]` at every single iteration, making `1..=4`
/// step truncations spectrally bounded without requiring the full 5-step
/// Polar Express schedule.
pub const MUON_NS: Polynomial = Polynomial {
    a: 3.4445,
    b: -4.7750,
    c: 2.0315,
};

/// Polar Express, Algorithm 1, Amsel et al., arXiv:2505.16932v2.
/// Apply the paper's coefficient safety factor and initial 1.01 Frobenius
/// margin. This is the five-step Muon variant, not modded-nanoGPT's tuned ANVIL
/// variant.
pub const POLAR: [Polynomial; 5] = [
    Polynomial {
        a: 8.28721201814563_f64 as f32 / 1.01,
        b: -23.595886519098837_f64 as f32 / (1.01 * 1.01 * 1.01),
        c: 17.300387312530933_f64 as f32 / (1.01 * 1.01 * 1.01 * 1.01 * 1.01),
    },
    Polynomial {
        a: 4.107059111542203_f64 as f32 / 1.01,
        b: -2.9478499167379106_f64 as f32 / (1.01 * 1.01 * 1.01),
        c: 0.5448431082926601_f64 as f32 / (1.01 * 1.01 * 1.01 * 1.01 * 1.01),
    },
    Polynomial {
        a: 3.9486908534822946_f64 as f32 / 1.01,
        b: -2.908902115962949_f64 as f32 / (1.01 * 1.01 * 1.01),
        c: 0.5518191394370137_f64 as f32 / (1.01 * 1.01 * 1.01 * 1.01 * 1.01),
    },
    Polynomial {
        a: 3.3184196573706015_f64 as f32 / 1.01,
        b: -2.488488024314874_f64 as f32 / (1.01 * 1.01 * 1.01),
        c: 0.51004894012372_f64 as f32 / (1.01 * 1.01 * 1.01 * 1.01 * 1.01),
    },
    Polynomial {
        a: 2.300652019954817_f64 as f32 / 1.01,
        b: -1.6689039845747493_f64 as f32 / (1.01 * 1.01 * 1.01),
        c: 0.4188073119525673_f64 as f32 / (1.01 * 1.01 * 1.01 * 1.01 * 1.01),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adam_bias() {
        let base = Step::adamw();
        assert!(base.adam(0).is_err());
        let s1 = base.adam(1).unwrap();
        assert!((f64::from(s1.bias1) - (1.0 - f64::from(base.momentum))).abs() < 1e-7);
        assert!((f64::from(s1.bias2) - (1.0 - f64::from(base.beta2))).abs() < 1e-7);

        // Large step counts beyond 2^24 where u32 -> f32 loses low bits.
        let slow = Step {
            momentum: 0.9999999_f32,
            beta2: 0.9999999_f32,
            ..base
        };
        let t = 20_000_003_u32;
        let expected = -(f64::from(t) * f64::from(slow.momentum).ln()).exp_m1() as f32;
        let got = slow.adam(t).unwrap();
        assert!((got.bias1 - expected).abs() <= 1e-6);
        assert!((got.bias2 - expected).abs() <= 1e-6);

        let zero_beta = Step {
            momentum: 0.0,
            beta2: 0.0,
            ..base
        }
        .adam(7)
        .unwrap();
        assert_eq!(zero_beta.bias1, 1.0);
        assert_eq!(zero_beta.bias2, 1.0);

        let max_t = base.adam(u32::MAX).unwrap();
        assert_eq!(max_t.bias1, 1.0);
        assert_eq!(max_t.bias2, 1.0);
    }

    #[test]
    fn shape_plan() {
        let tall = Shape::new(512, 64, 5).unwrap();
        assert_eq!(tall.chunks(), 4);
        assert_eq!(tall.norm_groups(), 20);
        let wide = tall.wide();
        assert_eq!((wide.rows, wide.cols, wide.batch), (64, 512, 5));
        assert_eq!(wide.tri_tiles(64), 1);
        assert_eq!(wide.tri_tiles(32), 3);

        let sq = Shape::new(512, 512, 65).unwrap();
        assert_eq!(sq.tri_tiles(64), 36);
        let scaled = Step::muon().muon_scaled(sq);
        let expected = 0.2 * (512.0_f32).sqrt();
        assert!((scaled.scale - expected).abs() < 1e-6);

        assert_eq!(sq.row_rms(), 512 * 65);
        assert_eq!(sq.col_rms(), 512 * 65);
        assert_eq!(tall.row_rms(), 64 * 5);
        assert_eq!(tall.col_rms(), 512 * 5);
    }

    #[test]
    fn variance_bias() {
        let base = Step::muon_vs();
        assert!(base.variance_step(0).is_err());
        assert!(
            Step {
                momentum: 0.0,
                ..base
            }
            .variance_step(1)
            .is_err()
        );
        let s1 = base.variance_step(1).unwrap();
        assert!((f64::from(s1.bias1) - (1.0 - f64::from(base.momentum))).abs() < 1e-7);
        let eq = s1.equilibrated();
        assert!((eq.scale - 0.2).abs() < 1e-7);

        let slow = Step {
            momentum: 0.9999999_f32,
            ..base
        };
        let t = 20_000_003_u32;
        let expected = -(f64::from(t) * f64::from(slow.momentum).ln()).exp_m1() as f32;
        let got = slow.variance_step(t).unwrap();
        assert!((got.bias1 - expected).abs() <= 1e-6);
    }
}
