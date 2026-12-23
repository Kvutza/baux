//! Orthogonal 4-stage matrix optimizer algebra (`Mom`, `Metric`, `Spectral`,
//! `Post`) separating gradient smoothing, preconditioning, the 4 genuinely
//! distinct spectral families, and post-conditioning/step controls.

use alloc::string::String;

use crate::exec::DUAL_RIDGE;

fn check_beta(name: &str, beta: f32) -> Result<(), String> {
    if !beta.is_finite() || !(0.0..1.0).contains(&beta) {
        return Err(alloc::format!(
            "{name} must be finite and in [0, 1), got {beta}"
        ));
    }
    Ok(())
}

fn check_ridge(name: &str, ridge: f32) -> Result<(), String> {
    if !ridge.is_finite() || ridge <= 0.0 {
        return Err(alloc::format!("{name} must be finite and > 0, got {ridge}"));
    }
    Ok(())
}

fn check_nonneg(name: &str, val: f32) -> Result<(), String> {
    if !val.is_finite() || val < 0.0 {
        return Err(alloc::format!("{name} must be finite and >= 0, got {val}"));
    }
    Ok(())
}

fn check_rank(rank: u32, allow_zero: bool) -> Result<(), String> {
    if rank > 32 || (!allow_zero && rank == 0) {
        return Err(alloc::format!("spike rank out of range: {rank}"));
    }
    Ok(())
}

fn check_width(width: u32, allow_zero: bool) -> Result<(), String> {
    if (width == 0 && !allow_zero) || (width != 0 && !(4..=32).contains(&width)) {
        return Err(alloc::format!("strip width out of range: {width}"));
    }
    Ok(())
}

/// Stage 1: orthogonal gradient momentum / smoothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mom {
    /// Gated Nesterov EMA (`gated_mom`).
    Ema { beta: f32 },
    /// Secant-extrapolated momentum (`rel_mom`, requires `prev_cross`).
    Secant { beta: f32, alpha: f32 },
    /// MONA Nesterov gradient smoothing (`mona_ssa` + `gated_mom`).
    Mona { beta: f32, smooth: f32 },
}

impl Default for Mom {
    fn default() -> Self {
        Self::Ema { beta: 0.9 }
    }
}

impl Mom {
    #[must_use]
    pub const fn ema(beta: f32) -> Self {
        Self::Ema { beta }
    }

    #[must_use]
    pub const fn secant(beta: f32, alpha: f32) -> Self {
        Self::Secant { beta, alpha }
    }

    #[must_use]
    pub const fn mona(beta: f32, smooth: f32) -> Self {
        Self::Mona { beta, smooth }
    }

    #[must_use]
    pub const fn beta(self) -> f32 {
        match self {
            Self::Ema { beta } | Self::Secant { beta, .. } | Self::Mona { beta, .. } => beta,
        }
    }

    #[must_use]
    pub const fn with_beta(self, beta: f32) -> Self {
        match self {
            Self::Ema { .. } => Self::Ema { beta },
            Self::Secant { alpha, .. } => Self::Secant { beta, alpha },
            Self::Mona { smooth, .. } => Self::Mona { beta, smooth },
        }
    }

    #[must_use]
    pub const fn mona_smooth(self) -> Option<f32> {
        match self {
            Self::Mona { smooth, .. } => Some(smooth),
            Self::Ema { .. } | Self::Secant { .. } => None,
        }
    }

    #[must_use]
    pub const fn secant_alpha(self) -> Option<f32> {
        match self {
            Self::Secant { alpha, .. } => Some(alpha),
            Self::Ema { .. } | Self::Mona { .. } => None,
        }
    }

    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Ema { .. } => "momentum",
            Self::Secant { .. } => "secant",
            Self::Mona { .. } => "mona",
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        match self {
            Self::Ema { beta } => check_beta("momentum beta", beta)?,
            Self::Secant { beta, alpha } => {
                check_beta("secant beta", beta)?;
                check_nonneg("secant alpha", alpha)?;
            }
            Self::Mona { beta, smooth } => {
                check_beta("mona beta", beta)?;
                check_beta("mona smooth", smooth)?;
            }
        }
        Ok(self)
    }
}

/// Stage 2: orthogonal metric / preconditioner sandwich wrapping Stage 3.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Metric {
    /// No preconditioning (`M -> S(M)`).
    #[default]
    Identity,
    /// Bi-diagonal row+col variance equilibration sandwich (`MND -> S -> MND`).
    Bidiag { beta: f32 },
    /// Left-only activation `SpikeWhitener` from `x` (trunk-only).
    Left { rank: u32, beta: f32, ridge: f32 },
    /// Two-sided activation `SpikeWhitener` from `(x, dy)` (trunk-only).
    Kron { rank: u32, beta: f32, ridge: f32 },
    /// Damped inverse-RMS bilateral diagonal gauge (`GaugePolar.lean`).
    Gauge,
}

impl Metric {
    #[must_use]
    pub const fn bidiag(beta: f32) -> Self {
        Self::Bidiag { beta }
    }

    #[must_use]
    pub const fn left(rank: u32, beta: f32, ridge: f32) -> Self {
        Self::Left { rank, beta, ridge }
    }

    #[must_use]
    pub const fn kron(rank: u32, beta: f32, ridge: f32) -> Self {
        Self::Kron { rank, beta, ridge }
    }

    /// True iff this metric requires per-matrix activations `(x, dy)` and
    /// therefore cannot run natively on batched MoE expert stacks.
    #[must_use]
    pub const fn needs_acts(self) -> bool {
        matches!(self, Self::Left { .. } | Self::Kron { .. })
    }

    #[must_use]
    pub const fn curv_beta(self) -> f32 {
        match self {
            Self::Bidiag { beta } | Self::Left { beta, .. } | Self::Kron { beta, .. } => beta,
            Self::Identity | Self::Gauge => 0.9,
        }
    }

    #[must_use]
    pub const fn ridge(self) -> f32 {
        match self {
            Self::Left { ridge, .. } | Self::Kron { ridge, .. } => ridge,
            Self::Identity | Self::Bidiag { .. } | Self::Gauge => DUAL_RIDGE,
        }
    }

    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Bidiag { .. } => "rms_equil",
            Self::Left { .. } => "nystrom_left",
            Self::Kron { .. } => "nystrom_both",
            Self::Gauge => "diag_equil",
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        match self {
            Self::Identity | Self::Gauge => {}
            Self::Bidiag { beta } => check_beta("bidiag beta", beta)?,
            Self::Left { rank, beta, ridge } => {
                check_rank(rank, true)?;
                check_beta("left_whiten beta", beta)?;
                check_ridge("left_whiten ridge", ridge)?;
            }
            Self::Kron { rank, beta, ridge } => {
                check_rank(rank, false)?;
                check_beta("kron_whiten beta", beta)?;
                check_ridge("kron_whiten ridge", ridge)?;
            }
        }
        Ok(self)
    }
}

/// Scalar bulk estimator for Family 3 (`Spectral::Spiked`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BulkKind {
    /// Random-matrix floor bulk (`rmt_polar`).
    #[default]
    Floor,
    /// Free-probability harmonic cut bulk (`rel_faml`).
    Cut,
}

/// Stage 3: the 4 genuinely distinct matrix spectral families.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spectral {
    /// Family 1a — `O(mn)` fused column-precision Polya--Gamma diagonal
    /// scaling.
    ColGamma { ridge: f32, beta: f32 },
    /// Family 1b — `O(mn)` 3-step matrix-free spectral norm (`emit_snorm`).
    SpecNorm,
    /// Family 2 — `O(m^2 n)` dense cubic Polar Express (`msign(M)`).
    Polar { steps: u32 },
    /// Family 3 — `O(kmn)` low-rank spike basis + flat scalar bulk.
    Spiked { rank: u32, bulk: BulkKind },
    /// Family 4a — `O(mn polylog D)` stateless Walsh--Hadamard strip polar.
    Strip { width: u32 },
    /// Family 4b — `O(mn polylog D)` zero-lag spiked-block relativistic polar.
    Block { rank: u32, width: u32 },
}

impl Spectral {
    #[must_use]
    pub const fn col_gamma(ridge: f32) -> Self {
        Self::ColGamma { ridge, beta: 0.9 }
    }

    #[must_use]
    pub const fn polar(steps: u32) -> Self {
        Self::Polar { steps }
    }

    #[must_use]
    pub const fn spiked(rank: u32, bulk: BulkKind) -> Self {
        Self::Spiked { rank, bulk }
    }

    #[must_use]
    pub const fn strip(width: u32) -> Self {
        Self::Strip { width }
    }

    #[must_use]
    pub const fn block(rank: u32, width: u32) -> Self {
        Self::Block { rank, width }
    }

    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::ColGamma { .. } => "col_scale",
            Self::SpecNorm => "spec_norm",
            Self::Polar { .. } => "polar",
            Self::Spiked {
                bulk: BulkKind::Floor,
                ..
            } => "spiked_polar(floor)",
            Self::Spiked {
                bulk: BulkKind::Cut,
                ..
            } => "spiked_polar(cut)",
            Self::Strip { .. } => "hadamard_polar",
            Self::Block { .. } => "block_polar",
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        match self {
            Self::ColGamma { ridge, beta } => {
                check_ridge("col_gamma ridge", ridge)?;
                check_beta("col_gamma beta", beta)?;
            }
            Self::SpecNorm => {}
            Self::Polar { steps } => {
                if !(1..=5).contains(&steps) {
                    return Err(alloc::format!("polar steps must be in 1..=5, got {steps}"));
                }
            }
            Self::Spiked { rank, .. } => check_rank(rank, true)?,
            Self::Strip { width } => check_width(width, false)?,
            Self::Block { rank, width } => {
                check_rank(rank, true)?;
                check_width(width, true)?;
            }
        }
        Ok(self)
    }
}

/// Stage 4: orthogonal post-conditioning, regularization, and per-group step
/// sizing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Post {
    /// Optional adaptive Frobenius scale denominator (`AdaNs` EMA beta).
    pub ada_beta: Option<f32>,
    /// Metric Gram--Schmidt radial tangent projection (`emit_mgs`).
    pub tangent_proj: bool,
    /// Per-group decoupled weight decay.
    pub decay: f32,
    /// Per-group learning rate (`0.0` freezes the group cleanly).
    pub lr: f32,
}

impl Default for Post {
    fn default() -> Self {
        Self {
            ada_beta: None,
            tangent_proj: false,
            decay: 0.01,
            lr: 0.0025,
        }
    }
}

impl Post {
    pub fn validate(self) -> Result<Self, String> {
        if let Some(b) = self.ada_beta {
            check_beta("ada_scale beta", b)?;
        }
        check_nonneg("decay", self.decay)?;
        check_nonneg("lr", self.lr)?;
        Ok(self)
    }
}
