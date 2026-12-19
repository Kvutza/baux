//! Pure-functional (`#![no_std]`) Optax-modeled composable pretraining
//! optimizer transforms (`tx`): explicit credit assignment (`CreditTx`),
//! 4-family orthogonal matrix stage algebra (`Mom`, `Metric`, `Spectral`,
//! `Post`, `MatrixTx`), per-group controls (`GroupCtrl`, `EmbedTx`, `NormTx`,
//! `GroupTx`), composable plans (`OptPlan`), and separated compilation config
//! (`CompileCfg`).

mod matrix;
mod plan;
mod stages;
#[cfg(test)]
mod tests;

use alloc::string::String;

use super::kacz::PullMode;
use super::update::{EmbedKind, EmbedOpt, GroupSpec, NormKind, NormOpt};
use crate::exec::DUAL_RIDGE;
use ::uop::uop::DType;

pub use matrix::MatrixTx;
pub use plan::{GuardCfg, OptPlan, ProxPolicy};
pub use stages::{BulkKind, Metric, Mom, Post, Spectral};

/// Explicit credit-assignment transport transform (no unused cross-mode knobs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CreditTx {
    /// Exact reverse-mode backpropagation (`W^T` GEMMs and analytical VJPs).
    Backprop,
    /// `100% weight-transport-free` Dual Block Kaczmarz forward-operator
    /// pullback.
    Kacz {
        rows: u32,
        iters: u32,
        vel: f32,
        spd_steps: u32,
        ridge: f32,
        deflate: bool,
    },
    /// `100% weight-transport-free` and derivative-free Woodbury Stein-EKI
    /// natural pullback (`mHC4`).
    Nat { rows: u32, iters: u32, ridge: f32 },
}

impl Default for CreditTx {
    fn default() -> Self {
        Self::Backprop
    }
}

impl CreditTx {
    #[must_use]
    pub const fn backprop() -> Self {
        Self::Backprop
    }

    #[must_use]
    pub const fn kacz() -> Self {
        Self::Kacz {
            rows: 16,
            iters: 0,
            vel: 0.0,
            spd_steps: 12,
            ridge: DUAL_RIDGE,
            deflate: true,
        }
    }

    #[must_use]
    pub const fn natural() -> Self {
        Self::Nat {
            rows: 32,
            iters: 1,
            ridge: DUAL_RIDGE,
        }
    }

    /// Backwards-compatible alias for [`Self::natural`].
    #[must_use]
    pub const fn nat() -> Self {
        Self::natural()
    }

    #[must_use]
    pub const fn pull_mode(self) -> PullMode {
        match self {
            Self::Backprop => PullMode::Backprop,
            Self::Kacz { .. } => PullMode::Kacz,
            Self::Nat { .. } => PullMode::Eki,
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        match self {
            Self::Backprop => Ok(self),
            Self::Kacz {
                rows,
                vel,
                spd_steps,
                ridge,
                ..
            } => {
                if rows == 0 {
                    return Err(String::from("kacz rows must be >= 1"));
                }
                if spd_steps == 0 {
                    return Err(String::from("kacz spd_steps must be >= 1"));
                }
                if !vel.is_finite() || vel < 0.0 {
                    return Err(String::from("kacz vel must be finite and >= 0"));
                }
                if !ridge.is_finite() || ridge <= 0.0 {
                    return Err(String::from("kacz ridge must be finite and > 0"));
                }
                Ok(self)
            }
            Self::Nat { rows, ridge, .. } => {
                if rows == 0 {
                    return Err(String::from("nat rows must be >= 1"));
                }
                if !ridge.is_finite() || ridge <= 0.0 {
                    return Err(String::from("nat ridge must be finite and > 0"));
                }
                Ok(self)
            }
        }
    }
}

/// Per-group learning rate, decoupled weight decay, and momentum for
/// non-matrix heads (`embed` and `norms`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupCtrl {
    pub lr: f32,
    pub decay: f32,
    pub beta: f32,
}

impl GroupCtrl {
    #[must_use]
    pub const fn new(lr: f32, decay: f32, beta: f32) -> Self {
        Self { lr, decay, beta }
    }

    pub fn validate(self, label: &str) -> Result<Self, String> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(alloc::format!("{label} lr must be finite and >= 0"));
        }
        if !self.decay.is_finite() || self.decay < 0.0 {
            return Err(alloc::format!("{label} decay must be finite and >= 0"));
        }
        if !self.beta.is_finite() || !(0.0..1.0).contains(&self.beta) {
            return Err(alloc::format!("{label} beta must be finite and in [0, 1)"));
        }
        Ok(self)
    }
}

/// Explicit embedding/readout table transform (no `Auto` fallback).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EmbedTx {
    /// Gated AdamW on tied embeddings (`mHC4`).
    Adam,
    /// Diagonal column-precision Polya--Gamma on tied embeddings (`dense`).
    Polya { beta: f32, ridge: f32 },
    /// Row-wise Relativistic Polar (`emit_rowpoly`, zero Adam variance state).
    RowPoly,
    /// Spectral-capped tied LMO (`emit_tied`, enforces `cap > 0`).
    TiedLmo { cap: f32 },
}

impl EmbedTx {
    #[must_use]
    pub const fn col_gamma(beta: f32, ridge: f32) -> Self {
        Self::Polya { beta, ridge }
    }

    #[must_use]
    pub const fn polya() -> Self {
        Self::Polya {
            beta: 0.9,
            ridge: 1.0e-2,
        }
    }

    #[must_use]
    pub const fn kind(self) -> EmbedKind {
        match self {
            Self::Adam => EmbedKind::Adam,
            Self::Polya { .. } => EmbedKind::ColScale,
            Self::RowPoly => EmbedKind::RowNorm,
            Self::TiedLmo { .. } => EmbedKind::TiedLmo,
        }
    }

    #[must_use]
    pub const fn as_opt(self) -> EmbedOpt {
        match self {
            Self::Adam => EmbedOpt::Adam,
            Self::Polya { .. } => EmbedOpt::ColScale,
            Self::RowPoly => EmbedOpt::RowNorm,
            Self::TiedLmo { .. } => EmbedOpt::TiedLmo,
        }
    }

    #[must_use]
    pub const fn tied_cap(self) -> f32 {
        match self {
            Self::TiedLmo { cap } => cap,
            Self::Adam | Self::Polya { .. } | Self::RowPoly => 0.0,
        }
    }

    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Adam => "adam",
            Self::Polya { .. } => "col_gamma",
            Self::RowPoly => "row_polar",
            Self::TiedLmo { .. } => "tied_lmo",
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        match self {
            Self::Adam | Self::RowPoly => Ok(self),
            Self::Polya { beta, ridge } => {
                if !beta.is_finite() || !(0.0..1.0).contains(&beta) {
                    return Err(String::from("embed col_gamma beta must be in [0, 1)"));
                }
                if !ridge.is_finite() || ridge <= 0.0 {
                    return Err(String::from("embed col_gamma ridge must be finite and > 0"));
                }
                Ok(self)
            }
            Self::TiedLmo { cap } => {
                if !cap.is_finite() || cap <= 0.0 {
                    return Err(String::from("embed tied_lmo cap must be finite and > 0"));
                }
                Ok(self)
            }
        }
    }
}

/// Explicit 1D norm, bias, and site-control transform (no `Auto` fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormTx {
    /// Gated AdamW (`mHC4`).
    Adam,
    /// Stateless `gated_norm` (`dense`).
    Gated,
    /// Relativistic 1D vector polar (`emit_pvec`).
    Pvec,
}

impl NormTx {
    #[must_use]
    pub const fn kind(self) -> NormKind {
        match self {
            Self::Adam => NormKind::Adam,
            Self::Gated => NormKind::Gated,
            Self::Pvec => NormKind::VecNorm,
        }
    }

    #[must_use]
    pub const fn as_opt(self) -> NormOpt {
        match self {
            Self::Adam => NormOpt::Adam,
            Self::Gated => NormOpt::Gated,
            Self::Pvec => NormOpt::VecNorm,
        }
    }

    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Adam => "adam",
            Self::Gated => "gated_norm",
            Self::Pvec => "vec_polar",
        }
    }
}

/// Explicit Optax-style parameter-group partition (`trunk`, optional `experts`,
/// `embed`, `norms`) with independent per-group controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupTx {
    pub trunk: MatrixTx,
    pub experts: Option<MatrixTx>,
    pub embed: EmbedTx,
    pub norms: NormTx,
    pub embed_ctrl: GroupCtrl,
    pub norm_ctrl: GroupCtrl,
}

impl GroupTx {
    #[must_use]
    pub const fn new(
        trunk: MatrixTx,
        experts: Option<MatrixTx>,
        embed: EmbedTx,
        norms: NormTx,
    ) -> Self {
        Self {
            trunk,
            experts,
            embed,
            norms,
            embed_ctrl: GroupCtrl::new(0.008, 0.01, 0.8),
            norm_ctrl: GroupCtrl::new(0.008, 0.0, 0.8),
        }
    }

    pub fn validate_mhc(self) -> Result<GroupSpec, String> {
        self.trunk.validate()?;
        if matches!(self.trunk.metric, Metric::Kron { .. })
            && matches!(self.trunk.spectral, Spectral::SpecNorm)
        {
            return Err(String::from(
                "kron_whiten + spec_norm (kron-diag) is unsupported for mHC4",
            ));
        }
        let exp = self.experts.ok_or_else(|| {
            String::from("mHC4 requires an explicit experts transform (no silent auto fallback)")
        })?;
        exp.validate()?;
        if !exp.supports_batched() {
            return Err(alloc::format!(
                "experts metric '{}' requires per-matrix activations and is unsupported for batched MoE experts",
                exp.metric.tag()
            ));
        }
        self.embed.validate()?;
        self.embed_ctrl.validate("embed")?;
        self.norm_ctrl.validate("norms")?;
        if matches!(self.embed, EmbedTx::Polya { .. }) {
            return Err(String::from(
                "embed transform 'col_gamma' is unsupported for mHC4; use 'adam', 'row_polar', or 'tied_lmo'",
            ));
        }
        if matches!(self.norms, NormTx::Gated) {
            return Err(String::from(
                "norm transform 'gated_norm' is unsupported for mHC4; use 'adam' or 'vec_polar'",
            ));
        }
        Ok(GroupSpec {
            trunk: self.trunk.mode(),
            expert: exp.mode(),
            embed: self.embed.kind(),
            norm: self.norms.kind(),
        })
    }

    pub fn validate_dense(self) -> Result<GroupSpec, String> {
        self.trunk.validate()?;
        if self.experts.is_some() {
            return Err(String::from(
                "dense Transformer has no routed MoE experts; omit experts transform",
            ));
        }
        self.embed.validate()?;
        self.embed_ctrl.validate("embed")?;
        self.norm_ctrl.validate("norms")?;
        if matches!(self.embed, EmbedTx::Adam) {
            return Err(String::from(
                "embed transform 'adam' is unsupported for dense arch; use 'col_gamma', 'row_polar', or 'tied_lmo'",
            ));
        }
        if matches!(self.norms, NormTx::Adam) {
            return Err(String::from(
                "norm transform 'adam' is unsupported for dense arch; use 'gated_norm' or 'vec_polar'",
            ));
        }
        Ok(GroupSpec {
            trunk: self.trunk.mode(),
            expert: self.trunk.mode(),
            embed: self.embed.kind(),
            norm: self.norms.kind(),
        })
    }
}

/// Compilation/execution settings separated cleanly from optimizer math.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileCfg {
    pub gemm_dtype: Option<DType>,
}

impl Default for CompileCfg {
    fn default() -> Self {
        Self {
            gemm_dtype: Some(DType::Bf16),
        }
    }
}

impl CompileCfg {
    #[must_use]
    pub const fn f32() -> Self {
        Self { gemm_dtype: None }
    }

    #[must_use]
    pub const fn bf16() -> Self {
        Self {
            gemm_dtype: Some(DType::Bf16),
        }
    }

    #[must_use]
    pub const fn f16() -> Self {
        Self {
            gemm_dtype: Some(DType::F16),
        }
    }
}
