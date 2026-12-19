//! Composable 4-stage matrix update transform (`MatrixTx`) built from
//! orthogonal `(Mom, Metric, Spectral, Post)` stages with thin backwards-
//! compatibility constructors for all 11 legacy optimizer presets.

use alloc::string::String;

use super::super::opt_ops::OptMode;
use super::super::update::{ExpertOpt, OptSpec};
use super::stages::{BulkKind, Metric, Mom, Post, Spectral};
use crate::exec::DUAL_RIDGE;
use ::executor::target::CTRL_LR;
use ::uop::uop::DType;

/// Orthogonal 4-stage matrix parameter update transform:
/// `Mom -> Metric(pre) -> Spectral -> Metric(post) -> Post`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatrixTx {
    pub mom: Mom,
    pub metric: Metric,
    pub spectral: Spectral,
    pub post: Post,
}

impl MatrixTx {
    #[must_use]
    pub const fn new(mom: Mom, metric: Metric, spectral: Spectral, post: Post) -> Self {
        Self {
            mom,
            metric,
            spectral,
            post,
        }
    }

    #[must_use]
    pub const fn from_spectral(spectral: Spectral) -> Self {
        let ada_beta = match spectral {
            Spectral::Spiked {
                bulk: BulkKind::Cut,
                ..
            } => Some(0.9),
            _ => None,
        };
        Self {
            mom: Mom::Ema { beta: 0.9 },
            metric: Metric::Identity,
            spectral,
            post: Post {
                ada_beta,
                tangent_proj: false,
                decay: 0.01,
                lr: 0.0025,
            },
        }
    }

    #[must_use]
    pub const fn with_mom(mut self, mom: Mom) -> Self {
        self.mom = mom;
        self
    }

    #[must_use]
    pub const fn with_metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    #[must_use]
    pub const fn with_ada(mut self, ada_beta: Option<f32>) -> Self {
        self.post.ada_beta = ada_beta;
        self
    }

    #[must_use]
    pub const fn with_tangent(mut self, on: bool) -> Self {
        self.post.tangent_proj = on;
        self
    }

    #[must_use]
    pub const fn with_decay(mut self, decay: f32) -> Self {
        self.post.decay = decay;
        self
    }

    #[must_use]
    pub const fn with_lr(mut self, lr: f32) -> Self {
        self.post.lr = lr;
        self
    }

    #[must_use]
    pub const fn polar() -> Self {
        Self::from_spectral(Spectral::Polar { steps: 5 })
    }

    #[must_use]
    pub const fn mnd_polar() -> Self {
        Self::polar().with_metric(Metric::Bidiag { beta: 0.9 })
    }

    #[must_use]
    pub const fn mnd_diag() -> Self {
        Self::from_spectral(Spectral::SpecNorm).with_metric(Metric::Bidiag { beta: 0.9 })
    }

    #[must_use]
    pub const fn col_gamma(ridge: f32) -> Self {
        Self::from_spectral(Spectral::ColGamma { ridge, beta: 0.9 })
    }

    #[must_use]
    pub const fn polya() -> Self {
        Self::col_gamma(DUAL_RIDGE)
    }

    #[must_use]
    pub const fn kron_polar() -> Self {
        Self::polar().with_metric(Metric::Kron {
            rank: 8,
            beta: 0.9,
            ridge: DUAL_RIDGE,
        })
    }

    #[must_use]
    pub const fn kron_diag() -> Self {
        Self::from_spectral(Spectral::SpecNorm).with_metric(Metric::Kron {
            rank: 8,
            beta: 0.9,
            ridge: DUAL_RIDGE,
        })
    }

    #[must_use]
    pub const fn newton_polar() -> Self {
        Self::polar().with_metric(Metric::Left {
            rank: 8,
            beta: 0.9,
            ridge: DUAL_RIDGE,
        })
    }

    #[must_use]
    pub const fn rmt_polar() -> Self {
        Self::from_spectral(Spectral::Spiked {
            rank: 8,
            bulk: BulkKind::Floor,
        })
    }

    #[must_use]
    pub const fn rel_faml() -> Self {
        Self::from_spectral(Spectral::Spiked {
            rank: 8,
            bulk: BulkKind::Cut,
        })
        .with_mom(Mom::Secant {
            beta: 0.9,
            alpha: 0.0,
        })
        .with_metric(Metric::Bidiag { beta: 0.9 })
        .with_ada(Some(0.9))
    }

    #[must_use]
    pub const fn strip_polar() -> Self {
        Self::from_spectral(Spectral::Strip { width: 16 })
    }

    #[must_use]
    pub const fn poly_polar() -> Self {
        Self::from_spectral(Spectral::Block { rank: 0, width: 0 }).with_metric(Metric::Gauge)
    }

    /// Closest canonical legacy [`OptMode`] tag for inspection and compat.
    #[must_use]
    pub const fn mode(self) -> OptMode {
        match (self.metric, self.spectral) {
            (_, Spectral::ColGamma { .. }) => OptMode::ColScale,
            (Metric::Kron { .. }, Spectral::SpecNorm) => OptMode::NystromDiag,
            (_, Spectral::SpecNorm) => OptMode::EquilDiag,
            (Metric::Identity | Metric::Gauge, Spectral::Polar { .. }) => OptMode::Polar,
            (Metric::Bidiag { .. }, Spectral::Polar { .. }) => OptMode::EquilPolar,
            (Metric::Left { .. }, Spectral::Polar { .. }) => OptMode::NystromLeft,
            (Metric::Kron { .. }, Spectral::Polar { .. }) => OptMode::NystromPolar,
            (
                _,
                Spectral::Spiked {
                    bulk: BulkKind::Floor,
                    ..
                },
            ) => OptMode::SpikedPolar,
            (
                _,
                Spectral::Spiked {
                    bulk: BulkKind::Cut,
                    ..
                },
            ) => OptMode::SecantSpiked,
            (_, Spectral::Strip { .. }) => OptMode::HadamardPolar,
            (_, Spectral::Block { .. }) => OptMode::BlockPolar,
        }
    }

    /// Batched MoE compatibility derived strictly from `Metric` (zero mode
    /// lists): every metric except activation-coupled `Left`/`Kron` runs
    /// natively on stacked MoE expert tensors.
    #[must_use]
    pub const fn supports_batched(self) -> bool {
        !self.metric.needs_acts()
    }

    pub fn validate(self) -> Result<Self, String> {
        self.mom.validate()?;
        self.metric.validate()?;
        self.spectral.validate()?;
        self.post.validate()?;
        if matches!(self.spectral, Spectral::ColGamma { .. }) {
            if !matches!(self.metric, Metric::Identity) {
                return Err(alloc::format!(
                    "fused col_gamma cannot stack metric '{}'; omit metric or choose another spectral family",
                    self.metric.tag()
                ));
            }
            if matches!(self.mom, Mom::Secant { .. }) {
                return Err(String::from(
                    "fused col_gamma does not support secant momentum; use momentum() or mona()",
                ));
            }
            if self.post.ada_beta.is_some() || self.post.tangent_proj {
                return Err(String::from(
                    "fused col_gamma does not support ada_scale or tangent_proj post-conditioners",
                ));
            }
        }
        if self.post.ada_beta.is_some()
            && matches!(
                self.spectral,
                Spectral::SpecNorm
                    | Spectral::Spiked {
                        bulk: BulkKind::Floor,
                        ..
                    }
                    | Spectral::Block { .. }
            )
        {
            return Err(alloc::format!(
                "ada_scale is unsupported with spectral '{}'",
                self.spectral.tag()
            ));
        }
        Ok(self)
    }

    /// Projects this 4-stage transform into an architecture-agnostic
    /// [`OptSpec`] carrying the exact stage specification.
    #[must_use]
    pub const fn to_optspec(
        self,
        expert_opt: ExpertOpt,
        lr_slot: u32,
        gemm_dtype: Option<DType>,
    ) -> OptSpec {
        let polar_steps = match self.spectral {
            Spectral::Polar { steps } => steps,
            _ => 5,
        };
        let spike_rank = match (self.metric, self.spectral) {
            (Metric::Left { rank, .. } | Metric::Kron { rank, .. }, _) => rank,
            (_, Spectral::Spiked { rank, .. } | Spectral::Block { rank, .. }) => rank,
            _ => 8,
        };
        let strip_width = match self.spectral {
            Spectral::Strip { width } | Spectral::Block { width, .. } => width,
            _ => 16,
        };
        let ridge = match self.spectral {
            Spectral::ColGamma { ridge, .. } => ridge,
            _ => self.metric.ridge(),
        };
        let curv_beta = match (self.spectral, self.post.ada_beta) {
            (Spectral::ColGamma { beta, .. }, _) => beta,
            (_, Some(ab)) if matches!(self.metric, Metric::Identity | Metric::Gauge) => ab,
            _ => self.metric.curv_beta(),
        };
        OptSpec {
            mode: self.mode(),
            expert_opt,
            polar_steps,
            spike_rank,
            strip_width,
            momentum: self.mom.beta(),
            secant: match self.mom.secant_alpha() {
                Some(a) => a,
                None => 0.0,
            },
            curv_beta,
            mona_beta: self.mom.mona_smooth(),
            decay: self.post.decay,
            ridge,
            ada_ns: self.post.ada_beta.is_some(),
            metric_gs: self.post.tangent_proj,
            gemm_dtype,
            lr_slot,
            stages: Some(self),
        }
    }

    /// Legacy-compatible projection using default `CTRL_LR`.
    #[must_use]
    pub const fn to_trunkspec(self, expert_opt: ExpertOpt, gemm_dtype: Option<DType>) -> OptSpec {
        self.to_optspec(expert_opt, CTRL_LR as u32, gemm_dtype)
    }
}
