//! Composable optimizer plan (`OptPlan`), guard/prox policies, and explicit
//! named presets with independent per-group controls and zero hidden defaults.

use alloc::string::String;

use super::super::update::GroupSpec;
use super::{CreditTx, EmbedTx, GroupCtrl, GroupTx, MatrixTx, NormTx};
use ::belief::belief;
use ::executor::target::GroupLrs;
use semantics::bayes_op::LrSchedule;

/// Step-size reliability guard hyperparameters separated from weight updates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuardCfg {
    pub beta: f32,
    pub spike: f32,
    pub floor: f32,
}

impl GuardCfg {
    #[must_use]
    pub const fn mhc_default() -> Self {
        Self {
            beta: 0.9,
            spike: 2.5,
            floor: 0.5,
        }
    }

    #[must_use]
    pub const fn dense_default() -> Self {
        Self {
            beta: 0.9,
            spike: 1.5,
            floor: 0.5,
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        if !self.beta.is_finite() || !(0.0..1.0).contains(&self.beta) {
            return Err(String::from("guard beta must be in [0, 1)"));
        }
        if !self.spike.is_finite() || self.spike <= 0.0 {
            return Err(String::from("guard spike must be finite and > 0"));
        }
        if !self.floor.is_finite() || self.floor <= 0.0 || self.floor > 1.0 {
            return Err(String::from("guard floor must be in (0, 1]"));
        }
        Ok(self)
    }
}

/// Optional composite Moreau proximal policy on `mHC4` / `bostream`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProxPolicy {
    pub kind: Option<belief::ProxKind>,
    pub gamma: f32,
    pub gp: f32,
    pub tau: f32,
}

impl Default for ProxPolicy {
    fn default() -> Self {
        Self {
            kind: Some(belief::ProxKind::Clamp),
            gamma: 1.0,
            gp: 4.0,
            tau: 0.15,
        }
    }
}

impl ProxPolicy {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            kind: None,
            gamma: 1.0,
            gp: 4.0,
            tau: 0.15,
        }
    }

    pub fn parse(kind_s: &str, gamma: f32, gp: f32, tau: f32) -> Result<Self, String> {
        let kind = match kind_s {
            "none" => None,
            "clamp" => Some(belief::ProxKind::Clamp),
            "sign" => Some(belief::ProxKind::Sign),
            "relu" => Some(belief::ProxKind::Relu),
            other => {
                return Err(alloc::format!(
                    "unsupported prox kind {other:?}; expected 'clamp', 'sign', 'relu', or 'none'"
                ));
            }
        };
        Self {
            kind,
            gamma,
            gp,
            tau,
        }
        .validate()
    }

    pub fn validate(self) -> Result<Self, String> {
        if self.kind.is_none() {
            return Ok(self);
        }
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(String::from("prox gamma must be finite and > 0"));
        }
        if !self.gp.is_finite() || self.gp <= 0.0 {
            return Err(String::from("prox gp must be finite and > 0"));
        }
        if !self.tau.is_finite() || self.tau <= 0.0 {
            return Err(String::from("prox tau must be finite and > 0"));
        }
        Ok(self)
    }
}

/// Complete, explicit, composable pretraining optimizer specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptPlan {
    pub credit: CreditTx,
    pub groups: GroupTx,
    pub lr: f32,
    pub lr_embed: f32,
    pub momentum: f32,
    pub decay: f32,
    pub metric_gs: bool,
    pub mona_beta: Option<f32>,
    pub schedule: LrSchedule,
    pub gh_sigma: f32,
    pub guard: GuardCfg,
    pub prox: ProxPolicy,
}

fn def_wsd() -> LrSchedule {
    LrSchedule::Wsd {
        warmup_frac: 0.03,
        decay_frac: 0.20,
    }
}

impl OptPlan {
    #[must_use]
    pub fn new(credit: CreditTx, mut groups: GroupTx, lr: f32, lr_embed: f32) -> Self {
        groups.trunk.post.lr = lr;
        if let Some(ref mut exp) = groups.experts {
            exp.post.lr = lr;
        }
        groups.embed_ctrl.lr = lr_embed;
        groups.norm_ctrl.lr = lr_embed;
        Self {
            credit,
            groups,
            lr,
            lr_embed,
            momentum: groups.trunk.mom.beta(),
            decay: groups.trunk.post.decay,
            metric_gs: groups.trunk.post.tangent_proj,
            mona_beta: groups.trunk.mom.mona_smooth(),
            schedule: def_wsd(),
            gh_sigma: 0.05,
            guard: if groups.experts.is_some() {
                GuardCfg::mhc_default()
            } else {
                GuardCfg::dense_default()
            },
            prox: ProxPolicy::default(),
        }
    }

    /// Constructs a plan preserving every group's independent `(lr, decay,
    /// momentum)` verbatim without overwriting them from top-level scalars.
    #[must_use]
    pub fn from_groups(credit: CreditTx, groups: GroupTx) -> Self {
        Self {
            credit,
            groups,
            lr: groups.trunk.post.lr,
            lr_embed: groups.embed_ctrl.lr,
            momentum: groups.trunk.mom.beta(),
            decay: groups.trunk.post.decay,
            metric_gs: groups.trunk.post.tangent_proj,
            mona_beta: groups.trunk.mom.mona_smooth(),
            schedule: def_wsd(),
            gh_sigma: 0.05,
            guard: if groups.experts.is_some() {
                GuardCfg::mhc_default()
            } else {
                GuardCfg::dense_default()
            },
            prox: ProxPolicy::default(),
        }
    }

    #[must_use]
    pub const fn group_lrs(&self) -> GroupLrs {
        let xlr = match self.groups.experts {
            Some(exp) => exp.post.lr,
            None => self.groups.trunk.post.lr,
        };
        GroupLrs {
            trunk: self.groups.trunk.post.lr,
            experts: xlr,
            embed: self.groups.embed_ctrl.lr,
            norms: self.groups.norm_ctrl.lr,
        }
    }

    #[must_use]
    pub const fn with_credit(mut self, credit: CreditTx) -> Self {
        self.credit = credit;
        self
    }

    #[must_use]
    pub const fn with_groups(mut self, groups: GroupTx) -> Self {
        self.groups = groups;
        self
    }

    #[must_use]
    pub const fn with_lr(mut self, lr: f32, lr_embed: f32) -> Self {
        self.lr = lr;
        self.lr_embed = lr_embed;
        self.groups.trunk.post.lr = lr;
        if let Some(mut exp) = self.groups.experts {
            exp.post.lr = lr;
            self.groups.experts = Some(exp);
        }
        self.groups.embed_ctrl.lr = lr_embed;
        self.groups.norm_ctrl.lr = lr_embed;
        self
    }

    #[must_use]
    pub const fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self.groups.trunk.mom = self.groups.trunk.mom.with_beta(momentum);
        if let Some(mut exp) = self.groups.experts {
            exp.mom = exp.mom.with_beta(momentum);
            self.groups.experts = Some(exp);
        }
        self
    }

    #[must_use]
    pub const fn with_decay(mut self, decay: f32) -> Self {
        self.decay = decay;
        self.groups.trunk.post.decay = decay;
        if let Some(mut exp) = self.groups.experts {
            exp.post.decay = decay;
            self.groups.experts = Some(exp);
        }
        self.groups.embed_ctrl.decay = decay;
        self
    }

    #[must_use]
    pub const fn with_metricgs(mut self, metric_gs: bool) -> Self {
        self.metric_gs = metric_gs;
        self.groups.trunk.post.tangent_proj = metric_gs;
        if let Some(mut exp) = self.groups.experts {
            exp.post.tangent_proj = metric_gs;
            self.groups.experts = Some(exp);
        }
        self
    }

    #[must_use]
    pub const fn with_schedule(mut self, schedule: LrSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    #[must_use]
    pub const fn with_guard(mut self, guard: GuardCfg) -> Self {
        self.guard = guard;
        self
    }

    #[must_use]
    pub const fn with_prox(mut self, prox: ProxPolicy) -> Self {
        self.prox = prox;
        self
    }

    /// Explicit `mHC4` Muon / Polar Express preset.
    #[must_use]
    pub fn muon_mhc() -> Self {
        Self::new(
            CreditTx::backprop(),
            GroupTx::new(
                MatrixTx::polar(),
                Some(MatrixTx::polar()),
                EmbedTx::Adam,
                NormTx::Adam,
            ),
            0.0025,
            0.004,
        )
        .with_momentum(0.95)
    }

    /// Explicit `mHC4` Polylog-Block preset (`gauge + polylog_block`,
    /// `row_polar`, `vec_polar`).
    #[must_use]
    pub fn polylog_mhc() -> Self {
        let mut g = GroupTx::new(
            MatrixTx::poly_polar(),
            Some(MatrixTx::poly_polar()),
            EmbedTx::RowPoly,
            NormTx::Pvec,
        );
        g.embed_ctrl = GroupCtrl::new(0.008, 0.01, 0.9);
        g.norm_ctrl = GroupCtrl::new(0.008, 0.0, 0.9);
        Self::from_groups(CreditTx::backprop(), g)
    }

    /// Legacy alias for [`Self::polylog_mhc`].
    #[must_use]
    pub fn polypolar_mhc() -> Self {
        Self::polylog_mhc()
    }

    /// Explicit `mHC4` Bidiag-Polar preset.
    #[must_use]
    pub fn bidiag_mhc() -> Self {
        Self::new(
            CreditTx::backprop(),
            GroupTx::new(
                MatrixTx::mnd_polar(),
                Some(MatrixTx::mnd_polar()),
                EmbedTx::Adam,
                NormTx::Adam,
            ),
            0.0025,
            0.008,
        )
    }

    /// Legacy alias for [`Self::bidiag_mhc`].
    #[must_use]
    pub fn mndpolar_mhc() -> Self {
        Self::bidiag_mhc()
    }

    /// Explicit `mHC4` Newton-Polar preset with explicit `ColGamma` experts.
    #[must_use]
    pub fn newton_mhc() -> Self {
        Self::new(
            CreditTx::backprop(),
            GroupTx::new(
                MatrixTx::newton_polar(),
                Some(MatrixTx::polya()),
                EmbedTx::Adam,
                NormTx::Adam,
            ),
            0.0025,
            0.008,
        )
    }

    /// Explicit dense Transformer Muon preset.
    #[must_use]
    pub fn muon_dense() -> Self {
        Self::new(
            CreditTx::backprop(),
            GroupTx::new(MatrixTx::polar(), None, EmbedTx::polya(), NormTx::Gated),
            0.0025,
            0.004,
        )
        .with_momentum(0.95)
    }

    /// Explicit dense Transformer Polylog-Block preset.
    #[must_use]
    pub fn polylog_dense() -> Self {
        let mut g = GroupTx::new(MatrixTx::poly_polar(), None, EmbedTx::RowPoly, NormTx::Pvec);
        g.embed_ctrl = GroupCtrl::new(0.008, 0.01, 0.9);
        g.norm_ctrl = GroupCtrl::new(0.008, 0.0, 0.9);
        Self::from_groups(CreditTx::backprop(), g)
    }

    /// Legacy alias for [`Self::polylog_dense`].
    #[must_use]
    pub fn polypolar_dense() -> Self {
        Self::polylog_dense()
    }

    /// Explicit dense Transformer Bidiag-Polar preset.
    #[must_use]
    pub fn mndpolar_dense() -> Self {
        Self::new(
            CreditTx::backprop(),
            GroupTx::new(MatrixTx::mnd_polar(), None, EmbedTx::polya(), NormTx::Gated),
            0.0025,
            0.008,
        )
    }

    /// Explicit dense Transformer Newton-Polar preset.
    #[must_use]
    pub fn newton_dense() -> Self {
        Self::new(
            CreditTx::backprop(),
            GroupTx::new(
                MatrixTx::newton_polar(),
                None,
                EmbedTx::polya(),
                NormTx::Gated,
            ),
            0.0025,
            0.008,
        )
    }

    fn validate_scalars(&self) -> Result<(), String> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(String::from("lr must be finite and >= 0"));
        }
        if !self.lr_embed.is_finite() || self.lr_embed < 0.0 {
            return Err(String::from("lr_embed must be finite and >= 0"));
        }
        if !self.momentum.is_finite() || !(0.0..1.0).contains(&self.momentum) {
            return Err(String::from("momentum must be finite and in [0, 1)"));
        }
        if !self.decay.is_finite() || self.decay < 0.0 {
            return Err(String::from("decay must be finite and >= 0"));
        }
        self.guard.validate()?;
        self.prox.validate()?;
        self.credit.validate()?;
        Ok(())
    }

    pub fn validate_mhc(&self) -> Result<GroupSpec, String> {
        self.validate_scalars()?;
        self.groups.validate_mhc()
    }

    pub fn validate_dense(&self) -> Result<GroupSpec, String> {
        self.validate_scalars()?;
        if matches!(self.credit, CreditTx::Nat { .. }) {
            return Err(String::from(
                "nat credit transform is unsupported on dense arch; use 'backprop' or 'kacz'",
            ));
        }
        self.groups.validate_dense()
    }
}
