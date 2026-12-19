//! Explicit per-parameter-group dispatch policy (`ExpertOpt`, `EmbedOpt`,
//! `NormOpt`, `GroupSpec`) and canonical inspection tags.

use super::super::opt_ops::OptMode;
use alloc::string::String;

/// Explicit routed MoE expert optimizer policy (separating batched expert
/// stacks from single-matrix trunk operators that may use activation-coupled
/// `SpikeWhitener`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertOpt {
    #[default]
    Auto,
    Match,
    ColScale,
    Polar,
    Mode(OptMode),
}

/// Explicit tied embedding/readout table optimizer policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbedOpt {
    #[default]
    Auto,
    Adam,
    ColScale,
    RowNorm,
    TiedLmo,
}

/// Explicit 1D norm, bias, and site-control optimizer policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormOpt {
    #[default]
    Auto,
    Adam,
    Gated,
    VecNorm,
}

/// Concrete resolved embedding optimizer kind (no `Auto` ambiguity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedKind {
    Adam,
    ColScale,
    RowNorm,
    TiedLmo,
}

/// Concrete resolved 1D norm/vector optimizer kind (no `Auto` ambiguity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    Adam,
    Gated,
    VecNorm,
}

/// Fully resolved, inspectable per-parameter-group optimizer dispatch table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupSpec {
    pub trunk: OptMode,
    pub expert: OptMode,
    pub embed: EmbedKind,
    pub norm: NormKind,
}

impl ExpertOpt {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "match" | "strict" => Ok(Self::Match),
            "col_scale" => Ok(Self::ColScale),
            "polar" => Ok(Self::Polar),
            "equil_polar" => Ok(Self::Mode(OptMode::EquilPolar)),
            "equil_diag" => Ok(Self::Mode(OptMode::EquilDiag)),
            "spiked_polar" => Ok(Self::Mode(OptMode::SpikedPolar)),
            "secant_spiked" => Ok(Self::Mode(OptMode::SecantSpiked)),
            "hadamard_polar" => Ok(Self::Mode(OptMode::HadamardPolar)),
            "block_polar" => Ok(Self::Mode(OptMode::BlockPolar)),
            other => Err(alloc::format!(
                "unsupported expert_opt {other:?}; expected 'auto', 'match', 'col_scale', 'polar', 'equil_polar', 'equil_diag', 'spiked_polar', 'secant_spiked', 'hadamard_polar', or 'block_polar'"
            )),
        }
    }
}

impl EmbedOpt {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "adam" | "adamw" => Ok(Self::Adam),
            "col_scale" => Ok(Self::ColScale),
            "row_norm" => Ok(Self::RowNorm),
            "tied_lmo" => Ok(Self::TiedLmo),
            other => Err(alloc::format!(
                "unsupported embed_opt {other:?}; expected 'auto', 'adam', 'col_scale', 'row_norm', or 'tied_lmo'"
            )),
        }
    }
}

impl NormOpt {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "adam" | "adamw" => Ok(Self::Adam),
            "gated" | "gated_norm" => Ok(Self::Gated),
            "vec_norm" => Ok(Self::VecNorm),
            other => Err(alloc::format!(
                "unsupported norm_opt {other:?}; expected 'auto', 'adam', 'gated', or 'vec_norm'"
            )),
        }
    }
}

/// Canonical kebab-case tag for [`OptMode`].
#[must_use]
pub const fn opt_tag(mode: OptMode) -> &'static str {
    match mode {
        OptMode::EquilPolar => "equil_polar",
        OptMode::EquilDiag => "equil_diag",
        OptMode::Polar => "polar",
        OptMode::ColScale => "col_scale",
        OptMode::NystromPolar => "nystrom_polar",
        OptMode::NystromDiag => "nystrom_diag",
        OptMode::NystromLeft => "nystrom_left",
        OptMode::SpikedPolar => "spiked_polar",
        OptMode::SecantSpiked => "secant_spiked",
        OptMode::HadamardPolar => "hadamard_polar",
        OptMode::BlockPolar => "block_polar",
    }
}

/// Canonical kebab-case tag for [`EmbedKind`].
#[must_use]
pub const fn embed_tag(kind: EmbedKind) -> &'static str {
    match kind {
        EmbedKind::Adam => "adam",
        EmbedKind::ColScale => "col_scale",
        EmbedKind::RowNorm => "row_norm",
        EmbedKind::TiedLmo => "tied_lmo",
    }
}

/// Canonical kebab-case tag for [`NormKind`].
#[must_use]
pub const fn norm_tag(kind: NormKind) -> &'static str {
    match kind {
        NormKind::Adam => "adam",
        NormKind::Gated => "gated",
        NormKind::VecNorm => "vec_norm",
    }
}

const fn is_batched(mode: OptMode) -> bool {
    !matches!(
        mode,
        OptMode::NystromPolar | OptMode::NystromDiag | OptMode::NystromLeft
    )
}

impl GroupSpec {
    pub fn resolve_expert(mode: OptMode, expert_opt: ExpertOpt) -> Result<OptMode, String> {
        let batched_ok = is_batched(mode);
        match expert_opt {
            ExpertOpt::Auto => {
                if batched_ok {
                    Ok(mode)
                } else if matches!(mode, OptMode::NystromDiag) {
                    Err(String::from("kron-diag is unsupported for mHC4"))
                } else {
                    Ok(OptMode::ColScale)
                }
            }
            ExpertOpt::Match => {
                if batched_ok {
                    Ok(mode)
                } else {
                    Err(alloc::format!(
                        "{} requires per-matrix activations and is unsupported for batched MoE experts; set expert_opt='polya' or 'polar'",
                        opt_tag(mode)
                    ))
                }
            }
            ExpertOpt::ColScale => Ok(OptMode::ColScale),
            ExpertOpt::Polar => Ok(OptMode::Polar),
            ExpertOpt::Mode(exp) => {
                if is_batched(exp) {
                    Ok(exp)
                } else {
                    Err(alloc::format!(
                        "{} requires per-matrix activations and is unsupported for batched MoE experts",
                        opt_tag(exp)
                    ))
                }
            }
        }
    }

    pub fn resolve_mhc(
        mode: OptMode,
        expert_opt: ExpertOpt,
        embed_opt: EmbedOpt,
        norm_opt: NormOpt,
        tied_cap: f32,
    ) -> Result<Self, String> {
        let expert = Self::resolve_expert(mode, expert_opt)?;
        let embed = match embed_opt {
            EmbedOpt::Auto => {
                if tied_cap > 0.0 {
                    EmbedKind::TiedLmo
                } else if matches!(mode, OptMode::BlockPolar) {
                    EmbedKind::RowNorm
                } else {
                    EmbedKind::Adam
                }
            }
            EmbedOpt::Adam => {
                if tied_cap > 0.0 {
                    return Err(String::from(
                        "embed_opt='adam' conflicts with tied_cap > 0; set tied_cap=0 or embed_opt='tied-lmo'",
                    ));
                }
                EmbedKind::Adam
            }
            EmbedOpt::RowNorm => {
                if tied_cap > 0.0 {
                    return Err(String::from(
                        "embed_opt='row-poly' conflicts with tied_cap > 0; set tied_cap=0 or embed_opt='tied-lmo'",
                    ));
                }
                EmbedKind::RowNorm
            }
            EmbedOpt::TiedLmo => {
                if tied_cap <= 0.0 {
                    return Err(String::from("embed_opt='tied-lmo' requires tied_cap > 0"));
                }
                EmbedKind::TiedLmo
            }
            EmbedOpt::ColScale => {
                return Err(String::from(
                    "embed_opt='polya' is unsupported for mHC4; use 'adam', 'row-poly', or 'tied-lmo'",
                ));
            }
        };
        let norm = match norm_opt {
            NormOpt::Auto => {
                if matches!(mode, OptMode::BlockPolar) {
                    NormKind::VecNorm
                } else {
                    NormKind::Adam
                }
            }
            NormOpt::Adam => NormKind::Adam,
            NormOpt::VecNorm => NormKind::VecNorm,
            NormOpt::Gated => {
                return Err(String::from(
                    "norm_opt='gated' is unsupported for mHC4; use 'adam' or 'pvec'",
                ));
            }
        };
        Ok(Self {
            trunk: mode,
            expert,
            embed,
            norm,
        })
    }

    pub fn resolve_dense(
        mode: OptMode,
        embed_opt: EmbedOpt,
        norm_opt: NormOpt,
        tied_cap: f32,
    ) -> Result<Self, String> {
        let embed = match embed_opt {
            EmbedOpt::Auto => {
                if tied_cap > 0.0 {
                    EmbedKind::TiedLmo
                } else if matches!(mode, OptMode::BlockPolar) {
                    EmbedKind::RowNorm
                } else {
                    EmbedKind::ColScale
                }
            }
            EmbedOpt::ColScale => {
                if tied_cap > 0.0 {
                    return Err(String::from(
                        "embed_opt='polya' conflicts with tied_cap > 0; set tied_cap=0 or embed_opt='tied-lmo'",
                    ));
                }
                EmbedKind::ColScale
            }
            EmbedOpt::RowNorm => {
                if tied_cap > 0.0 {
                    return Err(String::from(
                        "embed_opt='row-poly' conflicts with tied_cap > 0; set tied_cap=0 or embed_opt='tied-lmo'",
                    ));
                }
                EmbedKind::RowNorm
            }
            EmbedOpt::TiedLmo => {
                if tied_cap <= 0.0 {
                    return Err(String::from("embed_opt='tied-lmo' requires tied_cap > 0"));
                }
                EmbedKind::TiedLmo
            }
            EmbedOpt::Adam => {
                return Err(String::from(
                    "embed_opt='adam' is unsupported for dense arch; use 'polya', 'row-poly', or 'tied-lmo'",
                ));
            }
        };
        let norm = match norm_opt {
            NormOpt::Auto => {
                if matches!(mode, OptMode::BlockPolar) {
                    NormKind::VecNorm
                } else {
                    NormKind::Gated
                }
            }
            NormOpt::Gated => NormKind::Gated,
            NormOpt::VecNorm => NormKind::VecNorm,
            NormOpt::Adam => {
                return Err(String::from(
                    "norm_opt='adam' is unsupported for dense arch; use 'gated' or 'pvec'",
                ));
            }
        };
        Ok(Self {
            trunk: mode,
            expert: mode,
            embed,
            norm,
        })
    }

    #[must_use]
    pub const fn needs_adam(self) -> bool {
        matches!(self.embed, EmbedKind::Adam) || matches!(self.norm, NormKind::Adam)
    }

    #[must_use]
    pub const fn tags(self) -> [&'static str; 4] {
        [
            opt_tag(self.trunk),
            opt_tag(self.expert),
            embed_tag(self.embed),
            norm_tag(self.norm),
        ]
    }
}
