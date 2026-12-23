//! Shared pure-functional (`#![no_std]`) SSA lowering foundation (`bolow`).

#[cfg(test)]
mod fuse_tests;
mod low_boep;
mod low_muon;
pub mod step;

pub use ::boops::lower::{emit, low_model, opt_ops, pisa};
pub mod credit;
pub mod kacz;
pub mod mhc_site;
pub mod moe_ops;
pub mod nat;
pub mod nat_chan;
pub mod opt_sub;
pub mod pull;
pub mod readout;
pub mod routed;
pub mod tx;
pub mod update;

pub use ::executor::target::{Metrics, TensorEntry, WeightStats};
pub use credit::{CreditInfo, CreditSlots, GroupSlots, inspect_credit};
pub use kacz::{CreditSpec, KaczSpec, PullMode};
pub use low_boep::lower_boep;
pub use low_model::{HeadSlots, Lowered, head_cols, lower_model};
pub use low_muon::lower_muon;
pub use readout::{MhcCfg, ReadoutPlan, lower_readout};
pub use step::{StepPlan, StepShape, StepSlots};
pub use tx::{
    BulkKind, CompileCfg, CreditTx, EmbedTx, GroupCtrl, GroupTx, GuardCfg, MatrixTx, Metric, Mom,
    NormTx, OptPlan, Post, ProxPolicy, Spectral,
};
pub use update::{
    CondState, EmbedKind, EmbedOpt, ExpertOpt, GroupSpec, KaczSlot, MatSlot, MetricState, MndSlots,
    NormKind, NormOpt, OptSpec, SpecState,
};
