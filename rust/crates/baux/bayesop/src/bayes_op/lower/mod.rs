//! Pure-functional (`#![no_std]`) lowering of declarative [`ModelConfig`] and
//! [`GraphSpec`] architectures into verified SSA [`CompiledPlan`] schedules.
//!
//! Lifts lowering out of Metal-only `fbt` so Apple Metal 4, NVIDIA CUDA TileIR,
//! and the `#![no_std]` CPU oracle compile and execute the exact same
//! [`CompiledPlan`], with single-use `Ownership::Linear` in-place updates and
//! constant per-chunk 3-lane TLSF scratch memory (`ArenaPlan::solve_tlsf`).

#[cfg(test)]
mod fuse_tests;
mod graph;
mod low_boep;
mod low_model;
mod low_muon;
mod step;

pub mod dense;
pub mod emit;
pub mod kacz;
pub mod mhc;
pub mod mhc_site;
pub mod moe_ops;
pub mod nat;
pub mod nat_chan;
pub mod opt_ops;
pub mod opt_sub;
pub mod pisa;
pub mod readout;
pub mod routed;
pub mod stream;
pub mod update;

pub use baux_ir::target::{Metrics, TensorEntry, WeightStats};
pub use dense::{
    AttnTables, EvalPlan, LinSlots, NormSlots, OptMode, ProxCfg, ProxPlan, ProxShape, ProxSlots,
    TrainCfg, TrainPlan, TrainSlots, canonical_train, lower_eval, lower_prox, lower_train,
};
pub use graph::lower_graph;
pub use kacz::{CreditSpec, KaczSpec, PullMode};
pub use low_boep::lower_boep;
pub use low_model::{HeadSlots, Lowered, head_cols, lower_model};
pub use low_muon::lower_muon;
pub use mhc::{MhcPlan, lower_mhc};
pub use readout::{MhcCfg, ReadoutPlan, lower_readout};
pub use step::{StepPlan, StepShape, StepSlots};
pub use stream::{StreamPlan, lower_stream};
pub use update::{CondState, KaczSlot, MatSlot, MndSlots, OptSpec};
