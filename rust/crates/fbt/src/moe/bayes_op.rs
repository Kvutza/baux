//! Shared corpus lookup and Metal shader accessors for `baux-fbt`.
//!
//! All BO-EP training and evaluation now executes through the unified
//! `#![no_std]` SSA IR (`baux::semantics::bayes_op::{lower_train, lower_eval,
//! lower_mhc, lower_stream}` + `State<Metal>`).

pub use baux::artifact::pretrain::corpus_dir;
pub use baux::semantics::bayes_op::protocol::{LrSchedule, RunReport, schedule_eta, to_bpb};

/// Embedded Metal 4 kernel sources shared by `train::corpus`, `enn_pull`, and
/// shader-archive tests (loaded from `.metal` files via `include_str!`).
#[cfg(test)]
pub(crate) mod state {
    use baux::semantics::abi::metal_abi;

    const BOEP_PRELUDE: &str = include_str!("../boep_prelude.metal");
    const BOEP_METAL: &str = include_str!("../bayes_op.metal");
    const BOEP_TOPS: &str = include_str!("../boep_tensorops.metal");

    pub(crate) fn metal_src() -> String {
        format!("{BOEP_PRELUDE}{}{BOEP_METAL}", metal_abi())
    }

    pub(crate) fn tops_src() -> String {
        format!("{BOEP_PRELUDE}{}{BOEP_TOPS}", metal_abi())
    }
}
