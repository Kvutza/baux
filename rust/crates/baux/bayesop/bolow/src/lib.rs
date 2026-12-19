//! Shared SSA lowering primitives, matrix optimizer conditioning, credit
//! assignment, and routing operators for BO-EP.

extern crate alloc;

pub use ::boexec::exec;

pub mod lower;
pub use lower::{
    BulkKind, CompileCfg, CreditInfo, CreditSlots, CreditSpec, CreditTx, EmbedTx, GroupCtrl,
    GroupSlots, GroupTx, GuardCfg, HeadSlots, KaczSpec, Lowered, MatrixTx, Metric, MetricState,
    MhcCfg, Mom, NormTx, OptPlan, OptSpec, Post, ProxPolicy, PullMode, ReadoutPlan, SpecState,
    Spectral, StepPlan, StepShape, StepSlots, credit, emit, head_cols, inspect_credit, kacz,
    lower_boep, lower_model, lower_muon, lower_readout, mhc_site, moe_ops, nat, nat_chan, opt_ops,
    opt_sub, pisa, pull, readout, routed, step, tx, update,
};
