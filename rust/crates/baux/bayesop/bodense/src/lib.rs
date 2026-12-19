//! Dense BO-EP forward/backward lowering.

extern crate alloc;

pub use ::boexec::exec;

pub mod lower {
    pub mod ad;
    pub mod blocks;
    pub mod dense;
    pub use ::bolow::lower::{
        CreditInfo, CreditSlots, CreditSpec, GroupSlots, HeadSlots, KaczSpec, Lowered, MhcCfg,
        OptSpec, PullMode, ReadoutPlan, StepPlan, StepShape, StepSlots, credit, emit, head_cols,
        inspect_credit, kacz, low_model, lower_boep, lower_model, lower_muon, lower_readout,
        mhc_site, moe_ops, nat, nat_chan, opt_ops, opt_sub, pisa, pull, readout, routed, step, tx,
        update,
    };
}
pub use lower::dense;
