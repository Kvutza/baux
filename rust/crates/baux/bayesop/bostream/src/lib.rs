//! Streaming linear-attention and memory-bounded forward/backward lowering.

extern crate alloc;

pub use ::boexec::exec;

pub mod lower {
    pub mod stream;
    pub use ::bodense::lower::{ad, dense};
    pub use ::bolow::lower::{
        CreditSpec, HeadSlots, KaczSpec, Lowered, MhcCfg, OptSpec, PullMode, ReadoutPlan, StepPlan,
        StepShape, StepSlots, emit, kacz, low_model, lower_boep, lower_model, lower_muon,
        lower_readout, mhc_site, moe_ops, nat, nat_chan, opt_ops, opt_sub, pisa, pull, readout,
        routed, step, tx, update,
    };
}
pub use lower::stream;
