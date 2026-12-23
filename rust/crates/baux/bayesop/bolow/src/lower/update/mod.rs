//! Pure-functional (`#![no_std]`) stage-composed matrix optimizer state,
//! allocation, initialization, and unified batched step lowering (`update`).
mod polar;
mod policy;
mod slots;
mod step;
#[cfg(test)]
mod tests;
pub use polar::{
    CondState, KaczSlot, MatFlags, MatSlot, MetricState, MndSlots, OptSpec, SpecState, alloc_mat,
    init_cond,
};
pub use policy::{
    EmbedKind, EmbedOpt, ExpertOpt, GroupSpec, NormKind, NormOpt, embed_tag, norm_tag, opt_tag,
};
pub use step::emit_matstep;
