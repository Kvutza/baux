//! Pure-functional (`#![no_std]`) algebraic matrix optimizer state, allocation,
//! initialization, and unified batched step lowering (`update`).
//!
//! Disentangles matrix parameter conditioning (`CondState`), credit-assignment
//! forward-operator identification (`KaczSlot`), and architecture lowering
//! (`lower_ir`, `lower_mhc`, `lower_stream`, `mhc_site`):
//! - Illegal optimizer buffer combinations are unrepresentable (`CondState`).
//! - Single-matrix (`matrices = 1`) and batched MoE stacks (`matrices = E`)
//!   share one descriptor (`MatSlot`), one allocator (`alloc_mat`), one
//!   initializer (`init_cond`), and one step emitter (`emit_matstep`).
//! - All persistent state transitions preserve compile-time FBIP linear
//!   ownership (`Ownership::Linear`).
mod polar;
mod slots;
mod step;
#[cfg(test)]
mod tests;
pub use polar::{CondState, KaczSlot, MatSlot, MndSlots, OptSpec};
pub(crate) use polar::{MatFlags, alloc_mat, init_cond};
pub(crate) use step::emit_matstep;
