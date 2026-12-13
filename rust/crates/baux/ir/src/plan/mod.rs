//! Algorithm-agnostic pure SSA execution plan (`ExecPlan` / `CompiledPlan`)
//! connecting 3-lane TLSF arena planning (`arena`) with intra-epoch memory
//! hazard verification (`hazard`) (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Enforces four compile-time invariants without runtime allocation or
//! interior mutability:
//! - Bounds, SSA well-formedness, and strict single-use linearity for in-place
//!   persistent buffer updates (`Ownership::Linear`).
//! - Intra-epoch RAW/WAR/WAW hazard checking across persistent roots and
//!   per-lane scratch arena byte spans (`baux_semantics::hazard::flush`).
//! - Automatic scratch liveness extraction and 3-lane `O(1)` bitmap-TLSF arena
//!   planning (`Compute`, `Copy`, `Collective`) with disjointness verification.
//! - Extent-free kernel cache keys (`StepKey`) derived from `SpecBits` and
//!   power-of-two `anchor_size` buckets.
mod builder;
mod dag;
mod liveness;
#[cfg(test)]
mod tests;
mod wave;
pub use builder::{
    CompiledPlan, ExecPlan, Ownership, PlanBuilder, PlanOp, PlanStep, StepKey, ValDesc, ValId,
};
pub use dag::{CollectiveOp, Sharding};
