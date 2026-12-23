//! Pure functional FBIP strided views, disjoint partitions, sweep-line bitmap
//! TLSF arena planning, barrier-gated shared-memory packing, and shape anchors
//! (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Synthesizes four verified mechanisms:
//! - Sweep-line `(close < open)` event ordering, `256 B` alignment, copy-lane
//!   hazard isolation + holdback, and two-level segregated fit (TLSF) upgraded
//!   to `u64` L1/L2 bitmaps for strict `O(1)` alloc/free (Tinygrad
//!   `codegen/memory.py`, `runtime/support/memory.py`).
//! - Barrier-gated shared-memory liveness aliasing so threadgroup tiles only
//!   reuse storage after a workgroup barrier separates `last_use` from
//!   `next_def` (CubeCL `cubecl-opt/src/analyses/liveness.rs`).
//! - Extent-free `SpecializationBits` (`stride_one` + power-of-2 divisibility
//!   clamped to 16) and disjoint CTA partitions (`cutile-rs`).
//! - Exact integer-exponent `Anchor` shape bucketing avoiding `ln(2^k)/ln(2)`
//!   floating-point overshoot (CubeCL `tune/key/anchor.rs`).

mod plan;
#[cfg(test)]
mod tests;
mod tlsf;
mod view;

pub use plan::{ArenaLane, ArenaPlan, ArenaSlot, LiveSpan};
pub use view::{
    ARENA_ALIGN, BlockLayout, DisjointSplit, MAX_RANK, SpecBits, ViewSpec, anchor_size,
    matrix_bytes,
};
