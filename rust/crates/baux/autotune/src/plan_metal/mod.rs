//! Single-arena FBIP Apple Metal 4 executor (`MetalArena`) and manifest-locked
//! multi-kernel BAUX autotuner (`ManifestTuner` / `IrManifestTuner`).
//!
//! Backs every intermediate tensor inside ONE `StorageModeShared` Metal buffer
//! planned by `baux::semantics::arena::ArenaPlan::solve`, dispatches chained
//! kernels inside ONE command buffer and ONE compute command encoder with
//! in-pass `MTLBarrierScopeBuffers` barriers (zero host sync), and locks tuned
//! `TileSchedule` winners across `TuRBO-ENN`, `RAASP`, and 2-objective
//! `(p50, p99)` `MORBO` using extent-free `SpecBits` + `anchor_size` keys.
mod cache;
mod exec;
mod flat;
mod metal;
mod prof;
#[cfg(test)]
mod tests;
mod wire_sched;
pub use cache::{
    ArenaStep, CompiledKernel, KernelProfile, Metal, MetalArena, SlotRef, build_kernel, exec_arena,
};
#[cfg(test)]
use exec::fill_f32;
pub use exec::run_chain;
#[cfg(test)]
pub(crate) use exec::synth_bufs;
pub use metal::{
    IrManifestTuner, LockedSpec, ManifestTuner, SearchMode, spec_key, tune_plan, tune_spec,
};
pub use prof::tune_profiled;
pub use wire_sched::{encode_sched, parse_sched};
