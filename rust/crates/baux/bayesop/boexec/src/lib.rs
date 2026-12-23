//! Backend-agnostic FBIP linear-algebra execution and BO-EP hyperparameter
//! coordinator.

extern crate alloc;

pub use semantics::bayes_op::protocol;

#[cfg(all(
    not(feature = "cuda-host"),
    not(feature = "cuda-device"),
    not(target_arch = "nvptx64")
))]
pub mod coord;
pub mod exec;

#[cfg(all(
    not(feature = "cuda-host"),
    not(feature = "cuda-device"),
    not(target_arch = "nvptx64")
))]
pub use coord::{BoepCoord, COORD_DIM, CoordBounds, POOL_SIZE};
pub use exec::{
    DUAL_DENSE, DUAL_RIDGE, DUAL_ROUTED, DUAL_STEPS, KaczBlockScratchRefs, KaczDims, LinearExec,
    SpdScratchRefs, SpikeScratchRefs, SpikeStateRefs, StepGuard, kacz_blocks, kacz_dual,
    kacz_kalman, spd_step, spd_warm, spike_apply, spike_right, spike_warm,
};
