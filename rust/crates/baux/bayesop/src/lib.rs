//! BO-EP SSA lowering and backend-agnostic FBIP linear-algebra execution.

extern crate alloc;

#[path = "bayes_op"]
pub mod bayes_op {
    pub use baux_semantics::bayes_op::*;

    #[cfg(all(
        not(feature = "cuda-host"),
        not(feature = "cuda-device"),
        not(target_arch = "nvptx64")
    ))]
    pub mod coord;
    pub mod exec;
    pub mod lower;

    #[cfg(all(
        not(feature = "cuda-host"),
        not(feature = "cuda-device"),
        not(target_arch = "nvptx64")
    ))]
    pub use coord::{BoepCoord, COORD_DIM, CoordBounds, POOL_SIZE};
    pub use exec::{
        DUAL_DENSE, DUAL_RIDGE, DUAL_ROUTED, DUAL_STEPS, KaczBlockScratchRefs, KaczDims,
        LinearExec, SpdScratchRefs, SpikeScratchRefs, SpikeStateRefs, StepGuard, kacz_blocks,
        kacz_dual, kacz_kalman, spd_step, spd_warm, spike_apply, spike_right, spike_warm,
    };
    pub use lower::{
        AttnTables, EvalPlan, HeadSlots, LinSlots, Lowered, Metrics, NormSlots, OptMode, ProxCfg,
        ProxPlan, ProxShape, ProxSlots, PullMode, StepPlan, StepShape, StepSlots, TensorEntry,
        TrainCfg, TrainPlan, TrainSlots, WeightStats, canonical_train, lower_boep, lower_eval,
        lower_graph, lower_model, lower_muon, lower_prox, lower_train,
    };
}

pub use bayes_op::*;
