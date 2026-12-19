//! BO-EP SSA lowering and backend-agnostic FBIP linear-algebra execution.

extern crate alloc;

pub mod bayes_op {
    pub use semantics::bayes_op::{
        BlockOp, BoepConfig, ChainedSpec, ChartSpec, GraphSpec, HeadKind, LinearSpec, LrSchedule,
        MemoryBudget, ModelConfig, OpSpec, OpState, PisaTree, RmsSpec, RunReport, StageTimings,
        TokenCsr, Transport, TreeRot, YarnConfig, boep_model, cell_gate2d, cell_slope1d, charts,
        chunk_credit, mat_mul, mat_trans, model, ns_invert, pg_prec, polya_readout, protocol,
        schedule_eta, sigm, step_eta, to_bpb,
    };

    #[cfg(all(
        not(feature = "cuda-host"),
        not(feature = "cuda-device"),
        not(target_arch = "nvptx64")
    ))]
    pub use boexec::coord;
    pub use boexec::exec;

    pub mod lower {
        pub use bodense::dense;
        pub use bodense::dense::{
            AttnTables, EvalPlan, LinSlots, NormSlots, OptMode, ProxCfg, ProxPlan, ProxShape,
            ProxSlots, TrainCfg, TrainPlan, TrainSlots, canonical_train, lower_eval, lower_prox,
            lower_train,
        };
        pub use bolow::lower::{
            BulkKind, CompileCfg, CondState, CreditInfo, CreditSlots, CreditSpec, CreditTx,
            EmbedKind, EmbedOpt, EmbedTx, ExpertOpt, GroupCtrl, GroupSlots, GroupSpec, GroupTx,
            GuardCfg, HeadSlots, KaczSlot, KaczSpec, Lowered, MatSlot, MatrixTx, Metric,
            MetricState, Metrics, MhcCfg, MndSlots, Mom, NormKind, NormOpt, NormTx, OptPlan,
            OptSpec, Post, ProxPolicy, PullMode, ReadoutPlan, SpecState, Spectral, StepPlan,
            StepShape, StepSlots, TensorEntry, WeightStats, credit, emit, head_cols,
            inspect_credit, kacz, low_model, lower_boep, lower_model, lower_muon, lower_readout,
            mhc_site, moe_ops, nat, nat_chan, opt_ops, opt_sub, pisa, readout, routed, step, tx,
            update,
        };
        pub use bomhc::mhc;
        pub use bomhc::mhc::{DEFAULT_ROLIM, MhcPlan, lower_mhc};
        pub use bostream::stream;
        pub use bostream::stream::{StreamPlan, lower_stream};
    }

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
        AttnTables, BulkKind, CompileCfg, CreditInfo, CreditSlots, CreditTx, DEFAULT_ROLIM,
        EmbedKind, EmbedOpt, EmbedTx, EvalPlan, ExpertOpt, GroupCtrl, GroupSlots, GroupSpec,
        GroupTx, GuardCfg, HeadSlots, LinSlots, Lowered, MatrixTx, Metric, MetricState, Metrics,
        Mom, NormKind, NormOpt, NormSlots, NormTx, OptMode, OptPlan, Post, ProxCfg, ProxPlan,
        ProxPolicy, ProxShape, ProxSlots, PullMode, SpecState, Spectral, StepPlan, StepShape,
        StepSlots, TensorEntry, TrainCfg, TrainPlan, TrainSlots, WeightStats, canonical_train,
        inspect_credit, lower_boep, lower_eval, lower_model, lower_muon, lower_prox, lower_train,
    };
}

pub use bayes_op::{
    AttnTables, BlockOp, BoepConfig, BulkKind, ChainedSpec, ChartSpec, CompileCfg, CreditInfo,
    CreditSlots, CreditTx, DEFAULT_ROLIM, DUAL_DENSE, DUAL_RIDGE, DUAL_ROUTED, DUAL_STEPS,
    EmbedKind, EmbedOpt, EmbedTx, EvalPlan, ExpertOpt, GraphSpec, GroupCtrl, GroupSlots, GroupSpec,
    GroupTx, GuardCfg, HeadKind, HeadSlots, KaczBlockScratchRefs, KaczDims, LinSlots, LinearExec,
    LinearSpec, Lowered, LrSchedule, MatrixTx, MemoryBudget, Metric, MetricState, Metrics,
    ModelConfig, Mom, NormKind, NormOpt, NormSlots, NormTx, OpSpec, OpState, OptMode, OptPlan,
    PisaTree, Post, ProxCfg, ProxPlan, ProxPolicy, ProxShape, ProxSlots, PullMode, RmsSpec,
    RunReport, SpdScratchRefs, SpecState, Spectral, SpikeScratchRefs, SpikeStateRefs, StageTimings,
    StepGuard, StepPlan, StepShape, StepSlots, TensorEntry, TokenCsr, TrainCfg, TrainPlan,
    TrainSlots, Transport, TreeRot, WeightStats, YarnConfig, boep_model, canonical_train,
    cell_gate2d, cell_slope1d, charts, chunk_credit, exec, inspect_credit, kacz_blocks, kacz_dual,
    kacz_kalman, lower, lower_boep, lower_eval, lower_model, lower_muon, lower_prox, lower_train,
    mat_mul, mat_trans, model, ns_invert, pg_prec, polya_readout, protocol, schedule_eta, sigm,
    spd_step, spd_warm, spike_apply, spike_right, spike_warm, step_eta, to_bpb,
};
#[cfg(all(
    not(feature = "cuda-host"),
    not(feature = "cuda-device"),
    not(target_arch = "nvptx64")
))]
pub use bayes_op::{BoepCoord, COORD_DIM, CoordBounds, POOL_SIZE, coord};
