//! Unified cross-backend optimizer engine (`Cpu`, `Disk`, `Metal`, `Cuda`),
//! compile-time typestate handles, and flow combinators.

pub mod flow;
pub mod pipeline;
pub mod typestate;
pub mod unified_opt;

pub use baux::codec::encode_half;
pub use flow::{ScanOutcome, pmap_branches, scan_step};
pub use pipeline::{
    AcqStage, Active, AnyBackend, CpuBackend, CudaBackend, DesignPipe, Fitted, InitStage,
    MetalBackend, ModelStage, OptBackend, Pending, PerturbStage, Pipeline, ProposalTicket, Ready,
    StepTrace, SurrogatePipe, TypedOptimizer, TypedSurrogate, Unfitted, Warmup,
};
pub use unified_opt::UnifiedEngine;
