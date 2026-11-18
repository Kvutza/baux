#![allow(
    incomplete_features,
    internal_features,
    unexpected_cfgs,
    unsafe_op_in_unsafe_fn
)]

extern crate alloc;
extern crate self as baux;

#[cfg(feature = "simt")]
pub use baux_cuda_device::{
    BatchValue, FbtShape, FeedbackShape, KNN_K, MAX_DEPTH, MAX_HISTORY, MatmulShape, MoeShape,
    ObjectiveShape, PisaShape, RouteShape, RoutedTile, ScoreStats, THREADS, boep_kernels,
    fbt_model, trials,
};
pub use baux_opt::artifact;
pub use baux_semantics as semantics;
pub use cuda_core::{
    CudaContext, CudaEvent, CudaStream, DeviceBuffer, DeviceCopy, IntoResult, LaunchConfig1D,
    simt::LaunchConfig,
};

mod capture;
pub use capture::{CudaResult, device_target, target_name};
#[cfg(feature = "simt")]
pub(crate) use capture::{copy_prefix, cuda_error, read_prefix, timing_event};
#[cfg(feature = "simt")]
pub mod gemm;
mod graph;
#[cfg(feature = "simt")]
mod mhc4_probe;
#[cfg(feature = "simt")]
pub mod muon;
#[cfg(feature = "simt")]
pub mod neighbors;
#[cfg(feature = "simt")]
mod precision;
pub mod tile_exec;
pub mod tile_tune;

#[cfg(all(feature = "simt", feature = "native-flame"))]
pub mod flame;

#[cfg(feature = "simt")]
pub mod context;
#[cfg(feature = "simt")]
pub mod knn;
#[cfg(feature = "simt")]
mod model;
#[cfg(feature = "simt")]
mod prefill;
#[cfg(feature = "simt")]
pub use knn::turbo::RegionTicket;
#[cfg(feature = "simt")]
pub use knn::{
    BatchOutput, BatchSpec, CUVS_MAX_K, CatSnap, CudaIndex, CudaKnnMode, CudaScratch, DeviceDraw,
    DevicePosterior, DrawOutput, FencedProposal, KnnProfile, MorboCuda, MorboRegion, MorboSpec,
    PoolFamily, PoolKind, PoolMeta, PoolModifiers, PoolProblem, PoolReject, PoolScratch,
    PoolSelector, PosteriorOutput, PosteriorSpec, ProposalHost, RegionalBatch, RegionalCuda,
    RegionalSpec, TurboCuda, TurboMode, TurboSpec, WeightedOutput, WeightedSpec, eff_weights,
    local_radii, pack_mods, pool_family, region_box, select_pool, simulate_round, snap_rows,
};
#[cfg(feature = "simt")]
pub use model::diffusion_run::{check as diffusion_check, run as model_diffusion};
#[cfg(feature = "simt")]
pub use model::run::initialized_check;
#[cfg(feature = "simt")]
pub use model::run::{
    bench as generation_bench, check as model_check, generate as model_generate, mhc4_bench,
    mhc4_bo, run as model_run,
};
#[cfg(feature = "simt")]
pub use model::weights::proposal_check;
#[cfg(feature = "simt")]
pub use model::{FbtModel, GenerationOutput, ModelOutput, WaveProfile};
#[cfg(feature = "simt")]
pub use prefill::{FbtPrefill, FbtPrefillProfile, embed_parity, feedback_parity};
