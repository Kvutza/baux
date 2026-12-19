//! Core neighbor-surrogate optimization algorithms in Rust.
//!
//! This crate owns the optimizer semantics shared by the Python API and the
//! accelerator backends.

extern crate alloc;
extern crate self as baux;

pub use optcore::acquisition;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod apple_gpu;
pub use ::artifact;
pub use ::artifact::wire_json;
pub use ::bo::bo as irbo;
pub use ::msl::metal as irmsl;
pub use ::uop::uop as iruop;
pub mod backend;
pub use ::index as neighbor_index;
pub use baux::semantics::optimizer::SurrogateSpec;
pub mod candidates;
pub(crate) use optcore::candidates_fast;
// Compile and execute the backend-independent CUDA mHC4 controller tests on
// Metal development hosts too. CUDA device kernels remain NVIDIA-only, while
// streams, posterior updates, ENN fitting, acceptance, and radius trajectories
// are verified in the ordinary cross-backend test suite.
pub mod capability;
pub use optcore::checkpoint;
#[doc(hidden)]
pub mod codec;
pub mod config;
pub use optcore::coord_space;
pub use optcore::coordinate;
pub mod device;
pub mod device_posterior;
pub use baux::semantics::context;
#[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
pub mod disk_bpann;
pub use leaf::distance;
pub use leaf::error;
pub use optcore::draw;
pub mod experimental;
#[cfg(feature = "extraction")]
pub mod extraction;
pub use optcore::file_config;
pub mod fit;
pub mod fitter;
pub use optcore::forward_program;
pub use optcore::hash;
pub use optcore::hypervolume;
pub use optcore::incumbent_tracker;
pub mod index;
pub mod knn;
pub mod layout;
pub mod metric_auto;
use leaf::metric_sobol;
pub use optcore::metric_loo;
#[cfg(test)]
pub(crate) use optcore::metric_rng;
pub(crate) use optcore::metric_rows;
pub use optcore::metric_weights;
pub mod model;
pub use optcore::morbo;
pub use optcore::ndtri;
pub use optcore::objective_observation;
pub mod optimizer;
pub mod optimizer_config;
use leaf::optimizer_dispatch;
pub(crate) use optcore::optimizer_mu;
pub use optcore::params;
#[cfg(target_os = "macos")]
pub use portable;
pub mod posterior;
pub mod prelude;
pub mod presets;
pub use ::semantics;
pub use ::semantics::{abi_record, metal_field, metal_kind};
pub use leaf::quantization;
pub use optcore::enn_math;
pub use optcore::procedural_pool;
pub use optcore::proposal_distribution;
pub use optcore::response_observation;
pub use optcore::scratch;
pub use optcore::sense;
#[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
pub mod shm_slab;
#[doc(hidden)]
pub use optcore::snapshot_io;
pub use optcore::stats;
pub mod strategy;
pub mod surrogate;
pub use optcore::surrogate_api;
#[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
pub mod tensor_store;
pub use optcore::ticket;
pub mod traits;
pub mod trials;
pub use optcore::trust_region;
pub mod unified_mem;
pub mod webgpu;
pub use leaf::weights;
pub use optcore::y_bounds;

#[cfg(test)]
pub(crate) mod fixtures;

pub use acquisition::{
    AcquisitionError, ParetoAcquisition, RandomAcquisition, ThompsonAcquisition, UCBAcquisition,
};
#[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
pub use backend::DiskBpannEnnBackend;
pub use backend::{EnnBackend, EnnStorage, InMemoryEnnBackend};
pub use candidates::{
    CandidateRV, CandidateSampler, draw_turbo, from_unit, generate_candidates, generate_lhd,
    generate_uniform, perturb_candidates, sobol_masked, sobol_sequence, to_unit,
};
pub use capability::{
    Backend, Capability, Operation, Support, backends, matrix, operations, support,
};
pub use config::{
    DataRecipe, DeviceEnnConfig, Dissimilarity, DistanceMetric, ExperimentKind, ExperimentSpec,
    ModelArchitecture, ObjectiveReference, TrustRegionKind,
};
pub use coord_space::{CoordPoint, Coords, DomainSpace, OwnedCoords, UnitSpace};
pub use coordinate::DomainFrame;
pub use device::{Device, DeviceMemory};
pub use device_posterior::{Posterior, PosteriorDraw};
pub use draw::{Candidates, ConditionalDraw, DrawInternals, NeighborData};
pub use error::{ENNError, EPS_VAR};
pub use file_config::{
    BpannConfig, Config, ConfigFile, IndexConfig, TreeConfig, bpann_config, config_path,
    index_config,
};
pub use neighbor_index::BpannTuning;

/// Load the configuration from the active path (`~/.baux/config.toml`).
pub fn load_config() -> Result<ConfigFile, String> {
    Config::new().load()
}
pub use enn_math::{argmax_tie, pareto2d_max, sobol_indices, standardize_y};
pub use fit::{row_loglik, subsample_loglik, subsample_model};
pub use fitter::{ENNFitter, fit_model};
pub use hash::{
    AffineKey, Key, Prng, auto_seed, domain_prng, domain_seed, normal_hash, prng, resolve_seed,
    splitmix_f32, splitmix64, stream_prng, stream_seed, tune_seed,
};
pub use hypervolume::{hypervolume_max, hypervolume2d_max};
pub use incumbent_tracker::{
    GenericTracker, IncumbentTracker, MaxTracker, MinTracker, TargetTracker,
};
pub use index::{ENNIndex, Index, IndexDriver, IndexError, IndexKind};
pub use layout::EnnLayout;
pub use metric_auto::MetricLearner;
pub use model::ENN;
pub use model::{EnnIndexAccess, EnnRowAccess, ModelOptions};
pub use morbo::{MorboTRSettings, MorboTrustRegion, Rescalarize};
pub use ndtri::{ndtri, z_crit};
pub use objective_observation::ConstObservation;
pub use optimizer::obs_access::ObsAccess;
pub use optimizer::{BayesOptimizer, Telemetry};
pub use optimizer_config::{
    AcquisitionConfig, CandidateConfig, InitStrategy, LookaheadSpec, OptimizerConfig,
    SurrogateConfig, lhd_only, turbo_coreset, turbo_enn, turbo_krig, turbo_zero,
};
pub use params::{ENNNormal, ENNParams, ParamsError, PosteriorFlags};
pub use posterior::{Pool, TopK, WeightedPosteriorData, compute_internals, conditional_internals};
pub use presets::{coreset_optimizer, create_lhd, create_optimizer, enn_optimizer, krig_optimizer};
pub use proposal_distribution::{CoordSystem, ProposalDistribution, ProposalKernel};
pub use scratch::{AlignedBuffer, CacheLine};
pub use semantics::affine::Affine;
pub use semantics::categorical::{CatEncoding, CatSpec};
pub use semantics::stiefel::Stiefel;
pub use sense::{
    BetterScore, EvalId, Lexicographic, Maximize, Minimize, ObjectiveSense, ObsId, RegionId, Sense,
    Target,
};
pub use stats::WeightedStats;
pub use strategy::Strategy;
pub use surrogate::{
    ConeBound, ENNSurrogate, ENNSurrogateConfig, KrigConfig, KrigKernel, KrigSurrogate,
    MetricLearning, SignedCoreset, SignedCoresetConfig, SignedCoresetSurrogate, Surrogate,
    SurrogateKind, SurrogatePrediction,
};
pub use surrogate_api::{LengthscaleProvider, ObservationView, Predictor};
pub use traits::PosteriorComputation;
pub use trust_region::{
    NoTrustRegion, TRLengthConfig, TrustRegionConfig, TrustRegionError, TurboTrustRegion,
};
pub use y_bounds::OutputTransform;
