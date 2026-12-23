//! Buck host semopt modules. CUDA and extraction use the same sources via
//! lib.rs.
extern crate alloc;
extern crate self as baux;
pub use crate as semantics;
pub use optimizer::{
    AcquisitionRule, Allocation, AllocationPolicy, AskPlan, BetterScore, ChainedObservation,
    ConeBound, DEFAULT_BETA, Dissimilarity, DistanceMetric, EvalReceipt, Evaluated, FitState,
    INITIAL_OBSERVATIONS, KRIG_MAX_K, KrigConfig, KrigKernel, KrigPred, LifecyclePhase, LocalKrig,
    LooStats, MAX_HISTORY, MetricKind, NeighborValueEstimator, NoTrustState, PairedImprovement,
    ParamFamily, ParamTree, PoolSampler, PoolSelection, PoolShape, Portfolio, Posterior,
    RadiusAction, RadiusController, RegionBatch, RegionController, RegionId, RegionPlan,
    RegionSlotState, RegionTicket, RegionalError, RegionalLedger, RestartCenterPolicy,
    RestartCenterSelection, RestartMemoryPolicy, RoundId, RoundPlan, SharingPolicy, SignedCoreset,
    SignedCoresetConfig, StepDecision, Surrogate, SurrogateMode, SurrogateSpec, TellDecision, TopK,
    TrustRegionController, TurboState, UncertaintyLaw, ValuePrediction, WarmupKind, WorldId,
    WorldMismatchError, accept_bits, accept_candidate, accept_decision, arm_seed, candidate_seed,
    contains_ball, contains_box, core, default_pool, joint_select, kernel_distance, krig,
    lean_kernels, legacy_seed, loo_point, loo_slice, maximin_idx, param_tree, pareto_dom,
    portfolio, provenance, rbf_kernel, retain_mask, scale_prior, score_thompson, score_ucb,
    select_pareto, select_random, select_topk, settings, signed_coreset, splitmix64, stream_word,
    surrogate, transaction, trust_region, tune_local, turbo_adapt, turbo_tolerance,
};
pub use semcore::{abi, half, key, numerical, random, real, shape};
pub mod affine;
pub mod categorical;
pub mod morbo;
pub mod neighbor;
pub mod optimizer;
pub mod pool;
pub mod stiefel;
pub mod ybounds;
