//! Host facade over independent Buck targets. CUDA and extraction use lib.rs.
extern crate alloc;
extern crate self as baux;
pub use crate as semantics;
pub use semcore::{
    Real, abi, abi_record, half, key, metal_field, metal_kind, numerical, random, real, shape,
};
pub use semmisc::{
    arena, cut, dispatch, float, gaussian, graph, hazard, memory, muon, proposal, recurrence,
    tensor,
};
pub use semmodel::{context, mhc4, model, schedule};
pub use semopt::{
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
    WorldMismatchError, accept_bits, accept_candidate, accept_decision, affine, arm_seed,
    candidate_seed, categorical, contains_ball, contains_box, core, default_pool, joint_select,
    kernel_distance, krig, lean_kernels, legacy_seed, loo_point, loo_slice, maximin_idx, morbo,
    neighbor, optimizer, param_tree, pareto_dom, pool, portfolio, provenance, rbf_kernel,
    retain_mask, scale_prior, score_thompson, score_ucb, select_pareto, select_random, select_topk,
    settings, signed_coreset, splitmix64, stiefel, stream_word, surrogate, transaction,
    trust_region, tune_local, turbo_adapt, turbo_tolerance, ybounds,
};
pub mod autotune;
pub mod bayes_op;
pub mod compute;
pub mod hnet;
pub mod kernel;
pub mod profile;
