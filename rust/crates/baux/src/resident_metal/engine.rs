//! Resident Apple Silicon Metal GPU optimizer engine implementing the unified
//! ask/tell/complete/cancel/fork/digest/freeze protocol over `RegionalSearch`,
//! `SearchState`, `ResidentMorbo`, and `DomainFrame`.

use std::sync::Arc;

use super::{DeviceRow, ObjectivePolicy, RegionalProposal, RegionalSearch};
use crate::config::{InitStrategy, OptimizerConfig, RegionalSearchSpec, ResidentEnnConfig};
use crate::coordinate::DomainFrame;
use crate::hash::Key;
use crate::optimizer::{EvaluationId, Telemetry};
use crate::proposal_distribution::ProposalDistribution;
use crate::scratch::ImLog;
use crate::trust_region::TRLengthConfig;
use crate::unified_mem::decode_half;

mod ask;
mod build;
mod control;
mod posterior;
mod spec;
mod tell;
mod wire;

pub use crate::unified_opt::encode_half;
pub use spec::{check_spec, make_enn, obj_obs};

const METAL_TAG: u8 = 0x4d;

pub(super) type ArmOutcome = (Vec<f64>, Option<Vec<f64>>);
pub(super) type WarmObservation = (Vec<u16>, Vec<f64>, Option<Vec<f64>>);

#[inline]
pub(super) fn unit_row(half: &[u16]) -> Vec<f64> {
    half.iter()
        .map(|&w| f64::from(decode_half(w)).clamp(0.0, 1.0))
        .collect()
}

#[inline]
pub(super) fn half_row(unit: &[f64]) -> Vec<u16> {
    unit.iter()
        .map(|&u| encode_half((u as f32).clamp(0.0, 1.0)))
        .collect()
}

/// Generate `count` stratified Latin Hypercube Design (`LHD`) rows in `[0,
/// 1]^D` encoded as IEEE FP16 words via `DelayedPool::Lhd`.
pub fn lhd_rows(seed: u64, count: usize, num_dim: usize) -> Vec<Vec<u16>> {
    let n = count.max(1);
    let key = Key::new(seed);
    let mut out = Vec::with_capacity(n);
    for cand in 0..n {
        out.push(
            (0..num_dim)
                .map(|j| crate::semantics::pool::lhd_half(key, cand, n, j))
                .collect(),
        );
    }
    out
}

pub(super) fn random_rows(seed: u64, count: usize, num_dim: usize) -> Vec<Vec<u16>> {
    let n = count.max(1);
    let d = num_dim.max(1);
    let lo = vec![0.0f32; d];
    let hi = vec![1.0f32; d];
    let key = Key::new(seed);
    let mut out = Vec::with_capacity(n);
    for cand in 0..n {
        let row: Vec<u16> = (0..num_dim)
            .map(|j| {
                let u = crate::semantics::pool::eval_uniform::<f32>(key, &lo, &hi, cand, j);
                encode_half(u.clamp(0.0, 1.0))
            })
            .collect();
        out.push(row);
    }
    out
}

#[inline]
pub(super) fn restart_seed(seed: u64, slot: usize, gen_seq: u64) -> u64 {
    crate::semantics::random::splitmix64(
        seed ^ ((slot as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ gen_seq.wrapping_mul(0xbf58_476d_1ce4_e5b9),
    )
}

#[inline]
pub(super) fn scalar_score(scores: &[f64]) -> f64 {
    scores.iter().copied().sum()
}

#[derive(Clone, Debug)]
pub(super) enum PendingGroup {
    Warmup {
        id: EvaluationId,
        half: Vec<u16>,
    },
    Replace {
        slot: usize,
        gseq: u64,
        id: EvaluationId,
        half: Vec<u16>,
    },
    Active {
        prop: Box<RegionalProposal>,
        dev_rows: Vec<DeviceRow>,
        ids: Vec<EvaluationId>,
        halves: Vec<Vec<u16>>,
        resolved: Vec<Option<ArmOutcome>>,
        cancelled: Vec<bool>,
    },
}

impl PendingGroup {
    pub(super) fn pending_ids(&self, out: &mut Vec<EvaluationId>) {
        match self {
            Self::Warmup { id, .. } | Self::Replace { id, .. } => out.push(*id),
            Self::Active {
                ids,
                resolved,
                cancelled,
                ..
            } => {
                for (i, &id) in ids.iter().enumerate() {
                    if resolved[i].is_none() && !cancelled[i] {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub(super) fn contains_id(&self, target: EvaluationId) -> bool {
        match self {
            Self::Warmup { id, .. } | Self::Replace { id, .. } => *id == target,
            Self::Active {
                ids,
                resolved,
                cancelled,
                ..
            } => ids
                .iter()
                .enumerate()
                .any(|(i, &id)| id == target && resolved[i].is_none() && !cancelled[i]),
        }
    }
}

/// Resident Apple Silicon Metal GPU optimizer engine with $O(1)$ `Arc` cloning.
#[derive(Clone)]
pub struct MetalEngine {
    domain: Arc<DomainFrame>,
    config: Arc<OptimizerConfig>,
    reg_spec: Arc<RegionalSearchSpec>,
    enn_res: ResidentEnnConfig,
    tr_cfg: TRLengthConfig,
    kernel: ProposalDistribution,
    single_state: bool,
    explicit_dist: bool,
    has_surr: bool,
    init_only: bool,
    identified: bool,
    init_kind: InitStrategy,
    warmup_goal: usize,
    base_cands: usize,
    default_arms: usize,
    seed: u64,
    step: u64,
    next_id: u64,
    policy: Option<ObjectivePolicy>,
    search: Option<RegionalSearch>,
    warm_buf: Arc<Vec<WarmObservation>>,
    restarts: Arc<Vec<(usize, u64)>>,
    slot_gen: Arc<Vec<u64>>,
    pending: Arc<Vec<PendingGroup>>,
    x_log: ImLog,
    y_log: ImLog,
    yvar_log: ImLog,
    best_idx: Option<usize>,
    best_val: f64,
    best_row: Arc<Vec<u16>>,
    telemetry: Telemetry,
}

impl std::fmt::Debug for MetalEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalEngine")
            .field("num_dim", &self.domain.num_dim())
            .field("obs_count", &self.x_log.nrows())
            .field("num_regions", &self.reg_spec.count)
            .field("step", &self.step)
            .finish()
    }
}
