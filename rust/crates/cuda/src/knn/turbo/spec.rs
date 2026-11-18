use std::sync::Arc;

use baux::semantics::key::Key;
use baux::semantics::neighbor::{DistanceMetric, MetricKind, RadiiTable, UncertaintyLaw, ard_dist};
use baux::semantics::optimizer::surrogate::AcquisitionRule;
use baux::semantics::optimizer::trust_region::{
    PoolSampler, RoundPlan, SurrogateMode, WarmupKind, default_pool,
};
use baux::semantics::ybounds::{is_identity, warp_checked, warp_var};

use crate::capture::CudaResult;
use crate::knn::pool::PoolModifiers;
use crate::knn::{CudaIndex, CudaScratch};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TurboMode {
    #[default]
    TurboEnn,
    TurboZero,
    LhdOnly,
    SingleBo,
}

#[derive(Clone, Debug)]
pub struct TurboSpec {
    pub seed: u64,
    pub num_dim: usize,
    pub num_candidates: usize,
    pub num_arms: usize,
    pub warmup_obs: usize,
    pub warmup_kind: WarmupKind,
    pub sampler: PoolSampler,
    pub mode: TurboMode,
    pub neighbors: usize,
    pub epistemic: f32,
    pub aleatoric: f32,
    pub y_scale: f32,
    pub metric: DistanceMetric,
    pub law: UncertaintyLaw,
    pub noise_aware: bool,
    pub acquisition: AcquisitionRule,
    pub initial_len: f64,
    pub min_len: f64,
    pub max_len: f64,
    pub failure_tol: Option<usize>,
    pub mods: PoolModifiers,
}

impl TurboSpec {
    pub fn for_dims(seed: u64, num_dim: usize) -> Self {
        let dims = num_dim.max(1);
        Self {
            seed,
            num_dim: dims,
            num_candidates: default_pool(dims),
            num_arms: 1,
            warmup_obs: (2 * dims).clamp(4, 32),
            warmup_kind: WarmupKind::Lhd,
            sampler: PoolSampler::Raasp {
                prob: RoundPlan::raasp_prob(dims),
            },
            mode: TurboMode::TurboEnn,
            neighbors: 16,
            epistemic: 0.05,
            aleatoric: 0.05,
            y_scale: 1.0,
            metric: DistanceMetric::Euclidean,
            law: UncertaintyLaw::InversePrecision,
            noise_aware: false,
            acquisition: AcquisitionRule::default(),
            initial_len: 0.8,
            min_len: 0.5_f64.powi(7),
            max_len: 1.6,
            failure_tol: None,
            mods: PoolModifiers::default(),
        }
    }

    pub fn surrogate_mode(&self) -> SurrogateMode {
        match self.mode {
            TurboMode::TurboZero | TurboMode::LhdOnly => SurrogateMode::NoSurrogate,
            TurboMode::SingleBo => SurrogateMode::Enn {
                neighbors: 1,
                epistemic: self.epistemic,
                aleatoric: self.aleatoric,
                scale: self.y_scale,
                metric: MetricKind::from_metric(self.metric),
                law: self.law,
                noise_aware: self.noise_aware,
            },
            TurboMode::TurboEnn => SurrogateMode::Enn {
                neighbors: self.neighbors.max(1),
                epistemic: self.epistemic,
                aleatoric: self.aleatoric,
                scale: self.y_scale,
                metric: MetricKind::from_metric(self.metric),
                law: self.law,
                noise_aware: self.noise_aware,
            },
        }
    }

    pub fn scale_k(&self) -> usize {
        match self.metric {
            DistanceMetric::Euclidean => self.neighbors.max(1),
            DistanceMetric::Conformal { local_k }
            | DistanceMetric::Hyperbolic { local_k }
            | DistanceMetric::Wasserstein { local_k } => local_k.max(1),
        }
    }
}

pub(super) fn fold_acq(rule: AcquisitionRule, key: Key) -> AcquisitionRule {
    match rule {
        AcquisitionRule::Ucb { beta } => AcquisitionRule::Ucb { beta },
        AcquisitionRule::Thompson { .. } => AcquisitionRule::Thompson {
            seed: key.fold(0x7468_6f6d).seed(),
        },
        AcquisitionRule::Pareto { .. } => AcquisitionRule::Pareto {
            seed: key.fold(0x7061_7265).seed(),
        },
        AcquisitionRule::Random { .. } => AcquisitionRule::Random {
            seed: key.fold(0x7261_6e64).seed(),
        },
    }
}

pub(super) fn step_warmup(kind: WarmupKind, step: u32, cands: usize) -> WarmupKind {
    match kind {
        WarmupKind::Sobol { base_idx } => WarmupKind::Sobol {
            base_idx: base_idx.wrapping_add(step.wrapping_mul(cands as u32)),
        },
        other => other,
    }
}

pub(super) fn step_sampler(sampler: PoolSampler, step: u32, cands: usize) -> PoolSampler {
    let shift = step.wrapping_mul(cands as u32);
    match sampler {
        PoolSampler::Sobol { base_idx } => PoolSampler::Sobol {
            base_idx: base_idx.wrapping_add(shift),
        },
        PoolSampler::SobolMasked { base_idx, prob } => PoolSampler::SobolMasked {
            base_idx: base_idx.wrapping_add(shift),
            prob,
        },
        other => other,
    }
}

pub(super) fn warp_outcome(
    raw_y: f32,
    raw_v: Option<f32>,
    yb: Option<&[[f32; 2]]>,
) -> CudaResult<(f32, f32)> {
    let Some(bounds) = yb.filter(|b| !b.is_empty() && !is_identity(b)) else {
        return Ok((raw_y, raw_v.unwrap_or(0.0).max(0.0)));
    };
    let [lo, hi] = bounds[0];
    let z = warp_checked(raw_y, lo, hi)
        .ok_or_else(|| format!("outcome {raw_y} lies outside open y_bounds ({lo}, {hi})"))?;
    let zv = match raw_v {
        Some(v) => warp_var(raw_y, v.max(0.0), lo, hi)
            .ok_or_else(|| "non-finite warped observation variance".to_string())?,
        None => 0.0,
    };
    Ok((z, zv))
}

pub(super) fn clone_gpu(
    pair: &Option<(CudaIndex, Option<CudaScratch>)>,
) -> Option<(CudaIndex, Option<CudaScratch>)> {
    pair.as_ref().map(|(idx, _)| (idx.clone(), None))
}

pub(super) fn ensure_scratch<'a>(
    pair: &'a mut (CudaIndex, Option<CudaScratch>),
) -> CudaResult<(&'a CudaIndex, &'a mut CudaScratch)> {
    if pair.1.is_none() {
        pair.1 = Some(pair.0.new_scratch()?);
    }
    Ok((&pair.0, pair.1.as_mut().expect("initialized scratch")))
}

pub(super) fn push_reals(buf: &mut Vec<u8>, vals: &[f32]) {
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        buf.extend_from_slice(&bits.to_le_bytes());
    }
}

#[derive(Clone, Debug)]
pub(super) struct RadiiCache {
    table: RadiiTable,
    weights: Vec<f32>,
}

impl RadiiCache {
    pub(super) fn sync(
        slot: &mut Option<Arc<Self>>,
        rows: &[f32],
        count: usize,
        dims: usize,
        weights: &[f32],
        k: usize,
    ) -> Vec<f32> {
        if count == 0 || dims == 0 {
            *slot = None;
            return Vec::new();
        }
        let k_cap = k.clamp(1, baux_cuda_device::KNN_K);
        let next = match slot.as_deref() {
            Some(prev)
                if prev.table.k == k_cap
                    && prev.weights.as_slice() == weights
                    && prev.table.rows <= count =>
            {
                let added = count - prev.table.rows;
                if added == 0 {
                    return prev.table.radii();
                }
                let table = prev.table.extend(added, |i, j| {
                    ard_dist::<f32>(
                        &rows[i * dims..(i + 1) * dims],
                        &rows[j * dims..(j + 1) * dims],
                        weights,
                    )
                });
                Self {
                    table,
                    weights: prev.weights.clone(),
                }
            }
            _ => {
                let table = RadiiTable::build(count, k_cap, |i, j| {
                    ard_dist::<f32>(
                        &rows[i * dims..(i + 1) * dims],
                        &rows[j * dims..(j + 1) * dims],
                        weights,
                    )
                });
                Self {
                    table,
                    weights: weights.to_vec(),
                }
            }
        };
        let out = next.table.radii();
        *slot = Some(Arc::new(next));
        out
    }
}
