//! Stateless perturbation samplers, ARD metric learning, coordinate manifolds,
//! Stiefel subspace contraction, Affine WLS/conformal calibration, and
//! `y_bounds` output warps for resident Apple Silicon Metal search.

use super::*;
use crate::candidates::CandidateSampler;
use crate::layout::MetricLearning;
use crate::metric_auto::AutoMetric;
use crate::proposal_distribution::CoordSystem;
use crate::y_bounds::{jac_inv, project_mu, warp_scalar};
use baux::semantics::affine::Affine;
use baux::semantics::stiefel::Stiefel;
use std::sync::Arc;

mod refresh;

/// Stateless candidate perturbation law evaluated inside the Metal shader.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidentSampler {
    /// 256-strip Ziggurat standard normal around incumbent (`SingleStateBo`
    /// default).
    #[default]
    Gaussian = 0,
    /// Rademacher `{-1, +1}` steps around incumbent.
    Rademacher = 1,
    /// Box-bounded uniform draw inside `[tr_lo, tr_hi]`.
    Uniform = 2,
    /// Box-bounded Random Axis-Aligned Subspace Perturbation (`RAASP`) in `[0,
    /// 1]^D`.
    Raasp = 3,
    /// Stateless Gray-code + Owen-scrambled Sobol sequence in `[tr_lo, tr_hi]`.
    Sobol = 4,
    /// Stratified Latin Hypercube Design (`LHD`) warmup over `[0, 1]^D`.
    Lhd = 5,
    /// Center-masked Sobol perturbation (`RAASP` mask + Owen-scrambled Sobol
    /// draw).
    SobolMasked = 6,
}

impl ResidentSampler {
    pub const fn shader(self) -> u32 {
        self as u32
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Gaussian => "independent_gaussian_ziggurat256_v1",
            Self::Rademacher => "independent_rademacher",
            Self::Uniform => "box_uniform",
            Self::Raasp => "box_raasp",
            Self::Sobol => "box_sobol_owen",
            Self::Lhd => "box_lhd",
            Self::SobolMasked => "box_sobol_masked",
        }
    }

    pub const fn from_distribution(dist: ProposalDistribution) -> Self {
        match dist {
            ProposalDistribution::Gaussian => Self::Gaussian,
            ProposalDistribution::Rademacher => Self::Rademacher,
        }
    }

    pub const fn from_sampler(sampler: CandidateSampler) -> Self {
        match sampler {
            CandidateSampler::Uniform => Self::Uniform,
            CandidateSampler::RAASP => Self::Raasp,
            CandidateSampler::Sobol => Self::Sobol,
        }
    }
}

/// Optional input/output manifold and surrogate transformation policy for
/// resident Metal search.
#[derive(Clone, Debug)]
pub struct ResidentManifold {
    pub scale_x: bool,
    pub metric_learning: MetricLearning,
    pub tied_dims: Vec<Vec<usize>>,
    pub unscaled_dims: Vec<usize>,
    /// `(dimension, num_categories)` for categorical dimensions embedded in
    /// `[0, 1]`.
    pub categories: Vec<(usize, usize)>,
    pub coord_system: CoordSystem,
    pub stiefel_rank: Option<usize>,
    pub calibrate_alpha: Option<f64>,
    /// Optional per-metric `(lower, upper)` bounds (`(-inf, +inf)` for
    /// unbounded).
    pub y_bounds: Option<Vec<(f64, f64)>>,
    pub noise_aware: bool,
    pub no_trust_region: bool,
}

impl Default for ResidentManifold {
    fn default() -> Self {
        Self {
            scale_x: false,
            metric_learning: MetricLearning::None,
            tied_dims: Vec::new(),
            unscaled_dims: Vec::new(),
            categories: Vec::new(),
            coord_system: CoordSystem::Cartesian,
            stiefel_rank: None,
            calibrate_alpha: None,
            y_bounds: None,
            noise_aware: true,
            no_trust_region: false,
        }
    }
}

#[derive(Clone)]
pub(super) struct ManifoldState {
    pub(super) config: ResidentManifold,
    pub(super) dim_meta: Vec<DimMeta>,
    pub(super) dim_meta_gpu: Arc<Buffer>,
    pub(super) auto_metric: Option<AutoMetric>,
    pub(super) affine: Option<Affine>,
    pub(super) stiefel: Option<Stiefel>,
}

impl std::fmt::Debug for ManifoldState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManifoldState")
            .field("config", &self.config)
            .field("dims", &self.dim_meta.len())
            .finish()
    }
}

pub(super) fn bounds_mode(bounds: (f64, f64)) -> (u32, f32, f32) {
    match (bounds.0.is_finite(), bounds.1.is_finite()) {
        (false, false) => (0, 0.0, 0.0),
        (true, false) => (1, bounds.0 as f32, 0.0),
        (false, true) => (2, 0.0, bounds.1 as f32),
        (true, true) => (3, bounds.0 as f32, bounds.1 as f32),
    }
}

pub(super) fn warp_observation(y: f32, var: f32, bounds: Option<(f64, f64)>) -> (f32, f32) {
    let Some((a, b)) = bounds else {
        return (y, var);
    };
    if !a.is_finite() && !b.is_finite() {
        return (y, var);
    }
    let projected = project_mu(f64::from(y), a, b);
    let z = warp_scalar(projected, a, b);
    let jac = jac_inv(z, a, b).max(1.0e-12);
    let z_var = f64::from(var) / (jac * jac);
    (z as f32, z_var as f32)
}

pub(super) fn coord_code(cs: CoordSystem) -> u32 {
    match cs {
        CoordSystem::Cartesian => 0,
        CoordSystem::Spherical => 1,
        CoordSystem::Polar => 2,
        CoordSystem::OriginSphere => 3,
    }
}

/// Build 32 direction numbers per dimension matching
/// `baux::semantics::pool::joe_kuo`.
pub(super) fn sobol_directions(dimensions: usize) -> Vec<u32> {
    let count = dimensions.max(1);
    let mut dirs = Vec::with_capacity(count * 32);
    for dim_idx in 0..count {
        dirs.extend_from_slice(&baux::semantics::pool::joe_kuo(dim_idx));
    }
    dirs
}

pub(super) fn decode_coord(bits: u16, fp16: bool) -> f64 {
    if fp16 {
        f64::from(crate::unified_mem::decode_half(bits))
    } else {
        f64::from(f32::from_bits(u32::from(bits) << 16))
    }
}

impl SearchState {
    /// Configure stateless perturbation sampler (`Gaussian`, `Rademacher`,
    /// `Uniform`, `Raasp`, `Sobol`, `SobolMasked`, `Lhd`), optional `num_pert`
    /// (defaulting to `min(20, D)` for `Raasp`/`SobolMasked`), and `[0, 1]^D`
    /// box clamping.
    pub fn configure_sampler(
        mut self,
        sampler: ResidentSampler,
        num_pert: Option<usize>,
        box_bounded: bool,
    ) -> Result<Self, String> {
        self.check_idle()?;
        self.sampler = sampler;
        self.box_bounded = box_bounded
            || matches!(
                sampler,
                ResidentSampler::Uniform
                    | ResidentSampler::Raasp
                    | ResidentSampler::Sobol
                    | ResidentSampler::SobolMasked
                    | ResidentSampler::Lhd
            );
        self.num_pert = num_pert
            .unwrap_or_else(|| {
                if matches!(
                    sampler,
                    ResidentSampler::Raasp | ResidentSampler::SobolMasked
                ) {
                    self.dimensions.clamp(1, 20)
                } else {
                    self.dimensions.max(1)
                }
            })
            .clamp(1, self.dimensions.max(1));
        if matches!(
            sampler,
            ResidentSampler::Sobol | ResidentSampler::SobolMasked
        ) && self.sobol_dirs_gpu.is_none()
        {
            let dirs = sobol_directions(self.dimensions);
            self.sobol_dirs_gpu = Some(Arc::new(self.runtime.buffer_with(&dirs)));
        }
        Ok(self)
    }

    /// Configure LHD warmup horizon (`lhd_points >= 1`).
    pub fn configure_lhd(mut self, points: usize) -> Result<Self, String> {
        self.check_idle()?;
        self.lhd_points = points.max(1) as u32;
        Ok(self)
    }

    /// Configure input/output manifold options (`scale_x`,
    /// `MetricLearning::Auto`, `tied_dims`, `unscaled_dims`, `categories`,
    /// `CoordSystem`, `stiefel_rank`, `calibrate_alpha`, `y_bounds`,
    /// `noise_aware`, `no_trust_region`).
    pub fn configure_manifold(mut self, manifold: ResidentManifold) -> Result<Self, String> {
        self.check_idle()?;
        if let Some(alpha) = manifold.calibrate_alpha
            && (!alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0)
        {
            return Err("calibrate_alpha must be in (0, 1)".into());
        }
        if let Some(bounds) = &manifold.y_bounds {
            for &(lo, hi) in bounds {
                if lo.is_nan() || hi.is_nan() || (lo.is_finite() && hi.is_finite() && lo >= hi) {
                    return Err(format!("invalid y_bounds ({lo}, {hi})"));
                }
            }
        }
        let base_weight = self
            .blocks
            .first()
            .map_or(1.0 / (self.dimensions.max(1) as f32), |b| b.weight);
        let mut dim_meta = vec![
            DimMeta {
                weight: base_weight,
                tr_half_scale: 1.0,
                tied_leader: u32::MAX,
                categories: 0,
            };
            self.dimensions
        ];
        for group in &manifold.tied_dims {
            if let Some(&leader) = group.first()
                && leader < self.dimensions
            {
                for &member in group {
                    if member < self.dimensions {
                        dim_meta[member].tied_leader = leader as u32;
                    }
                }
            }
        }
        for &(dim, cats) in &manifold.categories {
            if dim < self.dimensions && cats >= 2 {
                dim_meta[dim].categories = cats as u32;
            }
        }
        let fit_seed = self
            .fit_seed
            .unwrap_or_else(|| crate::hash::resolve_seed(None));
        self.fit_seed = Some(fit_seed);
        let auto_metric = if manifold.metric_learning == MetricLearning::Auto {
            let mut am = AutoMetric::new(
                self.dimensions.max(1),
                1,
                manifold.tied_dims.clone(),
                fit_seed ^ 0x4d45_5452_4943_u64,
            )
            .map_err(|e| e.to_string())?;
            if !manifold.unscaled_dims.is_empty() {
                am = am
                    .set_unscaled(manifold.unscaled_dims.clone())
                    .map_err(|e| e.to_string())?;
            }
            Some(am)
        } else {
            None
        };
        let dim_meta_gpu = Arc::new(self.runtime.buffer_with(&dim_meta));
        self.noise_aware = manifold.noise_aware;
        if manifold.no_trust_region {
            self.adapt_controller = false;
            self.box_bounded = true;
            self.length = 2.0;
        }
        self.manifold = Some(ManifoldState {
            config: manifold,
            dim_meta,
            dim_meta_gpu,
            auto_metric,
            affine: None,
            stiefel: None,
        });
        Ok(self)
    }

    pub(super) fn refresh_manifold(self) -> Result<Self, String> {
        refresh::run(self)
    }
}
