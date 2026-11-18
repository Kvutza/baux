use baux::semantics::neighbor::query::{Posterior, error_law, posterior_topk};
use baux::semantics::neighbor::{MetricKind, UncertaintyLaw, eval_metric};

pub const SCORE_THREADS: u32 = 32;
pub const MAX_METRICS: usize = 32;
pub const MOD_STIEFEL: u32 = 1 << 8;
pub const MOD_AFFINE: u32 = 1 << 9;
pub const MOD_MORBO: u32 = 1 << 10;
pub const MOD_CORR: u32 = 1 << 11;

#[derive(Clone, Copy)]
pub struct ModSlices<'a> {
    pub scales: &'a [f32],
    pub ybounds: &'a [f32],
    pub aff_a: &'a [f32],
    pub aff_b: &'a [f32],
    pub aff_c: &'a [f32],
    pub y_min: &'a [f32],
    pub y_max: &'a [f32],
    pub morbo_w: &'a [f32],
    pub stiefel: &'a [f32],
    pub local_scales: &'a [f32],
}

#[inline(always)]
pub fn unpack_mods(mods: &[f32], metrics: usize, history: usize) -> ModSlices<'_> {
    let m = metrics.max(1);
    let take = |start: usize, len: usize| -> &[f32] {
        if start < mods.len() {
            let end = (start + len).min(mods.len());
            &mods[start..end]
        } else {
            &[]
        }
    };
    let s_off = 9 * m;
    let l_off = s_off + m * m;
    ModSlices {
        scales: take(0, m),
        ybounds: take(m, 2 * m),
        aff_a: take(3 * m, m),
        aff_b: take(4 * m, m),
        aff_c: take(5 * m, m),
        y_min: take(6 * m, m),
        y_max: take(7 * m, m),
        morbo_w: take(8 * m, m),
        stiefel: take(s_off, m * m),
        local_scales: take(l_off, history),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn eval_law(
    law_code: u32,
    denom: f32,
    inv_denom: f32,
    weighted_noise: f32,
    sq_noise: f32,
    dist_var: f32,
    epistemic: f32,
    scale: f32,
) -> (f32, f32, f32) {
    match UncertaintyLaw::from_code(law_code) {
        UncertaintyLaw::InversePrecision => error_law::<{ UncertaintyLaw::InversePrecision }, f32>(
            denom,
            inv_denom,
            weighted_noise,
            sq_noise,
            dist_var,
            epistemic,
            scale,
        ),
        UncertaintyLaw::BiasVariance => error_law::<{ UncertaintyLaw::BiasVariance }, f32>(
            denom,
            inv_denom,
            weighted_noise,
            sq_noise,
            dist_var,
            epistemic,
            scale,
        ),
        UncertaintyLaw::Geometric => error_law::<{ UncertaintyLaw::Geometric }, f32>(
            denom,
            inv_denom,
            weighted_noise,
            sq_noise,
            dist_var,
            epistemic,
            scale,
        ),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn eval_topk(
    law_code: u32,
    topk: &[(f32, u32)],
    outcomes: &[f32],
    variances: Option<&[f32]>,
    epistemic: f32,
    aleatoric: f32,
    scale: f32,
    adaptive: bool,
) -> Posterior<f32> {
    match UncertaintyLaw::from_code(law_code) {
        UncertaintyLaw::InversePrecision => {
            posterior_topk::<{ UncertaintyLaw::InversePrecision }, f32>(
                topk, outcomes, variances, epistemic, aleatoric, scale, adaptive,
            )
        }
        UncertaintyLaw::BiasVariance => posterior_topk::<{ UncertaintyLaw::BiasVariance }, f32>(
            topk, outcomes, variances, epistemic, aleatoric, scale, adaptive,
        ),
        UncertaintyLaw::Geometric => posterior_topk::<{ UncertaintyLaw::Geometric }, f32>(
            topk, outcomes, variances, epistemic, aleatoric, scale, adaptive,
        ),
    }
}

#[inline(always)]
pub fn metric_pair(code: u32, sq_dist: f32, scale_a: f32, scale_b: f32) -> f32 {
    match MetricKind::from_code(code) {
        MetricKind::Euclidean => {
            eval_metric::<{ MetricKind::Euclidean }, f32>(sq_dist, scale_a, scale_b)
        }
        MetricKind::Conformal => {
            eval_metric::<{ MetricKind::Conformal }, f32>(sq_dist, scale_a, scale_b)
        }
        MetricKind::Hyperbolic => {
            eval_metric::<{ MetricKind::Hyperbolic }, f32>(sq_dist, scale_a, scale_b)
        }
        MetricKind::Wasserstein => {
            eval_metric::<{ MetricKind::Wasserstein }, f32>(sq_dist, scale_a, scale_b)
        }
    }
}
