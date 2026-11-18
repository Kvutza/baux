use baux::semantics::Real;
use baux::semantics::abi::{self, SelectHeader};
use baux::semantics::affine::map_point;
use baux::semantics::key::Key;
use baux::semantics::morbo::chebyshev;
use baux::semantics::neighbor::query::neighbor_weight;
use baux::semantics::neighbor::{MetricKind, TopK};
use baux::semantics::optimizer::surrogate::{score_thompson, score_ucb};
use baux::semantics::optimizer::trust_region::arm_seed;
use baux::semantics::random::normal_metric;
use baux::semantics::stiefel::contract_row;
use baux::semantics::ybounds::natural_point;

use super::mods::{self, MAX_METRICS, ModSlices};
use crate::knn::KNN_K;

struct CandPost {
    mu: [f32; MAX_METRICS],
    tot: [f32; MAX_METRICS],
    epi: [f32; MAX_METRICS],
    ale: [f32; MAX_METRICS],
    count: u32,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn corr_draw(
    pairs: &[(f32, u32)],
    variances: Option<&[f32]>,
    epistemic: f32,
    aleatoric: f32,
    scale: f32,
    mean: f32,
    se_epi: f32,
    seed: u64,
    metric: usize,
) -> f32 {
    if pairs.is_empty() {
        return mean + se_epi.max(0.0) * (normal_metric(seed, 0, metric) as f32);
    }
    let scale_sq = (scale * scale).max(f32::NOISE_FLOOR);
    let mut denom = 0.0_f32;
    for &(dist, idx) in pairs {
        let yv = variances
            .and_then(|v| v.get(idx as usize))
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        denom += neighbor_weight::<f32>(dist, epistemic, aleatoric + yv / scale_sq, 0.0);
    }
    let inv = 1.0 / denom.max(f32::NOISE_FLOOR);
    let mut weighted = 0.0_f32;
    let mut sq_sum = 0.0_f32;
    for &(dist, idx) in pairs {
        let yv = variances
            .and_then(|v| v.get(idx as usize))
            .copied()
            .unwrap_or(0.0)
            .max(0.0);
        let nw = neighbor_weight::<f32>(dist, epistemic, aleatoric + yv / scale_sq, 0.0) * inv;
        let z = normal_metric(seed, i64::from(idx), metric) as f32;
        weighted += nw * z;
        sq_sum += nw * nw;
    }
    mean + se_epi.max(0.0) * (weighted / sq_sum.sqrt().max(f32::NOISE_FLOOR))
}

#[inline(always)]
fn build_pairs(
    raw_dists: &[f32],
    raw_idxs: &[u32],
    local_scales: &[f32],
    header: &SelectHeader,
    scan_k: usize,
    used_k: usize,
    pairs: &mut [(f32, u32); KNN_K],
) -> usize {
    if MetricKind::from_code(header.distance_metric) == MetricKind::Euclidean {
        for r in 0..used_k {
            pairs[r] = (raw_dists[r], raw_idxs[r]);
        }
        return used_k;
    }
    let s_idx = (header.scale_neighbors.saturating_sub(1) as usize).min(scan_k - 1);
    let s_q = raw_dists[s_idx].max(f32::NOISE_FLOOR).sqrt();
    let mut tk = TopK::<f32, KNN_K>::new(used_k);
    for r in 0..scan_k {
        let row = raw_idxs[r] as usize;
        let s_h = local_scales
            .get(row)
            .copied()
            .unwrap_or(1.0)
            .max(f32::NOISE_FLOOR)
            .sqrt();
        let d = mods::metric_pair(header.distance_metric, raw_dists[r], s_q, s_h);
        tk = tk.push(d, raw_idxs[r]);
    }
    let s = tk.as_slice();
    pairs[..s.len()].copy_from_slice(s);
    s.len()
}

#[inline(always)]
fn var_col<'a>(
    variances: &'a [f32],
    header: &SelectHeader,
    m: usize,
    hist: usize,
) -> Option<&'a [f32]> {
    if header.has_yvar != 0 && variances.len() >= (m + 1) * hist {
        Some(&variances[m * hist..(m + 1) * hist])
    } else {
        None
    }
}

#[inline(always)]
fn eval_metrics(
    pairs: &[(f32, u32)],
    outcomes: &[f32],
    variances: &[f32],
    ms: &ModSlices<'_>,
    header: &SelectHeader,
    m_cnt: usize,
    hist: usize,
) -> CandPost {
    let mut out = CandPost {
        mu: [0.0_f32; MAX_METRICS],
        tot: [0.0_f32; MAX_METRICS],
        epi: [0.0_f32; MAX_METRICS],
        ale: [0.0_f32; MAX_METRICS],
        count: 0,
    };
    for m in 0..m_cnt {
        let y_start = m * hist;
        let y_end = ((m + 1) * hist).min(outcomes.len());
        let y_col = if y_start < y_end {
            &outcomes[y_start..y_end]
        } else {
            &[]
        };
        let v_col = var_col(variances, header, m, hist);
        let scale_m = ms.scales.get(m).copied().unwrap_or(header.y_scale);
        let post = mods::eval_topk(
            header.uncertainty_law,
            pairs,
            y_col,
            v_col,
            header.epistemic_scale,
            header.aleatoric_scale,
            scale_m,
            header.adaptive_k != 0,
        );
        if m == 0 {
            out.count = post.count as u32;
        }
        let (mu, tot, epi, ale) = if header.has_ybounds != 0 && ms.ybounds.len() >= 2 * (m + 1) {
            natural_point::<f32>(
                post.mu,
                post.se_total,
                post.se_epi,
                post.se_ale,
                ms.ybounds[2 * m],
                ms.ybounds[2 * m + 1],
            )
        } else {
            (post.mu, post.se_total, post.se_epi, post.se_ale)
        };
        out.mu[m] = mu;
        out.tot[m] = tot;
        out.epi[m] = epi;
        out.ale[m] = ale;
    }
    out
}

#[inline(always)]
fn apply_transforms(post: &mut CandPost, ms: &ModSlices<'_>, header: &SelectHeader, m_cnt: usize) {
    if (header.mode & mods::MOD_STIEFEL) != 0 && m_cnt > 1 && ms.stiefel.len() >= m_cnt * m_cnt {
        let mut mu_tmp = [0.0_f32; MAX_METRICS];
        let mut epi_tmp = [0.0_f32; MAX_METRICS];
        contract_row::<f32>(
            &ms.stiefel[..m_cnt * m_cnt],
            m_cnt,
            &post.mu[..m_cnt],
            &post.epi[..m_cnt],
            &mut mu_tmp[..m_cnt],
            &mut epi_tmp[..m_cnt],
        );
        for m in 0..m_cnt {
            post.mu[m] = mu_tmp[m];
            post.epi[m] = epi_tmp[m];
            post.tot[m] = (epi_tmp[m] * epi_tmp[m] + post.ale[m] * post.ale[m]).sqrt();
        }
    }
    if (header.mode & mods::MOD_AFFINE) != 0 {
        for m in 0..m_cnt {
            let a = ms.aff_a.get(m).copied().unwrap_or(0.0);
            let b = ms.aff_b.get(m).copied().unwrap_or(1.0);
            let c = ms.aff_c.get(m).copied().unwrap_or(1.0);
            let (m2, e2) = map_point::<f32>(a, b, c, post.mu[m], post.epi[m]);
            let (_, t2) = map_point::<f32>(a, b, c, post.mu[m], post.tot[m]);
            let (_, a2) = map_point::<f32>(0.0, 1.0, c, 0.0, post.ale[m]);
            post.mu[m] = m2;
            post.epi[m] = e2;
            post.tot[m] = t2;
            post.ale[m] = a2;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn thompson_arms(
    cand: usize,
    pairs: &[(f32, u32)],
    variances: &[f32],
    post: &CandPost,
    ms: &ModSlices<'_>,
    header: &SelectHeader,
    m_cnt: usize,
    hist: usize,
    arm_scores: &mut [f32],
) {
    let is_morbo = (header.mode & mods::MOD_MORBO) != 0 && m_cnt > 1 && ms.morbo_w.len() >= m_cnt;
    let use_corr = (header.mode & mods::MOD_CORR) != 0;
    for (arm, dst) in arm_scores.iter_mut().enumerate() {
        let a_seed = arm_seed(header.acq_seed, arm as u32);
        if is_morbo {
            let mut draws = [0.0_f32; MAX_METRICS];
            for m in 0..m_cnt {
                let scale_m = ms.scales.get(m).copied().unwrap_or(header.y_scale);
                draws[m] = if use_corr {
                    corr_draw(
                        pairs,
                        var_col(variances, header, m, hist),
                        header.epistemic_scale,
                        header.aleatoric_scale,
                        scale_m,
                        post.mu[m],
                        post.epi[m],
                        a_seed,
                        m,
                    )
                } else {
                    score_thompson::<f32>(
                        Key::new(a_seed).fold(m as u64),
                        cand,
                        post.mu[m],
                        post.epi[m],
                    )
                };
            }
            *dst = chebyshev::<f32>(
                &draws[..m_cnt],
                &ms.y_min[..m_cnt],
                &ms.y_max[..m_cnt],
                &ms.morbo_w[..m_cnt],
                header.morbo_alpha,
                false,
            );
        } else {
            let scale_0 = ms.scales.first().copied().unwrap_or(header.y_scale);
            *dst = if use_corr {
                corr_draw(
                    pairs,
                    var_col(variances, header, 0, hist),
                    header.epistemic_scale,
                    header.aleatoric_scale,
                    scale_0,
                    post.mu[0],
                    post.epi[0],
                    a_seed,
                    0,
                )
            } else {
                score_thompson::<f32>(Key::new(a_seed), cand, post.mu[0], post.epi[0])
            };
        }
    }
}

#[inline(always)]
fn ucb_arm(post: &CandPost, ms: &ModSlices<'_>, header: &SelectHeader, m_cnt: usize) -> f32 {
    let is_morbo = (header.mode & mods::MOD_MORBO) != 0 && m_cnt > 1 && ms.morbo_w.len() >= m_cnt;
    if is_morbo {
        let mut u_vec = [0.0_f32; MAX_METRICS];
        for m in 0..m_cnt {
            u_vec[m] = score_ucb::<f32>(post.mu[m], post.epi[m], header.beta);
        }
        chebyshev::<f32>(
            &u_vec[..m_cnt],
            &ms.y_min[..m_cnt],
            &ms.y_max[..m_cnt],
            &ms.morbo_w[..m_cnt],
            header.morbo_alpha,
            false,
        )
    } else {
        score_ucb::<f32>(post.mu[0], post.epi[0], header.beta)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn score_cand(
    cand: usize,
    raw_dists: &[f32],
    raw_idxs: &[u32],
    outcomes: &[f32],
    variances: &[f32],
    mods_buf: &[f32],
    header: &SelectHeader,
    arm_scores: &mut [f32],
    cand_means: &mut [f32],
) -> (f32, f32, f32, u32) {
    let hist = header.history as usize;
    let scan_k = (header.tiles as usize)
        .min(KNN_K)
        .min(raw_dists.len())
        .min(raw_idxs.len());
    let used_k = (header.neighbors as usize).min(scan_k);
    if used_k == 0 || hist == 0 {
        arm_scores.fill(0.0);
        cand_means.fill(0.0);
        return (0.0, 0.0, 0.0, 0);
    }
    let m_cnt = (header.num_metrics as usize).clamp(1, MAX_METRICS);
    let ms = mods::unpack_mods(mods_buf, m_cnt, hist);
    let mut pairs = [(f32::INFINITY, u32::MAX); KNN_K];
    let pair_len = build_pairs(
        raw_dists,
        raw_idxs,
        ms.local_scales,
        header,
        scan_k,
        used_k,
        &mut pairs,
    );

    let mut post = eval_metrics(
        &pairs[..pair_len],
        outcomes,
        variances,
        &ms,
        header,
        m_cnt,
        hist,
    );
    apply_transforms(&mut post, &ms, header, m_cnt);

    let is_morbo = (header.mode & mods::MOD_MORBO) != 0 && m_cnt > 1;
    let pred_mean = if is_morbo && ms.morbo_w.len() >= m_cnt {
        chebyshev::<f32>(
            &post.mu[..m_cnt],
            &ms.y_min[..m_cnt],
            &ms.y_max[..m_cnt],
            &ms.morbo_w[..m_cnt],
            header.morbo_alpha,
            false,
        )
    } else {
        post.mu[0]
    };
    if cand_means.len() >= m_cnt && m_cnt > 1 && !is_morbo && header.acquisition == abi::ACQ_PARETO
    {
        cand_means[..m_cnt].copy_from_slice(&post.mu[..m_cnt]);
    } else if !cand_means.is_empty() {
        cand_means[0] = pred_mean;
    }

    match header.acquisition {
        abi::ACQ_THOMPSON => thompson_arms(
            cand,
            &pairs[..pair_len],
            variances,
            &post,
            &ms,
            header,
            m_cnt,
            hist,
            arm_scores,
        ),
        abi::ACQ_RANDOM => {
            if !arm_scores.is_empty() {
                arm_scores[0] = 0.0;
            }
        }
        _ => {
            if !arm_scores.is_empty() {
                arm_scores[0] = ucb_arm(&post, &ms, header, m_cnt);
            }
        }
    }

    (post.tot[0], post.epi[0], post.ale[0], post.count)
}
