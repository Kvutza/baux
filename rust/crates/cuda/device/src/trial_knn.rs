use baux::semantics::abi::{ACQ_PARETO, ACQ_THOMPSON, SelectHeader};
use baux::semantics::optimizer::trust_region::arm_seed;
use cuda_device::{DisjointSlice, thread};

mod mods;
mod pick_gpu;
mod pick_host;
mod post;
mod score;

pub use mods::{
    MAX_METRICS, MOD_AFFINE, MOD_CORR, MOD_MORBO, MOD_STIEFEL, ModSlices, SCORE_THREADS, eval_law,
    eval_topk, metric_pair, unpack_mods,
};
pub(crate) use pick_gpu::run_poolpick;
pub use pick_host::{better_arm, pick_host};
pub(crate) use post::{FullIn, run_postbatch, run_postdraw, run_postfull, run_postlight};
pub use score::score_cand;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_cand(
    cand: usize,
    cands: usize,
    mean_cols: usize,
    cand_means: &[f32],
    stats: (f32, f32, f32, u32),
    means: &mut DisjointSlice<f32>,
    errors: &mut DisjointSlice<f32>,
) {
    for (col, &val) in cand_means.iter().enumerate().take(mean_cols) {
        *means.get_unchecked_mut(cand * mean_cols + col) = val;
    }
    *errors.get_unchecked_mut(cand) = stats.0;
    *errors.get_unchecked_mut(cands + cand) = stats.1;
    *errors.get_unchecked_mut(2 * cands + cand) = stats.2;
    *errors.get_unchecked_mut(3 * cands + cand) = stats.3 as f32;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn extra_arms(
    cand: usize,
    cands: usize,
    raw_d: &[f32],
    raw_i: &[u32],
    outcomes: &[f32],
    variances: &[f32],
    mods_buf: &[f32],
    header: SelectHeader,
    score_arms: usize,
    mean_cols: usize,
    scores: &mut DisjointSlice<f32>,
) {
    let mut hdr = header;
    hdr.num_arms = 1;
    for arm in 1..score_arms {
        hdr.acq_seed = arm_seed(header.acq_seed, arm as u32);
        let mut single = [0.0_f32; 1];
        let mut dummy = [0.0_f32; MAX_METRICS];
        let _ = score_cand(
            cand,
            raw_d,
            raw_i,
            outcomes,
            variances,
            mods_buf,
            &hdr,
            &mut single,
            &mut dummy[..mean_cols],
        );
        unsafe { *scores.get_unchecked_mut(arm * cands + cand) = single[0] };
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_poolscore(
    distances: &[f32],
    indices: &[u32],
    outcomes: &[f32],
    variances: &[f32],
    mods_buf: &[f32],
    scores: &mut DisjointSlice<f32>,
    means: &mut DisjointSlice<f32>,
    errors: &mut DisjointSlice<f32>,
    header: SelectHeader,
) {
    let cand = (thread::blockIdx_x() * SCORE_THREADS + thread::threadIdx_x()) as usize;
    let cands = header.num_candidates as usize;
    if cand >= cands {
        return;
    }
    let scan_k = header.tiles as usize;
    let d_off = cand * scan_k;
    let d_end = (d_off + scan_k).min(distances.len()).min(indices.len());
    let (raw_d, raw_i) = if d_off < d_end {
        (&distances[d_off..d_end], &indices[d_off..d_end])
    } else {
        (&[][..], &[][..])
    };
    let m_cnt = (header.num_metrics as usize).clamp(1, MAX_METRICS);
    let nds_mode = header.acquisition == ACQ_PARETO && m_cnt > 1 && (header.mode & MOD_MORBO) == 0;
    let mean_cols = if nds_mode { m_cnt } else { 1 };
    let score_arms = if header.acquisition == ACQ_THOMPSON {
        (header.num_arms as usize).max(1)
    } else {
        1
    };

    let mut cand_means = [0.0_f32; MAX_METRICS];
    if header.acquisition == ACQ_THOMPSON && score_arms > 1 && score_arms <= 64 {
        let mut arm_buf = [0.0_f32; 64];
        let stats = score_cand(
            cand,
            raw_d,
            raw_i,
            outcomes,
            variances,
            mods_buf,
            &header,
            &mut arm_buf[..score_arms],
            &mut cand_means[..mean_cols],
        );
        unsafe {
            for (arm, &val) in arm_buf.iter().enumerate().take(score_arms) {
                *scores.get_unchecked_mut(arm * cands + cand) = val;
            }
            store_cand(cand, cands, mean_cols, &cand_means, stats, means, errors);
        }
        return;
    }

    let mut first_score = [0.0_f32; 1];
    let stats = score_cand(
        cand,
        raw_d,
        raw_i,
        outcomes,
        variances,
        mods_buf,
        &header,
        &mut first_score,
        &mut cand_means[..mean_cols],
    );
    unsafe {
        *scores.get_unchecked_mut(cand) = first_score[0];
        store_cand(cand, cands, mean_cols, &cand_means, stats, means, errors);
    }
    if header.acquisition == ACQ_THOMPSON && score_arms > 1 {
        extra_arms(
            cand, cands, raw_d, raw_i, outcomes, variances, mods_buf, header, score_arms,
            mean_cols, scores,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baux::semantics::abi::{
        ACQ_PARETO, ACQ_UCB, ArmDecision, DEFAULT_BETA, MODE_RAASP, NO_FORCED,
    };
    use baux::semantics::key::Key;
    use baux::semantics::neighbor::UncertaintyLaw;
    use baux::semantics::neighbor::query::posterior_topk;
    use baux::semantics::optimizer::surrogate::{select_pareto, select_topk};

    #[test]
    fn device_parity() {
        assert_eq!(DEFAULT_BETA, 1.0);
        let topk = [(0.04_f32, 0_u32), (0.09_f32, 1_u32), (0.25_f32, 2_u32)];
        let outcomes = [1.5_f32, 0.8, -0.2];
        for law in 0..3_u32 {
            let p_dev = eval_topk(law, &topk, &outcomes, None, 0.05, 0.02, 1.0, false);
            let p_ref = match UncertaintyLaw::from_code(law) {
                UncertaintyLaw::InversePrecision => {
                    posterior_topk::<{ UncertaintyLaw::InversePrecision }, f32>(
                        &topk, &outcomes, None, 0.05, 0.02, 1.0, false,
                    )
                }
                UncertaintyLaw::BiasVariance => {
                    posterior_topk::<{ UncertaintyLaw::BiasVariance }, f32>(
                        &topk, &outcomes, None, 0.05, 0.02, 1.0, false,
                    )
                }
                UncertaintyLaw::Geometric => posterior_topk::<{ UncertaintyLaw::Geometric }, f32>(
                    &topk, &outcomes, None, 0.05, 0.02, 1.0, false,
                ),
            };
            assert_eq!(p_dev, p_ref);
        }

        let cands = 128usize;
        let arms = 5usize;
        let scores: Vec<f32> = (0..cands)
            .map(|i| ((i * 37) % 53) as f32 * 0.1 - 1.2)
            .collect();
        let means: Vec<f32> = (0..cands).map(|i| (i % 17) as f32 * 0.2).collect();
        let mut errors = vec![0.1_f32; 4 * cands];
        for i in 0..cands {
            errors[cands + i] = ((cands - i) % 13) as f32 * 0.15;
        }
        let mut header = SelectHeader {
            root_seed: 11,
            acq_seed: 99,
            beta: DEFAULT_BETA,
            num_candidates: cands as u32,
            num_arms: arms as u32,
            neighbors: 3,
            history: 3,
            acquisition: ACQ_UCB,
            tiles: 3,
            mode: MODE_RAASP,
            forced_candidate: NO_FORCED,
            num_metrics: 1,
            ..SelectHeader::default()
        };
        let mut state = vec![0_u32; 2 * cands];
        let mut selected = vec![0_u32; arms];
        let mut decisions = vec![ArmDecision::default(); arms];
        pick_host(
            &scores,
            &means,
            &errors,
            &mut state,
            &mut selected,
            &mut decisions,
            &header,
        );
        let mut ref_idx = [0usize; 5];
        select_topk::<f32>(&scores, Key::new(header.acq_seed), &mut ref_idx);
        let exp: Vec<u32> = ref_idx.iter().map(|&i| i as u32).collect();
        assert_eq!(selected, exp);

        header.acquisition = ACQ_PARETO;
        pick_host(
            &scores,
            &means,
            &errors,
            &mut state,
            &mut selected,
            &mut decisions,
            &header,
        );
        select_pareto::<f32>(
            &means,
            &errors[cands..2 * cands],
            Key::new(header.acq_seed),
            &mut ref_idx,
        );
        let exp_p: Vec<u32> = ref_idx.iter().map(|&i| i as u32).collect();
        assert_eq!(selected, exp_p);
    }

    #[test]
    fn nonfinite_arms() {
        let scores = [
            f32::NAN,
            -f32::NAN,
            f32::NEG_INFINITY,
            -1.0_f32,
            2.5_f32,
            f32::NAN,
        ];
        let means = [
            f32::NAN,
            f32::NEG_INFINITY,
            0.5_f32,
            1.0_f32,
            -2.0_f32,
            f32::NAN,
        ];
        let mut errors = vec![0.0_f32; 24];
        errors[6..12].copy_from_slice(&[f32::NAN, f32::NEG_INFINITY, 0.2, 0.4, 0.1, f32::NAN]);
        let mut header = SelectHeader {
            root_seed: 7,
            acq_seed: 19,
            beta: 1.0,
            num_candidates: 6,
            num_arms: 6,
            neighbors: 2,
            history: 2,
            acquisition: ACQ_UCB,
            tiles: 2,
            mode: MODE_RAASP,
            forced_candidate: NO_FORCED,
            num_metrics: 1,
            ..SelectHeader::default()
        };
        let mut state = vec![0_u32; 12];
        let mut selected = vec![u32::MAX; 6];
        let mut decisions = vec![ArmDecision::default(); 6];
        pick_host(
            &scores,
            &means,
            &errors,
            &mut state,
            &mut selected,
            &mut decisions,
            &header,
        );
        assert_eq!(selected[0], 4);
        assert_eq!(selected[1], 3);
        assert_eq!(selected[2], 2);
        assert!(selected.iter().all(|&i| i < 6));

        header.acquisition = ACQ_PARETO;
        pick_host(
            &scores,
            &means,
            &errors,
            &mut state,
            &mut selected,
            &mut decisions,
            &header,
        );
        assert_eq!(selected[0], 3);
        assert!(selected.iter().all(|&i| i < 6));
    }
}
