//! Tiled `DelayedPool<f32>` + ENN posterior + multi-arm selection + fenced
//! winning-row materialization on a single `CudaStream`.

mod family;
mod launch;
mod mods;
mod plan;

pub use family::{
    PoolFamily, PoolKind, PoolMeta, PoolProblem, PoolReject, PoolSelector, PoolVariant,
    pool_family, select_pool,
};
pub use launch::{FencedProposal, PoolScratch};
pub use mods::{
    CatSnap, MorboSpec, PoolModifiers, eff_weights, local_radii, pack_mods, region_box, snap_rows,
    transpose_cols,
};
pub use plan::{ProposalHost, simulate_round};

#[cfg(test)]
mod tests {
    use super::plan::{auto_scales, prepare_headers};
    use super::*;
    use baux::semantics::abi::DEFAULT_BETA;
    use baux::semantics::affine::Affine;
    use baux::semantics::categorical::CatSpec;
    use baux::semantics::key::Key;
    use baux::semantics::morbo::RescalarizeMode;
    use baux::semantics::neighbor::query::{PostModel, posterior_eval};
    use baux::semantics::neighbor::{DistanceMetric, MetricKind, UncertaintyLaw, ard_dist};
    use baux::semantics::optimizer::surrogate::{
        AcquisitionRule, score_ucb, select_pareto, select_random, select_topk,
    };
    use baux::semantics::optimizer::trust_region::{
        LifecyclePhase, PoolSampler, RegionPlan, RoundPlan, SurrogateMode, TurboState, WarmupKind,
    };
    use baux::semantics::stiefel::Stiefel;
    use baux_cuda_device::{KNN_THREADS, KNN_WARPS, make_pool};

    #[test]
    fn family_select() {
        let (k0, _) = select_pool(&PoolProblem {
            rows: 0,
            dims: 600,
            candidates: 512,
            arms: 8,
            neighbors: 0,
        })
        .unwrap();
        assert_eq!(k0, PoolKind::Direct);

        let (k1, t1) = select_pool(&PoolProblem {
            rows: 64,
            dims: 16,
            candidates: 512,
            arms: 4,
            neighbors: 16,
        })
        .unwrap();
        assert_eq!((k1, t1), (PoolKind::Rows, KNN_THREADS));

        let (k2, t2) = select_pool(&PoolProblem {
            rows: 64,
            dims: 600,
            candidates: 2048,
            arms: 8,
            neighbors: 32,
        })
        .unwrap();
        assert_eq!((k2, t2), (PoolKind::Warps, KNN_WARPS));

        assert!(
            select_pool(&PoolProblem {
                rows: 64,
                dims: 16,
                candidates: 4,
                arms: 8,
                neighbors: 8,
            })
            .is_err()
        );
    }

    #[test]
    fn large_pools() {
        let dims = 40usize;
        let hist = 36usize;
        let rows: Vec<f32> = (0..hist * dims)
            .map(|i| ((i * 29 + 11) % 97) as f32 / 97.0)
            .collect();
        let outcomes: Vec<f32> = (0..hist).map(|r| ((r * 13) % 23) as f32 * 0.1).collect();
        let center = rows[..dims].to_vec();

        for (cands, arms) in [(1usize, 1usize), (4, 2), (64, 4), (512, 8)] {
            let state = TurboState::for_dims(dims, arms, 0.8, 0.01, 1.6, None);
            let surr = SurrogateMode::Enn {
                neighbors: 10,
                epistemic: 0.05,
                aleatoric: 0.03,
                scale: 1.2,
                metric: MetricKind::Euclidean,
                law: UncertaintyLaw::InversePrecision,
                noise_aware: false,
            };
            let plan = RoundPlan::turbo_enn(
                Key::new(700 + cands as u64),
                2,
                dims,
                cands,
                arms,
                state,
                surr,
                AcquisitionRule::default(),
            );
            assert_eq!(
                plan.acquisition,
                AcquisitionRule::Ucb { beta: DEFAULT_BETA }
            );
            let out =
                simulate_round(&rows, hist, &plan, &center, &outcomes, None, 1, 0, None).unwrap();
            assert_eq!(out.kind, "cuda_pool_warps");
            assert_eq!(out.selected.len(), arms);
            assert_eq!(out.rows.len(), arms * dims);

            let prep = prepare_headers(&plan, hist, 1, 0, false, None, None).unwrap();
            let (_, s_vec, lo_vec, hi_vec) = region_box(&plan, &center, None);
            let pool = make_pool(&prep.dispatch, &center, &s_vec, &lo_vec, &hi_vec, &[]);
            let weights = vec![1.0_f32; dims];
            let mut ref_scores = vec![0.0_f32; cands];
            let mut crow = vec![0.0_f32; dims];
            for c in 0..cands {
                pool.write_row(c, &mut crow);
                let dists: Vec<f32> = (0..hist)
                    .map(|r| ard_dist::<f32>(&crow, &rows[r * dims..(r + 1) * dims], &weights))
                    .collect();
                let post = posterior_eval::<f32>(
                    PostModel {
                        metric: DistanceMetric::Euclidean,
                        law: UncertaintyLaw::InversePrecision,
                        neighbors: prep.scan_k,
                        epistemic: 0.05,
                        aleatoric: 0.03,
                        scale: 1.2,
                        adaptive: false,
                    },
                    &dists,
                    None,
                    1.0,
                    &outcomes,
                    None,
                    None,
                );
                ref_scores[c] = score_ucb::<f32>(post.mu, post.se_epi, DEFAULT_BETA);
            }
            let mut ref_sel = vec![0usize; arms];
            select_topk::<f32>(&ref_scores, Key::new(prep.header.acq_seed), &mut ref_sel);
            let exp_sel: Vec<u32> = ref_sel.iter().map(|&i| i as u32).collect();
            assert_eq!(out.selected, exp_sel);
            for (arm_i, &win) in out.selected.iter().enumerate() {
                pool.write_row(win as usize, &mut crow);
                assert_eq!(&out.rows[arm_i * dims..(arm_i + 1) * dims], crow.as_slice());
            }
        }
    }

    #[test]
    fn all_samplers() {
        let dims = 12usize;
        let hist = 16usize;
        let rows: Vec<f32> = (0..hist * dims).map(|i| (i % 19) as f32 / 19.0).collect();
        let outcomes: Vec<f32> = (0..hist).map(|r| r as f32 * 0.25).collect();
        let center = vec![0.5_f32; dims];
        let state = TurboState::for_dims(dims, 3, 0.6, 0.01, 1.6, None);
        let surr = SurrogateMode::Enn {
            neighbors: 6,
            epistemic: 0.05,
            aleatoric: 0.05,
            scale: 1.0,
            metric: MetricKind::Euclidean,
            law: UncertaintyLaw::InversePrecision,
            noise_aware: false,
        };

        for sampler in [
            PoolSampler::Raasp { prob: 0.5 },
            PoolSampler::Sobol { base_idx: 4 },
            PoolSampler::SobolMasked {
                base_idx: 8,
                prob: 0.5,
            },
            PoolSampler::Uniform,
            PoolSampler::Gaussian { sigma: 0.15 },
            PoolSampler::Rademacher { step_size: 0.1 },
        ] {
            let plan = RoundPlan {
                key: Key::new(42),
                step: 1,
                num_dim: dims,
                num_candidates: 96,
                num_arms: 3,
                phase: LifecyclePhase::Active {
                    sampler,
                    surrogate: surr,
                },
                acquisition: AcquisitionRule::Pareto { seed: 777 },
                region: RegionPlan::Single { state },
                forced_slot: Some(13),
            };
            let out =
                simulate_round(&rows, hist, &plan, &center, &outcomes, None, 1, 0, None).unwrap();
            assert_eq!(out.selected[0], 13);
            assert_eq!(out.selected.len(), 3);
            assert!(
                out.rows
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            );
        }

        for wk in [
            WarmupKind::Lhd,
            WarmupKind::Uniform,
            WarmupKind::Sobol { base_idx: 0 },
        ] {
            let wplan = RoundPlan::warmup_round(Key::new(91), 0, dims, 64, 4, wk);
            let out = simulate_round(&[], 0, &wplan, &center, &[], None, 1, 0, None).unwrap();
            assert_eq!(out.kind, "cuda_pool_direct");
            let mut r_idx = [0usize; 4];
            let acq_seed = match wplan.acquisition {
                AcquisitionRule::Random { seed } => seed,
                _ => unreachable!(),
            };
            select_random(64, Key::new(acq_seed), &mut r_idx);
            let exp: Vec<u32> = r_idx.iter().map(|&i| i as u32).collect();
            assert_eq!(out.selected, exp);
        }
    }

    #[test]
    fn metrics_laws() {
        let dims = 8usize;
        let hist = 20usize;
        let rows: Vec<f32> = (0..hist * dims)
            .map(|i| ((i * 41 + 3) % 89) as f32 / 89.0)
            .collect();
        let outcomes: Vec<f32> = (0..hist).map(|r| (r as f32 * 0.3).sin()).collect();
        let variances: Vec<f32> = (0..hist).map(|r| 0.01 + (r % 5) as f32 * 0.02).collect();
        let center = rows[..dims].to_vec();
        let state = TurboState::for_dims(dims, 2, 0.8, 0.01, 1.6, None);

        for dm in [
            DistanceMetric::Euclidean,
            DistanceMetric::Conformal { local_k: 4 },
            DistanceMetric::Hyperbolic { local_k: 4 },
            DistanceMetric::Wasserstein { local_k: 4 },
        ] {
            for law in [
                UncertaintyLaw::InversePrecision,
                UncertaintyLaw::BiasVariance,
                UncertaintyLaw::Geometric,
            ] {
                let mut mods = PoolModifiers::default();
                mods.scale_k = 4;
                mods.adaptive_k = true;
                let plan = RoundPlan::turbo_enn(
                    Key::new(123),
                    3,
                    dims,
                    72,
                    2,
                    state,
                    SurrogateMode::Enn {
                        neighbors: 8,
                        epistemic: 0.08,
                        aleatoric: 0.02,
                        scale: 1.0,
                        metric: MetricKind::from_metric(dm),
                        law,
                        noise_aware: true,
                    },
                    AcquisitionRule::Pareto { seed: 555 },
                );
                let out = simulate_round(
                    &rows,
                    hist,
                    &plan,
                    &center,
                    &outcomes,
                    Some(&variances),
                    1,
                    0,
                    Some(&mods),
                )
                .unwrap();

                let weights = vec![1.0_f32; dims];
                let ls = local_radii(&rows, hist, dims, &weights, 4);
                let (_, s_vec, lo_vec, hi_vec) = region_box(&plan, &center, Some(&mods));
                let prep =
                    prepare_headers(&plan, hist, 1, 0, true, Some(&mods), Some(&ls)).unwrap();
                let pool = make_pool(&prep.dispatch, &center, &s_vec, &lo_vec, &hi_vec, &[]);
                let mut ref_mu = vec![0.0_f32; 72];
                let mut ref_epi = vec![0.0_f32; 72];
                let mut crow = vec![0.0_f32; dims];
                for c in 0..72 {
                    pool.write_row(c, &mut crow);
                    let dists: Vec<f32> = (0..hist)
                        .map(|r| ard_dist::<f32>(&crow, &rows[r * dims..(r + 1) * dims], &weights))
                        .collect();
                    let mut sorted_d = dists.clone();
                    sorted_d.sort_by(f32::total_cmp);
                    let q_scale = sorted_d[3];
                    let post = posterior_eval::<f32>(
                        PostModel {
                            metric: dm,
                            law,
                            neighbors: 8,
                            epistemic: 0.08,
                            aleatoric: 0.02,
                            scale: 1.0,
                            adaptive: true,
                        },
                        &dists,
                        Some(&ls),
                        q_scale,
                        &outcomes,
                        Some(&variances),
                        None,
                    );
                    ref_mu[c] = post.mu;
                    ref_epi[c] = post.se_epi;
                }
                let mut ref_sel = [0usize; 2];
                select_pareto::<f32>(
                    &ref_mu,
                    &ref_epi,
                    Key::new(prep.header.acq_seed),
                    &mut ref_sel,
                );
                assert_eq!(out.selected, vec![ref_sel[0] as u32, ref_sel[1] as u32]);
            }
        }
    }

    #[test]
    fn manifolds_parity() {
        let dims = 10usize;
        let hist = 18usize;
        let m_cnt = 3usize;
        let rows: Vec<f32> = (0..hist * dims)
            .map(|i| ((i * 17 + 5) % 61) as f32 / 61.0)
            .collect();
        let outcomes: Vec<f32> = (0..hist * m_cnt)
            .map(|i| -0.5 + ((i * 23) % 41) as f32 / 41.0)
            .collect();
        let center = rows[..dims].to_vec();
        let state = TurboState::for_dims(dims, 4, 0.8, 0.01, 1.6, None);

        let y_f64: Vec<f64> = outcomes.iter().map(|&v| f64::from(v)).collect();
        let stiefel = Stiefel::from_cov(&y_f64, hist, m_cnt, 2).unwrap();
        let affine = Affine {
            a: vec![0.1, -0.2, 0.05],
            b: vec![1.2, 0.9, 1.1],
            c: vec![1.05, 0.95, 1.0],
        };
        let mut mods = PoolModifiers {
            weights: Some(vec![2.0, 0.5, 1.0, 3.0, 0.8, 1.5, 1.0, 1.0, 1.0, 1.0]),
            scale_x: Some(vec![0.5; dims]),
            unscaled: vec![2],
            tied: vec![(5, 0)],
            cats: vec![
                CatSnap::rademacher(
                    6,
                    4,
                    CatSpec {
                        variable: 0,
                        width: 2,
                        seed: 99,
                        sep: 1.0,
                    },
                ),
                CatSnap::one_hot(8, 2),
            ],
            ybounds: Some(vec![[0.0, 2.0], [-5.0, 5.0], [0.1, f32::INFINITY]]),
            stiefel: Some(stiefel),
            affine: Some(affine),
            morbo: Some(MorboSpec {
                mode: RescalarizeMode::OnPropose,
                alpha: 0.05,
                y_min: vec![0.0, -2.0, 0.1],
                y_max: vec![2.0, 2.0, 4.0],
                weights: vec![0.5, 0.3, 0.2],
            }),
            correlated: true,
            ..PoolModifiers::default()
        };

        let plan = RoundPlan {
            key: Key::new(808),
            step: 4,
            num_dim: dims,
            num_candidates: 128,
            num_arms: 4,
            phase: LifecyclePhase::Active {
                sampler: PoolSampler::Raasp { prob: 0.6 },
                surrogate: SurrogateMode::Enn {
                    neighbors: 8,
                    epistemic: 0.05,
                    aleatoric: 0.02,
                    scale: 1.0,
                    metric: MetricKind::Euclidean,
                    law: UncertaintyLaw::InversePrecision,
                    noise_aware: false,
                },
            },
            acquisition: AcquisitionRule::Thompson { seed: 31337 },
            region: RegionPlan::Morbo {
                state,
                num_metrics: m_cnt,
            },
            forced_slot: None,
        };
        let out_corr = simulate_round(
            &rows,
            hist,
            &plan,
            &center,
            &outcomes,
            None,
            m_cnt,
            0,
            Some(&mods),
        )
        .unwrap();
        assert_eq!(out_corr.selected.len(), 4);
        for arm in 0..4 {
            let r = &out_corr.rows[arm * dims..(arm + 1) * dims];
            assert_eq!(r[5], r[0]);
            assert!((r[8] == 1.0 && r[9] == 0.0) || (r[8] == 0.0 && r[9] == 1.0));
            assert!(out_corr.decisions[arm].score.is_finite());
        }

        mods.correlated = false;
        let out_marg = simulate_round(
            &rows,
            hist,
            &plan,
            &center,
            &outcomes,
            None,
            m_cnt,
            0,
            Some(&mods),
        )
        .unwrap();
        assert_eq!(out_marg.selected.len(), 4);
    }

    #[test]
    fn local_defaults() {
        let (buf, flags, has_yb) = pack_mods(2, 16, 1.0, None, None);
        assert_eq!(flags, 0);
        assert!(!has_yb);
        let l_off = 9 * 2 + 4;
        assert_eq!(&buf[l_off..l_off + 16], &[1.0_f32; 16]);

        let dims = 6usize;
        let hist = 14usize;
        let rows: Vec<f32> = (0..hist * dims)
            .map(|i| ((i * 31 + 7) % 73) as f32 / 73.0)
            .collect();
        let outcomes: Vec<f32> = (0..hist).map(|r| (r as f32 * 0.4).cos()).collect();
        let center = rows[..dims].to_vec();
        let state = TurboState::for_dims(dims, 2, 0.8, 0.01, 1.6, None);

        for (dm, mk) in [
            (
                DistanceMetric::Conformal { local_k: 6 },
                MetricKind::Conformal,
            ),
            (
                DistanceMetric::Hyperbolic { local_k: 6 },
                MetricKind::Hyperbolic,
            ),
            (
                DistanceMetric::Wasserstein { local_k: 6 },
                MetricKind::Wasserstein,
            ),
        ] {
            let plan = RoundPlan::turbo_enn(
                Key::new(909),
                1,
                dims,
                48,
                2,
                state,
                SurrogateMode::Enn {
                    neighbors: 6,
                    epistemic: 0.05,
                    aleatoric: 0.02,
                    scale: 1.0,
                    metric: mk,
                    law: UncertaintyLaw::InversePrecision,
                    noise_aware: false,
                },
                AcquisitionRule::default(),
            );
            let out =
                simulate_round(&rows, hist, &plan, &center, &outcomes, None, 1, 0, None).unwrap();
            let weights = vec![1.0_f32; dims];
            let ls = auto_scales(&plan, &rows, hist, &weights, None).unwrap();
            assert_eq!(ls.len(), hist);
            assert!(ls.iter().all(|&v| v > 1.0e-6));

            let (_, s_vec, lo_vec, hi_vec) = region_box(&plan, &center, None);
            let prep = prepare_headers(&plan, hist, 1, 0, false, None, Some(&ls)).unwrap();
            let pool = make_pool(&prep.dispatch, &center, &s_vec, &lo_vec, &hi_vec, &[]);
            let mut ref_scores = vec![0.0_f32; 48];
            let mut crow = vec![0.0_f32; dims];
            for c in 0..48 {
                pool.write_row(c, &mut crow);
                let dists: Vec<f32> = (0..hist)
                    .map(|r| ard_dist::<f32>(&crow, &rows[r * dims..(r + 1) * dims], &weights))
                    .collect();
                let mut sorted_d = dists.clone();
                sorted_d.sort_by(f32::total_cmp);
                let post = posterior_eval::<f32>(
                    PostModel {
                        metric: dm,
                        law: UncertaintyLaw::InversePrecision,
                        neighbors: 6,
                        epistemic: 0.05,
                        aleatoric: 0.02,
                        scale: 1.0,
                        adaptive: false,
                    },
                    &dists,
                    Some(&ls),
                    sorted_d[5],
                    &outcomes,
                    None,
                    None,
                );
                ref_scores[c] = score_ucb::<f32>(post.mu, post.se_epi, DEFAULT_BETA);
            }
            let mut ref_sel = [0usize; 2];
            select_topk::<f32>(&ref_scores, Key::new(prep.header.acq_seed), &mut ref_sel);
            assert_eq!(out.selected, vec![ref_sel[0] as u32, ref_sel[1] as u32]);
        }
    }
}
