//! Resident CUDA TuRBO-ENN, TuRBO-Zero, MORBO (`OnRestart` + `OnPropose`), and
//! multi-trust-region (`RegionalCuda`) drivers backed by `baux::semantics`.

mod morbo;
mod parity;
mod region_spec;
mod region_step;
mod regional;
mod single;
mod spec;

pub use baux::semantics::optimizer::portfolio::RegionTicket;
pub use morbo::{MorboCuda, MorboRegion};
pub use parity::turbo_parity;
pub use region_spec::{RegionalBatch, RegionalSpec};
pub use regional::RegionalCuda;
pub use single::TurboCuda;
pub use spec::{TurboMode, TurboSpec};

#[cfg(test)]
mod tests {
    use super::spec::RadiiCache;
    use super::*;
    use baux::semantics::morbo::RescalarizeMode;
    use baux::semantics::neighbor::{DistanceMetric, RadiiTable, UncertaintyLaw, ard_dist};
    use baux::semantics::optimizer::portfolio::{
        Allocation, RestartCenterPolicy, RestartCenterSelection, RestartMemoryPolicy, SharingPolicy,
    };
    use baux::semantics::optimizer::trust_region::PoolSampler;

    fn bowl_eval(rows: &[f32], dims: usize) -> Vec<f32> {
        rows.chunks_exact(dims)
            .map(|r| {
                let d2: f32 = r.iter().map(|&x| (x - 0.35) * (x - 0.35)).sum();
                1.0 / (1.0 + d2)
            })
            .collect()
    }

    #[test]
    fn turbo_modes() {
        for mode in [
            TurboMode::TurboEnn,
            TurboMode::TurboZero,
            TurboMode::LhdOnly,
            TurboMode::SingleBo,
        ] {
            let mut spec = TurboSpec::for_dims(99, 6);
            spec.num_candidates = 192;
            spec.num_arms = 4;
            spec.warmup_obs = 8;
            spec.mode = mode;
            spec.noise_aware = true;
            spec.mods.ybounds = Some(vec![[0.0, 2.0]]);

            let mut opt = TurboCuda::new(spec).unwrap();
            for round in 0..5 {
                let prop = opt.ask().unwrap();
                assert_eq!(prop.num_arms, 4);
                assert_eq!(prop.rows.len(), 24);
                let ys = bowl_eval(&prop.rows, 6);
                let vs = vec![0.001_f32; 4];
                opt.tell(&prop.rows, &ys, Some(&vs)).unwrap();
                if round == 2 && mode == TurboMode::TurboEnn {
                    opt.fit_loo();
                }
            }
            assert_eq!(opt.len(), 20);
            let (_, _, best_y) = opt.incumbent().unwrap();
            assert!(best_y > 0.0 && best_y < 2.0);
        }
    }

    #[test]
    fn morbo_modes() {
        for resc in [RescalarizeMode::OnRestart, RescalarizeMode::OnPropose] {
            let mut spec = TurboSpec::for_dims(314, 5);
            spec.num_candidates = 128;
            spec.num_arms = 2;
            spec.warmup_obs = 6;
            spec.min_len = 0.45;
            spec.failure_tol = Some(1);

            let mut morbo = MorboCuda::new(spec, 3, 12, resc, 0.05).unwrap();
            assert_eq!(morbo.regions().len(), 12);
            let initial_w0 = morbo.regions()[0].weights.clone();

            for step in 0..8 {
                let (reg, prop) = morbo.ask().unwrap();
                assert!(reg < 12);
                let mut ys = Vec::with_capacity(prop.num_arms * 3);
                for r in prop.rows.chunks_exact(5) {
                    ys.push(1.0 - (r[0] - 0.2).powi(2));
                    ys.push(1.0 - (r[1] - 0.8).powi(2));
                    ys.push(0.5 - (r[2] - 0.5).abs());
                }
                if step >= 4 {
                    ys.fill(-10.0);
                }
                morbo.tell(reg, &prop.rows, &ys, None).unwrap();
            }
            if resc == RescalarizeMode::OnPropose {
                let _ = morbo.ask_region(0).unwrap();
                assert_ne!(morbo.regions()[0].weights, initial_w0);
            }
            assert!(!morbo.pareto_indices().is_empty());
        }
    }

    #[test]
    fn regional_modes() {
        for alloc in [
            Allocation::LeastTrials,
            Allocation::IncumbentUcb1 { exploration: 0.8 },
            Allocation::JointAcquisition,
        ] {
            for sharing in [
                SharingPolicy::BoxContain,
                SharingPolicy::EllipsoidBall,
                SharingPolicy::NearestCenter,
                SharingPolicy::OriginOnly,
            ] {
                let mut rspec = RegionalSpec::for_dims(512, 4, 10);
                rspec.base.num_candidates = 64;
                rspec.base.num_arms = 2;
                rspec.base.min_len = 0.5;
                rspec.base.failure_tol = Some(1);
                rspec.allocation = alloc;
                rspec.sharing = sharing;
                rspec.memory = RestartMemoryPolicy::RetainRelevant;
                rspec.center_policy = RestartCenterPolicy {
                    candidates: 12,
                    selection: RestartCenterSelection::Maximin,
                };

                let mut reg = RegionalCuda::new(rspec).unwrap();
                for step in 0..4 {
                    let batches = reg.ask(3).unwrap();
                    assert!(!batches.is_empty());
                    let total_arms: usize = batches.iter().map(|b| b.proposal.num_arms).sum();
                    assert_eq!(total_arms, 3);
                    for batch in batches {
                        let mut ys = bowl_eval(&batch.proposal.rows, 4);
                        if step >= 2 {
                            ys.fill(-5.0);
                        }
                        reg.tell(batch.ticket, &batch.proposal.rows, &ys, None)
                            .unwrap();
                    }
                }
                assert_eq!(reg.len(), 12);
            }
        }
    }

    #[test]
    fn sobol_steps() {
        for sampler in [
            PoolSampler::Sobol { base_idx: 0 },
            PoolSampler::SobolMasked {
                base_idx: 0,
                prob: 0.75,
            },
        ] {
            let mut spec = TurboSpec::for_dims(77, 4);
            spec.num_candidates = 32;
            spec.num_arms = 2;
            spec.warmup_obs = 0;
            spec.sampler = sampler;
            let mut opt = TurboCuda::new(spec.clone()).unwrap();
            opt.tell(&[0.5_f32; 8], &[1.0, 0.5], None).unwrap();
            let p0 = opt.plan().pool_dispatch(1, 2, 0);
            let a0 = opt.ask().unwrap();
            let p1 = opt.plan().pool_dispatch(1, 2, 0);
            let a1 = opt.ask().unwrap();
            assert_eq!(p0.base_idx, 0);
            assert_eq!(p1.base_idx, 32);
            assert_ne!(a0.rows, a1.rows);

            let mut morbo = MorboCuda::new(spec, 2, 3, RescalarizeMode::OnPropose, 0.05).unwrap();
            morbo
                .tell(0, &[0.5_f32; 8], &[1.0, 0.2, 0.4, 0.9], None)
                .unwrap();
            let (_, r0) = morbo.ask().unwrap();
            let (_, r1) = morbo.ask().unwrap();
            assert_ne!(r0.rows, r1.rows);
        }
    }

    #[test]
    fn fork_sharing() {
        let mut spec = TurboSpec::for_dims(42, 4);
        spec.num_candidates = 64;
        spec.num_arms = 2;
        spec.warmup_obs = 2;
        let mut opt = TurboCuda::new(spec.clone()).unwrap();
        let p0 = opt.ask().unwrap();
        opt.tell(&p0.rows, &[1.0, 2.0], None).unwrap();

        let mut forked = opt.fork();
        assert!(opt.shares_storage(&forked));
        assert_eq!(opt.digest(), forked.digest());

        let p_a = opt.ask_seeded(101, 2).unwrap();
        let p_b = forked.ask_seeded(202, 2).unwrap();
        assert_ne!(p_a.rows, p_b.rows);
        opt.tell(&p_a.rows, &[3.0, 0.5], None).unwrap();
        assert!(!opt.shares_storage(&forked));
        assert_eq!(forked.len(), 2);
        assert_eq!(opt.len(), 4);
    }

    #[test]
    fn radii_cache() {
        let dims = 4;
        let weights = vec![1.0_f32; dims];
        let mut rows = Vec::new();
        let mut slot = None;
        for step in 1..=4 {
            for r in 0..3 {
                let base = (step * 7 + r * 3) as f32 * 0.03;
                rows.extend_from_slice(&[base, 1.0 - base, (base * 1.7) % 1.0, (base * 0.5) % 1.0]);
            }
            let n = rows.len() / dims;
            let cached = RadiiCache::sync(&mut slot, &rows, n, dims, &weights, 3);
            let fresh = RadiiTable::build(n, 3, |i, j| {
                ard_dist::<f32>(
                    &rows[i * dims..(i + 1) * dims],
                    &rows[j * dims..(j + 1) * dims],
                    &weights,
                )
            })
            .radii();
            assert_eq!(cached, fresh);
        }

        for metric in [
            DistanceMetric::Conformal { local_k: 3 },
            DistanceMetric::Hyperbolic { local_k: 3 },
            DistanceMetric::Wasserstein { local_k: 3 },
        ] {
            let mut spec = TurboSpec::for_dims(1337, dims);
            spec.num_candidates = 64;
            spec.num_arms = 2;
            spec.warmup_obs = 4;
            spec.metric = metric;
            spec.law = UncertaintyLaw::BiasVariance;
            let mut opt = TurboCuda::new(spec).unwrap();
            for _ in 0..4 {
                let prop = opt.ask().unwrap();
                let ys = bowl_eval(&prop.rows, dims);
                opt.tell(&prop.rows, &ys, None).unwrap();
            }
            assert_eq!(opt.len(), 8);
            assert!(opt.has_radii());
        }

        let mut rspec = RegionalSpec::for_dims(901, dims, 3);
        rspec.base.num_candidates = 32;
        rspec.base.num_arms = 2;
        rspec.base.min_len = 0.5;
        rspec.base.failure_tol = Some(1);
        rspec.base.metric = DistanceMetric::Wasserstein { local_k: 3 };
        rspec.base.law = UncertaintyLaw::Geometric;
        rspec.memory = RestartMemoryPolicy::RetainRelevant;
        let mut reg = RegionalCuda::new(rspec).unwrap();
        for step in 0..5 {
            let batches = reg.ask(2).unwrap();
            for batch in batches {
                let mut ys = bowl_eval(&batch.proposal.rows, dims);
                if step >= 2 {
                    ys.fill(-10.0);
                }
                reg.tell(batch.ticket, &batch.proposal.rows, &ys, None)
                    .unwrap();
            }
        }
        assert_eq!(reg.len(), 10);
    }
}
