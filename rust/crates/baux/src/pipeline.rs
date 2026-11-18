//! `BitOr` (`|`) compile-time pipeline combinators for neighbor-surrogate
//! optimization.

use core::ops::BitOr;

use ndarray::Array2;

use crate::candidates::CandidateSampler;
use crate::config::{
    AcquisitionConfig, CandidateConfig, InitStrategy, OptimizerConfig, SurrogateConfig,
};
use crate::coordinate::DomainFrame;
use crate::error::ENNError;
pub use crate::flow::{StepTrace, pmap_branches, scan_step};
use crate::hash::AffineKey;
use crate::optimizer::Strategy;
use crate::sense::{Maximize, ObjectiveSense};
use crate::surrogate::{ENNSurrogateConfig, KrigConfig, SignedCoresetConfig};
pub use crate::typestate::{
    Active, Fitted, Pending, ProposalTicket, Ready, TypedOptimizer, TypedSurrogate, Unfitted,
    Warmup,
};
pub use crate::unified_opt::{
    AnyBackend, CpuBackend, CudaBackend, MetalBackend, OptBackend, UnifiedEngine,
};

/// Stage 1 combinator: initial space-filling design.
#[derive(Clone, Copy, Debug)]
pub enum InitStage {
    Lhd(usize),
    Random(usize),
}

/// Stage 2 combinator: trust-region candidate perturbation kernel.
#[derive(Clone, Copy, Debug)]
pub enum PerturbStage {
    Raasp(usize),
    Sobol(usize),
    Uniform(usize),
}

/// Stage 3 combinator: surrogate model family.
#[derive(Clone, Copy, Debug)]
pub enum ModelStage {
    Enn(i32),
    Krig(KrigConfig),
    SignedCoreset(SignedCoresetConfig),
    Zero,
}

/// Stage 4 combinator: acquisition rule paired with an [`ObjectiveSense`].
#[derive(Clone, Copy, Debug)]
pub struct AcqStage<O: ObjectiveSense = Maximize> {
    pub config: AcquisitionConfig,
    pub sense: O,
}

impl AcqStage<Maximize> {
    pub const fn ucb(beta: f64) -> Self {
        Self {
            config: AcquisitionConfig::UCB { beta },
            sense: Maximize,
        }
    }

    pub const fn thompson() -> Self {
        Self {
            config: AcquisitionConfig::Thompson,
            sense: Maximize,
        }
    }
}

impl<O: ObjectiveSense> AcqStage<O> {
    pub const fn ucb_sense(beta: f64, sense: O) -> Self {
        Self {
            config: AcquisitionConfig::UCB { beta },
            sense,
        }
    }
}

/// Intermediate pipeline: `InitStage | PerturbStage`.
#[derive(Clone, Copy, Debug)]
pub struct DesignPipe {
    pub init: InitStage,
    pub perturb: PerturbStage,
}

/// Intermediate pipeline: `InitStage | PerturbStage | ModelStage`.
#[derive(Clone, Copy, Debug)]
pub struct SurrogatePipe {
    pub design: DesignPipe,
    pub model: ModelStage,
}

/// Complete type-checked optimization pipeline:
/// `InitStage | PerturbStage | ModelStage | AcqStage<O>`.
#[derive(Clone, Copy, Debug)]
pub struct Pipeline<O: ObjectiveSense = Maximize> {
    pub surrogate: SurrogatePipe,
    pub acq: AcqStage<O>,
}

impl BitOr<PerturbStage> for InitStage {
    type Output = DesignPipe;

    fn bitor(self, rhs: PerturbStage) -> Self::Output {
        DesignPipe {
            init: self,
            perturb: rhs,
        }
    }
}

impl BitOr<ModelStage> for DesignPipe {
    type Output = SurrogatePipe;

    fn bitor(self, rhs: ModelStage) -> Self::Output {
        SurrogatePipe {
            design: self,
            model: rhs,
        }
    }
}

impl<O: ObjectiveSense> BitOr<AcqStage<O>> for SurrogatePipe {
    type Output = Pipeline<O>;

    fn bitor(self, rhs: AcqStage<O>) -> Self::Output {
        Pipeline {
            surrogate: self,
            acq: rhs,
        }
    }
}

impl<O: ObjectiveSense> Pipeline<O> {
    fn into_parts(self) -> (OptimizerConfig, Strategy, O) {
        let (init_kind, num_init) = match self.surrogate.design.init {
            InitStage::Lhd(n) => (InitStrategy::LHD, n),
            InitStage::Random(n) => (InitStrategy::Random, n),
        };
        let (candidate_rv, num_candidates) = match self.surrogate.design.perturb {
            PerturbStage::Raasp(n) => (CandidateSampler::RAASP, n),
            PerturbStage::Sobol(n) => (CandidateSampler::Sobol, n),
            PerturbStage::Uniform(n) => (CandidateSampler::Uniform, n),
        };
        let surrogate = match self.surrogate.model {
            ModelStage::Enn(k) => SurrogateConfig::ENN(ENNSurrogateConfig {
                k,
                ..Default::default()
            }),
            ModelStage::Krig(cfg) => SurrogateConfig::Krig(cfg),
            ModelStage::SignedCoreset(cfg) => SurrogateConfig::SignedCoreset(cfg),
            ModelStage::Zero => SurrogateConfig::None,
        };
        let config = OptimizerConfig {
            surrogate,
            acquisition: self.acq.config,
            candidates: CandidateConfig {
                candidate_rv,
                min_candidates: num_candidates,
                max_candidates: Some(num_candidates),
                ..Default::default()
            },
            ..Default::default()
        };
        let strategy = Strategy::hybrid(init_kind, num_init);
        (config, strategy, self.acq.sense)
    }

    /// Pure functional compilation of this pipeline onto `backend`, consuming
    /// `key` and returning `(warmup_opt, next_key)`.
    pub fn with_backend<B: OptBackend>(
        self,
        bounds: Array2<f64>,
        backend: B,
        key: AffineKey,
    ) -> Result<(TypedOptimizer<O, Warmup, B>, AffineKey), ENNError> {
        let (config, strategy, sense) = self.into_parts();
        let (draw_key, next_key) = key.step();
        let engine = backend.build_engine(DomainFrame::new(bounds)?, config, strategy, draw_key)?;
        Ok((
            TypedOptimizer::from_engine(engine, sense, backend),
            next_key,
        ))
    }

    /// Pure functional compilation of this pipeline onto [`CpuBackend`],
    /// consuming `key` and returning `(warmup_opt, next_key)`.
    pub fn build_key(
        self,
        bounds: Array2<f64>,
        key: AffineKey,
    ) -> Result<(TypedOptimizer<O, Warmup>, AffineKey), ENNError> {
        self.with_backend(bounds, CpuBackend, key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sense::Minimize;
    use crate::surrogate_api::ObservationView;
    use ndarray::array;

    #[test]
    fn pipeline_ticket() {
        let key = AffineKey::new(42);
        let bounds = array![[-5.0, 5.0], [-5.0, 5.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(32)
            | ModelStage::Enn(3)
            | AcqStage::ucb_sense(1.0, Minimize);

        let (warmup_opt, key) = pipe.build_key(bounds, key).unwrap();
        let (x_init, warmup_opt, key) = warmup_opt.design_step(4, key).unwrap();
        let y_init = x_init.map_axis(ndarray::Axis(1), |row| row[0].powi(2) + row[1].powi(2));
        let y_init = y_init.insert_axis(ndarray::Axis(1));

        let (ready_opt, key) = warmup_opt
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap();
        let (pending_opt, ticket, key) = ready_opt.ask_step(2, key).unwrap();
        assert_eq!(ticket.num_arms(), 2);
        let y_step = ticket
            .as_array()
            .map_axis(ndarray::Axis(1), |row| row[0].powi(2) + row[1].powi(2))
            .insert_axis(ndarray::Axis(1));
        let (ready_opt, key) = pending_opt.tell_step(ticket, &y_step.view(), key).unwrap();
        let _ = key.into_key();
        assert!(ready_opt.best_y().unwrap() >= 0.0);
    }

    #[test]
    fn typestate_fit() {
        let key = AffineKey::new(19);
        let unfitted = TypedSurrogate::new(ENNSurrogateConfig {
            k: 2,
            num_candidates: 4,
            num_samples: 2,
            ..Default::default()
        });
        let x = array![[0.1, 0.2], [0.4, 0.5], [0.8, 0.9]];
        let y = array![[1.0], [2.0], [3.0]];
        let (fitted, key) = unfitted.fit_key(&x.view(), &y.view(), None, key).unwrap();
        let _ = key.into_key();
        let cloned = fitted.clone();
        assert_eq!(cloned.obs_len(), 3);
        let pred = cloned.predict(&array![[0.2, 0.3]].view()).unwrap();
        assert_eq!(pred.mu.shape(), &[1, 1]);
    }

    #[test]
    fn pure_branching() {
        let key = AffineKey::new(42);
        let bounds = array![[-5.0, 5.0], [-5.0, 5.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(32)
            | ModelStage::Enn(3)
            | AcqStage::ucb_sense(1.0, Minimize);
        let (warmup, key) = pipe.build_key(bounds, key).unwrap();
        let (x_init, warmup, key) = warmup.design_step(4, key).unwrap();
        let y_init = array![[1.0], [2.0], [0.5], [3.0]];
        let (branch_a, key) = warmup
            .activate_step(&x_init.view(), &y_init.view(), key)
            .unwrap();
        let _ = key.into_key();
        let branch_b = branch_a.fork().unwrap();

        let step_key = crate::hash::Key::new(101);
        let (next_a, ticket_a) = branch_a.ask_pure(2, step_key).unwrap();
        let (next_b, ticket_b) = branch_b.ask_pure(2, step_key).unwrap();
        assert_eq!(ticket_a.as_array(), ticket_b.as_array());
        assert_eq!(next_a.digest(), next_b.digest());

        let y_step = array![[0.25], [0.75]];
        let advanced_a = next_a
            .tell_pure(ticket_a, &y_step.view(), step_key)
            .unwrap();
        assert!(
            advanced_a
                .tell_pure(ticket_b, &y_step.view(), step_key)
                .is_err()
        );
    }

    fn make_ready(seed: u64) -> (TypedOptimizer<Minimize, Ready>, AffineKey) {
        let key = AffineKey::new(seed);
        let bounds = array![[-4.0, 4.0], [-4.0, 4.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(16)
            | ModelStage::Enn(3)
            | AcqStage::ucb_sense(1.0, Minimize);
        let (warmup, key) = pipe.build_key(bounds, key).unwrap();
        let (x_init, warmup, key) = warmup.design_step(4, key).unwrap();
        let y_init = x_init
            .map_axis(ndarray::Axis(1), |r| r[0].powi(2) + r[1].powi(2))
            .insert_axis(ndarray::Axis(1));
        warmup
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap()
    }

    fn sphere_eval(_step: usize, x: &Array2<f64>) -> Result<Array2<f64>, ENNError> {
        Ok(
            x.map_axis(ndarray::Axis(1), |r| r[0].powi(2) + r[1].powi(2))
                .insert_axis(ndarray::Axis(1)),
        )
    }

    #[test]
    fn affine_protocol() {
        let (ready, key) = make_ready(17);
        let (pending, ticket, key) = ready.ask_step(2, key).unwrap();
        let (ready_cancelled, key) = pending.cancel_step(ticket, key).unwrap();
        let (pending_next, ticket_next, key) = ready_cancelled.ask_step(2, key).unwrap();
        let y = sphere_eval(0, ticket_next.as_array()).unwrap();
        let (ready_done, key) = pending_next.tell_step(ticket_next, &y.view(), key).unwrap();
        let _ = key.into_key();
        assert!(ready_done.best_y().unwrap().is_finite());
    }

    #[test]
    fn scan_pmap() {
        let (root, key) = make_ready(73);
        let seed = key.into_key().seed();
        let run_branches = || {
            pmap_branches(root.clone(), AffineKey::new(seed), 4, |idx, opt, bkey| {
                let shift = (idx as f64) * 0.25;
                let (final_opt, next_key, traces) = scan_step(opt, bkey, 3, 2, |_, x| {
                    Ok(
                        x.map_axis(ndarray::Axis(1), |r| (r[0] - shift).powi(2) + r[1].powi(2))
                            .insert_axis(ndarray::Axis(1)),
                    )
                })?;
                let raw_seed = next_key.into_key().seed();
                Ok((final_opt.digest(), raw_seed, traces))
            })
            .unwrap()
        };
        let res_a = run_branches();
        let res_b = run_branches();
        assert_eq!(res_a, res_b);
        assert_ne!(res_a[0].0, res_a[1].0);
    }

    #[test]
    fn optimizer_flow() {
        let key = AffineKey::new(123);
        let bounds = array![[-5.0, 5.0], [-5.0, 5.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(16)
            | ModelStage::Enn(3)
            | AcqStage::ucb_sense(1.0, Minimize);

        let (warmup, key) = pipe.build_key(bounds, key).unwrap();
        let (x_init, warmup, key) = warmup.design_step(4, key).unwrap();
        assert_eq!(x_init.nrows(), 4);

        let y_init = x_init
            .map_axis(ndarray::Axis(1), |r| r[0].powi(2) + r[1].powi(2))
            .insert_axis(ndarray::Axis(1));

        let (ready, key) = warmup
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap();
        let branch_ready = ready.clone();
        assert!(ready.shares_storage(&branch_ready));

        let (pending, ticket, key) = ready.ask_step(2, key).unwrap();
        assert_eq!(ticket.num_arms(), 2);

        let y_step = ticket
            .as_array()
            .map_axis(ndarray::Axis(1), |r| r[0].powi(2) + r[1].powi(2))
            .insert_axis(ndarray::Axis(1));

        let (ready_next, key) = pending.tell_step(ticket, &y_step.view(), key).unwrap();
        let _ = key.into_key();
        assert!(ready_next.best_y().is_some());
        assert_eq!(ready_next.num_obs(), 6);
        assert_ne!(ready_next.digest(), branch_ready.digest());
    }

    #[test]
    fn any_backend() {
        let key = AffineKey::new(77);
        let bounds = array![[-3.0, 3.0], [-3.0, 3.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(16)
            | ModelStage::Enn(3)
            | AcqStage::ucb_sense(1.0, Minimize);

        let (warmup, key) = pipe.with_backend(bounds, AnyBackend::Cpu, key).unwrap();
        assert_eq!(warmup.device_name(), "cpu");
        let (x_init, warmup, key) = warmup.design_step(4, key).unwrap();
        let y_init = x_init
            .map_axis(ndarray::Axis(1), |r| r[0].powi(2) + r[1].powi(2))
            .insert_axis(ndarray::Axis(1));
        let (ready, key) = warmup
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap();
        let (ready, key, traces) = scan_step(ready, key, 2, 2, |_, x| {
            Ok(
                x.map_axis(ndarray::Axis(1), |r| r[0].powi(2) + r[1].powi(2))
                    .insert_axis(ndarray::Axis(1)),
            )
        })
        .unwrap();
        let _ = key.into_key();
        assert_eq!(traces.len(), 2);
        assert_eq!(ready.num_obs(), 8);
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64", feature = "cuda")))]
    #[test]
    fn cuda_uncompiled() {
        let bounds = array![[-2.0, 2.0], [-2.0, 2.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(16)
            | ModelStage::Enn(3)
            | AcqStage::ucb_sense(1.0, Minimize);
        let res = pipe.with_backend(bounds, CudaBackend, AffineKey::new(9));
        assert!(res.is_err());
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn metal_backend() {
        let key = AffineKey::new(2026);
        let bounds = array![[-5.0, 5.0], [-5.0, 5.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(64)
            | ModelStage::Enn(3)
            | AcqStage::ucb_sense(1.0, Minimize);

        let (warmup, key) = pipe
            .with_backend(bounds.clone(), MetalBackend, key)
            .unwrap();
        assert_eq!(warmup.device_name(), "metal");
        assert_eq!(warmup.init_progress(), Some((0, 4)));

        let (x_init, warmup, key) = warmup.design_step(4, key).unwrap();
        assert_eq!(x_init.shape(), &[4, 2]);
        let y_init = x_init
            .map_axis(ndarray::Axis(1), |r| {
                (r[0] - 1.25).powi(2) + (r[1] + 0.75).powi(2)
            })
            .insert_axis(ndarray::Axis(1));

        let (ready, key) = warmup
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap();
        assert_eq!(ready.num_obs(), 4);
        assert_eq!(ready.init_progress(), None);

        let parent = ready.clone();
        assert!(ready.shares_storage(&parent));
        let parent_digest = parent.digest();

        // Multi-arm (num_arms = 4) and candidates = 64 on live Metal GPU
        let (ready_after, key, traces) = scan_step(ready, key, 3, 4, |_, x| {
            Ok(x.map_axis(ndarray::Axis(1), |r| {
                (r[0] - 1.25).powi(2) + (r[1] + 0.75).powi(2)
            })
            .insert_axis(ndarray::Axis(1)))
        })
        .unwrap();
        assert_eq!(traces.len(), 3);
        assert_eq!(ready_after.num_obs(), 16);
        assert!(ready_after.best_y().unwrap().is_finite());
        assert_eq!(parent.digest(), parent_digest);

        // Posterior mean on live Metal GPU
        let mu = ready_after
            .engine()
            .posterior_mu(&array![[1.25, -0.75], [0.0, 0.0]].view())
            .unwrap();
        assert_eq!(mu.shape(), &[2, 1]);

        // Parallel Rayon branching over shared Metal GPU buffers
        let branch_digests = pmap_branches(parent.clone(), key, 3, |idx, opt, bkey| {
            let shift = idx as f64 * 0.5;
            let (fin, bkey, _) = scan_step(opt, bkey, 2, 2, |_, x| {
                Ok(
                    x.map_axis(ndarray::Axis(1), |r| (r[0] - shift).powi(2) + r[1].powi(2))
                        .insert_axis(ndarray::Axis(1)),
                )
            })?;
            let _ = bkey.into_key();
            Ok(fin.digest())
        })
        .unwrap();
        assert_eq!(branch_digests.len(), 3);
        assert_ne!(branch_digests[0], branch_digests[1]);
        assert_eq!(parent.digest(), parent_digest);

        // Freeze/thaw roundtrip on MetalBackend
        let frozen = ready_after.freeze().unwrap();
        let thawed = parent.thaw(&frozen).unwrap();
        assert_eq!(thawed.num_obs(), ready_after.num_obs());

        // Runtime AnyBackend::Metal selection
        let (any_opt, _) = pipe
            .with_backend(bounds, AnyBackend::Metal, AffineKey::new(99))
            .unwrap();
        assert_eq!(any_opt.device_name(), "metal");
    }

    #[test]
    fn pipeline_krig() {
        let key = AffineKey::new(51);
        let bounds = array![[-4.0, 4.0], [-4.0, 4.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(24)
            | ModelStage::Krig(KrigConfig::default())
            | AcqStage::ucb_sense(1.0, Minimize);
        let (warmup_opt, key) = pipe.build_key(bounds, key).unwrap();
        let (x_init, warmup_opt, key) = warmup_opt.design_step(4, key).unwrap();
        let y_init = x_init
            .map_axis(ndarray::Axis(1), |row| row[0].powi(2) + row[1].powi(2))
            .insert_axis(ndarray::Axis(1));
        let (ready_opt, key) = warmup_opt
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap();
        let (pending_opt, ticket, key) = ready_opt.ask_step(2, key).unwrap();
        let y_step = ticket
            .as_array()
            .map_axis(ndarray::Axis(1), |row| row[0].powi(2) + row[1].powi(2))
            .insert_axis(ndarray::Axis(1));
        let (ready_opt, key) = pending_opt.tell_step(ticket, &y_step.view(), key).unwrap();
        let _ = key.into_key();
        assert!(ready_opt.best_y().unwrap().is_finite());
    }

    #[test]
    fn pipeline_coreset() {
        let key = AffineKey::new(61);
        let bounds = array![[-4.0, 4.0], [-4.0, 4.0]];
        let pipe = InitStage::Lhd(4)
            | PerturbStage::Raasp(24)
            | ModelStage::SignedCoreset(SignedCoresetConfig::default())
            | AcqStage::ucb_sense(1.0, Minimize);
        let (warmup_opt, key) = pipe.build_key(bounds, key).unwrap();
        let (x_init, warmup_opt, key) = warmup_opt.design_step(4, key).unwrap();
        let y_init = x_init
            .map_axis(ndarray::Axis(1), |row| row[0].powi(2) + row[1].powi(2))
            .insert_axis(ndarray::Axis(1));
        let (ready_opt, key) = warmup_opt
            .activate_ready(&x_init.view(), &y_init.view(), key)
            .unwrap();
        let (pending_opt, ticket, key) = ready_opt.ask_step(2, key).unwrap();
        let y_step = ticket
            .as_array()
            .map_axis(ndarray::Axis(1), |row| row[0].powi(2) + row[1].powi(2))
            .insert_axis(ndarray::Axis(1));
        let (ready_opt, key) = pending_opt.tell_step(ticket, &y_step.view(), key).unwrap();
        let _ = key.into_key();
        assert!(ready_opt.best_y().unwrap().is_finite());
    }
}
