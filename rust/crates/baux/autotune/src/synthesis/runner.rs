//! Dense and mHC4 training adapters for whole-program plan selection.

use super::{Experiment, Selection, Workload};
use baux_bayesop::lower::{MhcPlan, TrainPlan, dense::TrainSource, mhc::MhcSource};
use baux_ir::plan::CompiledPlan;
use baux_ir::synth::{Algorithm, Choice, Kernels, Policy};
use baux_ir::target::{State, Target};

/// Seed, learning rates, and two matched `(tokens, labels)` batches for dense
/// whole-plan validation and ABBA timing.
#[derive(Clone, Copy, Debug)]
pub struct DenseCfg<'a> {
    pub seed: u64,
    pub lr: f32,
    pub elr: f32,
    pub batches: [(&'a [u32], &'a [u32]); 2],
}

/// Seed, learning rates, and two matched `(tokens, labels)` batches for mHC4
/// whole-plan validation and ABBA timing.
#[derive(Clone, Copy, Debug)]
pub struct MhcJobCfg<'a> {
    pub seed: u64,
    pub lr: f32,
    pub elr: f32,
    pub batches: [(&'a [u32], &'a [u32]); 2],
}

struct DenseJob<'a, F> {
    source: TrainSource,
    cfg: DenseCfg<'a>,
    target: F,
}

impl<T: Target<Err = String>, F: Fn() -> Result<T, String>> Workload for DenseJob<'_, F> {
    type Device = T;
    type Model = TrainPlan;

    fn choices(&self, policy: Policy) -> Vec<Choice> {
        policy.choices(&[Algorithm::Original])
    }

    fn build(&self, c: Choice, p: Policy) -> Result<TrainPlan, String> {
        if c.algorithm != Algorithm::Original {
            return Err("dense training only supports original algorithm".into());
        }
        let mut plan = self.source.clone().compile(c.recipe)?;
        p.specialize(&mut plan.plan, &mut plan.specs, c.rank)?;
        Ok(plan)
    }

    fn parts(model: &TrainPlan) -> (&CompiledPlan, &Kernels) {
        (&model.plan, &model.specs)
    }

    fn load(&self, m: &TrainPlan, case: usize) -> Result<State<T>, String> {
        let mut st = State::new((self.target)()?, m.plan.clone(), &m.specs, vec![])?;
        m.init_state(
            &mut st,
            self.cfg.seed.wrapping_add(case as u64),
            self.cfg.lr,
            self.cfg.elr,
        )?;
        let (tok, lbl) = self.cfg.batches[case % 2];
        m.write_batch(&mut st, tok, lbl)?;
        Ok(st)
    }

    fn run(&self, m: &TrainPlan, mut st: State<T>) -> Result<State<T>, String> {
        let step = st.step();
        m.rotate_kacz(&mut st, step)?;
        st.run()
    }
}

struct MhcJob<'a, F> {
    source: MhcSource,
    cfg: MhcJobCfg<'a>,
    target: F,
}

impl<T: Target<Err = String>, F: Fn() -> Result<T, String>> Workload for MhcJob<'_, F> {
    type Device = T;
    type Model = MhcPlan;

    fn choices(&self, policy: Policy) -> Vec<Choice> {
        policy.choices(&[Algorithm::Original])
    }

    fn build(&self, c: Choice, p: Policy) -> Result<MhcPlan, String> {
        if c.algorithm != Algorithm::Original {
            return Err("mHC training only supports original algorithm".into());
        }
        let mut plan = self.source.clone().compile(c.recipe)?;
        p.specialize(&mut plan.plan, &mut plan.specs, c.rank)?;
        Ok(plan)
    }

    fn parts(model: &MhcPlan) -> (&CompiledPlan, &Kernels) {
        (&model.plan, &model.specs)
    }

    fn load(&self, m: &MhcPlan, case: usize) -> Result<State<T>, String> {
        let mut st = State::new((self.target)()?, m.plan.clone(), &m.specs, vec![])?;
        m.init_mhc(
            &mut st,
            self.cfg.seed.wrapping_add(case as u64),
            self.cfg.lr,
            self.cfg.elr,
        )?;
        Ok(st)
    }

    fn run(&self, m: &MhcPlan, st: State<T>) -> Result<State<T>, String> {
        let step = st.step();
        let (tok, lbl) = self.cfg.batches[(step as usize) % 2];
        let (st, _) = m.step_mhc(st, tok, lbl, self.cfg.seed.wrapping_add(step))?;
        Ok(st)
    }
}

impl Experiment {
    /// Select a validated dense [`TrainPlan`] from a pre-allocation
    /// [`TrainSource`].
    pub fn select_train<T: Target<Err = String>>(
        &self,
        source: TrainSource,
        cfg: DenseCfg<'_>,
        target: impl Fn() -> Result<T, String>,
    ) -> Result<Selection<TrainPlan>, String> {
        self.select(&DenseJob {
            source,
            cfg,
            target,
        })
    }

    /// Select a validated [`MhcPlan`] from a pre-allocation [`MhcSource`].
    pub fn select_mhc<T: Target<Err = String>>(
        &self,
        source: MhcSource,
        cfg: MhcJobCfg<'_>,
        target: impl Fn() -> Result<T, String>,
    ) -> Result<Selection<MhcPlan>, String> {
        self.select(&MhcJob {
            source,
            cfg,
            target,
        })
    }
}
