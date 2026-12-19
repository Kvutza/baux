//! Unified cross-backend step-by-step and multi-arm batch execution over
//! `UnifiedEngine` / `TypedOptimizer`.

use baux::artifact::inc::{EvalOutcome, StepRecord};
use baux::config::{ObjectivePolicy, OptimizerSpec};
use baux::optimizer::DomainFrame;
use baux::{AffineKey, Maximize, OptimizerConfig, Prng, prng};
use engine::{AnyBackend, OptBackend, TypedOptimizer, UnifiedEngine, Warmup};
use ndarray::Array2;

use super::config::scalar_score;
use super::metal::{lhd_batch, round_seed};

fn round_rng(seed: u64, round: usize) -> Prng {
    prng(round_seed(seed, round))
}

pub fn typed_warmup<B: OptBackend>(
    domain: DomainFrame,
    spec: &OptimizerSpec,
    cfg_opt: OptimizerConfig,
    policy: Option<ObjectivePolicy>,
    backend: B,
    key: AffineKey,
) -> Result<(TypedOptimizer<Maximize, Warmup, B>, AffineKey), String> {
    TypedOptimizer::from_spec(domain, cfg_opt, spec, policy, 0, Maximize, backend, key)
        .map_err(|e| e.to_string())
}

#[derive(Clone)]
pub struct MetalJobSpec {
    pub seed: u64,
    pub num_dim: usize,
    pub n_obj: usize,
    pub prototype: UnifiedEngine,
}

impl MetalJobSpec {
    pub fn with_backend(
        seed: u64,
        domain: DomainFrame,
        n_obj: usize,
        spec: &OptimizerSpec,
        cfg_opt: OptimizerConfig,
        policy: Option<ObjectivePolicy>,
        backend: AnyBackend,
    ) -> Result<Self, String> {
        let num_dim = domain.num_dim();
        let (opt, k_rem) =
            typed_warmup(domain, spec, cfg_opt, policy, backend, AffineKey::new(seed))?;
        let _ = k_rem.into_key();
        Ok(Self {
            seed,
            num_dim,
            n_obj: n_obj.max(1),
            prototype: opt.into_engine(),
        })
    }
}

pub struct MetalFiber {
    pub(crate) spec: MetalJobSpec,
    pub(crate) engine: Option<UnifiedEngine>,
    pub(crate) best_row: Vec<u16>,
    pub(crate) round: usize,
    pub(crate) best_score: f64,
    pub(crate) best_viol: f64,
    pub(crate) initial_error: f64,
    pub(crate) total_accepts: u32,
    pub(crate) worker_s: f64,
    pending_rows: Option<Vec<Vec<u16>>>,
}

impl MetalFiber {
    pub fn new(spec: MetalJobSpec) -> Self {
        let init_row = lhd_batch(round_seed(spec.seed, 1), 1, spec.num_dim)
            .into_iter()
            .next()
            .unwrap_or_default();
        let engine = Some(spec.prototype.clone());
        Self {
            spec,
            engine,
            best_row: init_row,
            round: 0,
            best_score: f64::NEG_INFINITY,
            best_viol: f64::INFINITY,
            initial_error: 0.0,
            total_accepts: 0,
            worker_s: 0.0,
            pending_rows: None,
        }
    }

    pub(crate) fn prepare_n(&mut self, max_arms: usize) -> Result<Vec<Vec<u16>>, String> {
        if self.pending_rows.is_some() {
            return Err("proposal batch already pending".into());
        }
        let eng = self.engine.take().ok_or("optimizer state missing")?;
        let want = match eng.init_progress() {
            Some((done, goal)) if goal > done => (goal - done).min(max_arms).max(1),
            _ => max_arms.max(1),
        };
        let rng = round_rng(self.spec.seed, self.round + 1);
        let (next_eng, rows, _) = eng.ask_halves(want, rng).map_err(|e| e.to_string())?;
        self.engine = Some(next_eng);
        self.pending_rows = Some(rows.clone());
        Ok(rows)
    }

    pub fn prepare_proposal(&mut self) -> Result<Vec<u16>, String> {
        let mut rows = self.prepare_n(1)?;
        rows.pop().ok_or_else(|| "empty proposal batch".into())
    }

    fn record_step(
        &mut self,
        batch_len: usize,
        scores: &[f64],
        viols: &[f64],
        cost_us: u64,
        loss_fn: &dyn Fn(f64) -> f64,
        mut on_win: impl FnMut(usize, &mut Self),
    ) -> StepRecord {
        let n_obj = self.spec.n_obj;
        self.round += 1;
        let mut accepted = false;
        let mut round_viol = viols.first().copied().unwrap_or(0.0);
        for i in 0..batch_len {
            let sc = scalar_score(scores, i, n_obj);
            let vl = viols.get(i).copied().unwrap_or(round_viol);
            if sc > self.best_score {
                self.best_score = sc;
                self.best_viol = vl;
                on_win(i, self);
                round_viol = vl;
                accepted = true;
            }
        }
        if accepted {
            self.total_accepts += 1;
        }
        if self.round == 1 {
            self.initial_error = loss_fn(self.best_score);
        }
        self.worker_s += (cost_us as f64) * 1.0e-6;
        StepRecord {
            eval_scores: scores.to_vec(),
            eval_viol: round_viol,
            best_score: self.best_score,
            best_viol: self.best_viol,
            accepted,
            cost_us,
        }
    }

    pub fn commit_batch(
        &mut self,
        scores: &[f64],
        viols: &[f64],
        cost_us: u64,
        loss_fn: &dyn Fn(f64) -> f64,
    ) -> Result<StepRecord, String> {
        let rows = self.pending_rows.take().ok_or("no proposal to commit")?;
        let eng = self.engine.take().ok_or("optimizer state missing")?;
        let n = rows.len();
        let n_obj = self.spec.n_obj;
        let rng = round_rng(self.spec.seed, self.round + 1);
        let y = Array2::from_shape_fn((n, n_obj), |(i, m)| scores[i * n_obj + m]);
        let (next_eng, _) = eng
            .tell_halves(&rows, &y.view(), None, rng)
            .map_err(|e| e.to_string())?;
        self.engine = Some(next_eng);
        Ok(
            self.record_step(n, scores, viols, cost_us, loss_fn, |i, s| {
                s.best_row.copy_from_slice(&rows[i]);
            }),
        )
    }

    pub fn commit_eval(
        &mut self,
        outcome: &EvalOutcome,
        loss_fn: &dyn Fn(f64) -> f64,
    ) -> Result<StepRecord, String> {
        self.commit_batch(&outcome.scores, &[outcome.viol], outcome.cost_us, loss_fn)
    }

    pub fn replay_prefix(
        &mut self,
        steps: &[StepRecord],
        loss_fn: &dyn Fn(f64) -> f64,
    ) -> Result<(), String> {
        for step in steps {
            let _ = self.prepare_proposal()?;
            let outcome = EvalOutcome {
                scores: step.eval_scores.clone(),
                viol: step.eval_viol,
                cost_us: step.cost_us,
            };
            let _ = self.commit_eval(&outcome, loss_fn)?;
        }
        Ok(())
    }
}
