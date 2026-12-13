//! Validated candidate promotion against a fixed reference.

use super::super::{AbVerdict, BenchConfig};
use super::{Workload, compare, history};
use baux_ir::synth::{Choice, ErrorStats, Interface, Policy, Tolerance};
use std::collections::HashSet;
use std::path::PathBuf;

/// A budget counts unique compiled programs. Declined and failed trials
/// remain visible in the report. No resident model supplied by a caller is run.
#[derive(Clone, Debug)]
pub struct Experiment {
    pub policy: Policy,
    pub bench: BenchConfig,
    pub tolerance: Tolerance,
    pub budget: usize,
    pub device: String,
    pub history: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct Trial {
    pub choice: Choice,
    pub incumbent: Choice,
    pub launches: usize,
    pub scratch: u64,
    pub error: ErrorStats,
    pub verdict: Option<AbVerdict>,
    pub rejection: Option<String>,
}

/// The returned model has no mutated state from validation or profiling.
#[derive(Debug)]
pub struct Selection<P> {
    pub model: P,
    pub winner: Choice,
    pub trials: Vec<Trial>,
    pub duplicates: usize,
    pub hint: Option<Choice>,
    pub cache_error: Option<String>,
}

struct Race<'a, W: Workload> {
    job: &'a W,
    cfg: &'a Experiment,
    oracle: W::Model,
    io: Interface,
    best: Option<W::Model>,
    seen: HashSet<String>,
}

impl<W: Workload> Race<'_, W> {
    #[must_use]
    fn attempt(mut self, trial: &mut Trial) -> (Self, Result<bool, String>) {
        let res = (|| -> Result<bool, String> {
            let cfg = self.cfg;
            let candidate = self.job.build(trial.choice, cfg.policy)?;
            let (plan, _) = W::parts(&candidate);
            trial.launches = plan.steps.len();
            trial.scratch = plan.scratch_bytes();
            if trial.scratch > cfg.policy.scratch {
                return Err("scratch budget exceeded".into());
            }
            let fingerprint = history::digest::<W>(&candidate, cfg.policy.hardware)?;
            if !self.seen.insert(fingerprint) {
                return Ok(false);
            }
            trial.error = compare::validate(
                self.job,
                &self.oracle,
                &candidate,
                &self.io,
                0,
                cfg.tolerance,
            )?;
            let current = self.best.as_ref().unwrap_or(&self.oracle);
            let verdict = compare::measure(
                self.job,
                current,
                &candidate,
                &self.io,
                cfg.bench,
                cfg.tolerance,
            )?;
            if verdict.promoted {
                let extra = compare::validate(
                    self.job,
                    &self.oracle,
                    &candidate,
                    &self.io,
                    1,
                    cfg.tolerance,
                )?;
                trial.error.elements += extra.elements;
                trial.error.max_abs = trial.error.max_abs.max(extra.max_abs);
                trial.error.max_rel = trial.error.max_rel.max(extra.max_rel);
                self.best = Some(candidate);
            }
            trial.verdict = Some(verdict);
            Ok(true)
        })();
        (self, res)
    }
}

fn prioritize(choices: &mut [Choice], winner: Choice) {
    if let Some(i) = choices.iter().position(|c| {
        c.algorithm == winner.algorithm && c.recipe == winner.recipe && c.rank.is_some()
    }) {
        choices[..=i].rotate_right(1);
    }
}

impl Experiment {
    pub fn new(policy: Policy, device: impl Into<String>, budget: usize) -> Self {
        Self {
            policy,
            device: device.into(),
            budget,
            history: None,
            bench: BenchConfig::default(),
            tolerance: Tolerance {
                absolute: 1e-5,
                relative: 1e-4,
            },
        }
    }

    fn check(&self) -> Result<(), String> {
        self.tolerance.validate()?;
        let b = self.bench;
        if self.device.is_empty()
            || b.warmup == 0
            || b.iters == 0
            || b.pairs == 0
            || [b.rel_margin, b.min_margin, b.max_tail, b.tail_weight]
                .iter()
                .any(|n| !n.is_finite() || *n < 0.)
        {
            return Err(
                "device, warmup, positive block counts and finite nonnegative margins required"
                    .into(),
            );
        }
        Ok(())
    }

    /// Keep the semantic reference fixed even after promoting a faster plan.
    /// This prevents the numerical tolerance from accumulating across wins.
    pub fn select<W: Workload>(&self, job: &W) -> Result<Selection<W::Model>, String> {
        self.check()?;
        let mut winner = job.baseline();
        let oracle = job.build(winner, self.policy)?;
        let io = compare::interface::<W>(&oracle)?;
        let id = history::digest::<W>(&oracle, self.policy.hardware)?;
        let key = history::Key::new::<W>(&oracle, &id, self.policy, &self.device);
        let mut choices = job.choices(self.policy);
        choices.retain(|&c| c != winner);
        let mut cache_error = None;
        let mut hint = None;
        if let Some(path) = &self.history {
            match key.prioritize(path, &mut choices) {
                Ok(hit) => hint = hit,
                Err(e) => cache_error = Some(e),
            }
        }
        let mut race = Race {
            job,
            cfg: self,
            oracle,
            io,
            best: None,
            seen: HashSet::from([id]),
        };
        let mut trials = Vec::new();
        let mut duplicates = 0;
        while trials.len() < self.budget && !choices.is_empty() {
            let choice = choices.remove(0);
            let mut trial = Trial {
                choice,
                incumbent: winner,
                launches: 0,
                scratch: 0,
                error: ErrorStats::default(),
                verdict: None,
                rejection: None,
            };
            let outcome;
            (race, outcome) = race.attempt(&mut trial);
            match outcome {
                Ok(false) => {
                    duplicates += 1;
                    continue;
                }
                Err(e) => trial.rejection = Some(e),
                Ok(true) if trial.verdict.is_some_and(|v| v.promoted) => {
                    winner = choice;
                    prioritize(&mut choices, winner);
                }
                _ => (),
            }
            if let Some(path) = &self.history
                && let Err(e) = key.record(path, &trial)
            {
                cache_error = Some(e);
            }
            trials.push(trial);
        }
        Ok(Selection {
            model: race.best.unwrap_or(race.oracle),
            winner,
            trials,
            duplicates,
            hint,
            cache_error,
        })
    }
}
