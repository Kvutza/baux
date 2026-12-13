use baux::artifact::inc;

use crate::experiment::julia::metal_step;

pub fn score_loss(exp: &str, score: f64) -> f64 {
    if exp == "tokamak-tcv" {
        (100.0 - score).max(0.0)
    } else {
        (-score).max(0.0)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum RunnerFiber {
    Unified(metal_step::MetalFiber),
    Ppo {
        ppo: Option<Box<baux_tokamak::ppo::FlatPpo>>,
        rng: Option<baux::Prng>,
        n_obj: usize,
        num_dim: usize,
        round: usize,
        best_score: f64,
        best_viol: f64,
        pending_raw: Option<Vec<f32>>,
    },
    Synthetic {
        round: usize,
        best_score: f64,
        best_viol: f64,
        num_dim: usize,
    },
}

impl RunnerFiber {
    pub(super) fn prepare_proposal(&mut self) -> Result<Vec<u16>, String> {
        match self {
            Self::Unified(m) => m.prepare_proposal(),
            Self::Ppo {
                ppo,
                rng,
                num_dim,
                pending_raw,
                ..
            } => {
                if pending_raw.is_some() {
                    return Err("PPO proposal already pending".into());
                }
                let model = ppo.as_ref().ok_or("PPO state missing")?;
                let prng = rng.take().ok_or("PPO PRNG missing")?;
                let mut unit = vec![0.0f64; *num_dim];
                let (raw_u, next_rng) = model.sample_unit(false, prng, &mut unit)?;
                *rng = Some(next_rng);
                *pending_raw = Some(raw_u);
                Ok(unit
                    .into_iter()
                    .map(|u| baux_engine::encode_half((u as f32).clamp(0.0, 1.0)))
                    .collect())
            }
            Self::Synthetic { round, num_dim, .. } => {
                let r = (*round + 1) as u16;
                Ok(vec![r.wrapping_mul(1009); *num_dim])
            }
        }
    }

    pub(super) fn commit_eval(
        &mut self,
        outcome: &inc::EvalOutcome,
        loss_fn: &dyn Fn(f64) -> f64,
    ) -> Result<inc::StepRecord, String> {
        match self {
            Self::Unified(m) => m.commit_eval(outcome, loss_fn),
            Self::Ppo {
                ppo,
                n_obj,
                round,
                best_score,
                best_viol,
                pending_raw,
                ..
            } => {
                let raw = pending_raw.take().ok_or("no PPO proposal to commit")?;
                let model = ppo.take().ok_or("PPO state missing")?;
                let sc = crate::experiment::julia::driver::scalar_score(&outcome.scores, 0, *n_obj);
                let (next_model, _) = model.observe(&raw, sc)?;
                *ppo = Some(Box::new(next_model));
                *round += 1;
                let accepted = sc > *best_score;
                if accepted {
                    *best_score = sc;
                    *best_viol = outcome.viol;
                }
                Ok(inc::StepRecord {
                    eval_scores: outcome.scores.clone(),
                    eval_viol: outcome.viol,
                    best_score: *best_score,
                    best_viol: *best_viol,
                    accepted,
                    cost_us: outcome.cost_us,
                })
            }
            Self::Synthetic {
                round,
                best_score,
                best_viol,
                ..
            } => {
                *round += 1;
                let sc = outcome.scores[0];
                let accepted = sc > *best_score;
                if accepted {
                    *best_score = sc;
                    *best_viol = outcome.viol;
                }
                Ok(inc::StepRecord {
                    eval_scores: outcome.scores.clone(),
                    eval_viol: outcome.viol,
                    best_score: *best_score,
                    best_viol: *best_viol,
                    accepted,
                    cost_us: outcome.cost_us,
                })
            }
        }
    }

    pub(super) fn replay_prefix(
        &mut self,
        steps: &[inc::StepRecord],
        loss_fn: &dyn Fn(f64) -> f64,
    ) -> Result<(), String> {
        match self {
            Self::Unified(m) => m.replay_prefix(steps, loss_fn),
            Self::Ppo { .. } => {
                for step in steps {
                    let _ = self.prepare_proposal()?;
                    let outcome = inc::EvalOutcome {
                        scores: step.eval_scores.clone(),
                        viol: step.eval_viol,
                        cost_us: step.cost_us,
                    };
                    let _ = self.commit_eval(&outcome, loss_fn)?;
                }
                Ok(())
            }
            Self::Synthetic {
                round,
                best_score,
                best_viol,
                ..
            } => {
                *round = steps.len();
                if let Some(last) = steps.last() {
                    *best_score = last.best_score;
                    *best_viol = last.best_viol;
                }
                Ok(())
            }
        }
    }
}
