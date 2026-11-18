use super::FbtModel;
use super::bo_report::{finish_bo, record_stage, validate_tasks};
use super::bo_task::{BoConfig, Mhc4Task, condition_seed, learning_checkpoint, validate_task};
use super::readout::Mhc4Evaluation;
use super::weights::WeightBackup;
use crate::capture::CudaResult;
use baux::artifact::json::{Value, json};
use baux::semantics::gaussian::{ZIGGURAT, bits as gaussian_bits};
use baux::semantics::optimizer::surrogate::{AcquisitionRule, PoolSelection};
use baux::semantics::optimizer::{
    MAX_HISTORY, NeighborValueEstimator, RadiusController, splitmix64,
};
use baux::semantics::tensor::key as tensor_key;
use baux_cuda_device::ScoreStats;
use std::fs;
use std::io::{BufWriter, Write};

const SKETCH_DIM: usize = 64;
const PROPOSAL_SEED_XOR: u64 = 0x8ebc_6af0_9c88_c6e3;
const ZIGGURAT_TAIL_R: f32 = 3.654_152_9;
const UNIFORM_SCALE: f32 = 0.000_000_059_604_645;

#[inline]
fn uniform_open(bits: u32) -> f32 {
    ((((bits >> 8) + 1) as f32) * UNIFORM_SCALE).min(0.999_999_94)
}

fn sample_tail(seed: u64, key: u64, element: u64, attempt: u32, signed: i32) -> f32 {
    let mut tail = 0_u32;
    loop {
        let x = -uniform_open(gaussian_bits(
            seed,
            key,
            element,
            attempt.wrapping_add(tail),
            1,
        ))
        .ln()
            / ZIGGURAT_TAIL_R;
        let y = -uniform_open(gaussian_bits(
            seed,
            key,
            element,
            attempt.wrapping_add(tail),
            2,
        ))
        .ln();
        if 2.0 * y >= x * x {
            return if signed < 0 {
                -ZIGGURAT_TAIL_R - x
            } else {
                ZIGGURAT_TAIL_R + x
            };
        }
        tail = tail.wrapping_add(1);
    }
}

fn sample_normal(seed: u64, key: u64, element: u64) -> f64 {
    let tables = &*ZIGGURAT;
    let mut attempt = 0_u32;
    loop {
        let bits = gaussian_bits(seed, key, element, attempt, 0);
        let signed = bits as i32;
        let layer = (bits & 255) as usize;
        let magnitude = if signed < 0 {
            (!bits).wrapping_add(1)
        } else {
            bits
        };
        let sample = signed as f32 * tables.widths[layer];
        if magnitude < tables.thresholds[layer] {
            return f64::from(sample);
        }
        if layer == 0 {
            return f64::from(sample_tail(seed, key, element, attempt, signed));
        }
        let u = uniform_open(gaussian_bits(seed, key, element, attempt, 1));
        let density =
            tables.densities[layer] + u * (tables.densities[layer - 1] - tables.densities[layer]);
        if density < (-0.5 * sample * sample).exp() {
            return f64::from(sample);
        }
        attempt = attempt.wrapping_add(1);
    }
}

fn unit_direction(seed: u64) -> [f64; SKETCH_DIM] {
    const FAMILIES: [&str; 8] = [
        "embedding_readout",
        "qkv",
        "attention_output",
        "router",
        "expert_gate_up",
        "expert_down",
        "mhc_attention_predictor",
        "mhc_moe_predictor",
    ];
    let mixed = seed ^ PROPOSAL_SEED_XOR;
    let mut vec = [0.0_f64; SKETCH_DIM];
    let mut norm_sq = 0.0_f64;
    for (idx, slot) in vec.iter_mut().enumerate() {
        let key = tensor_key(FAMILIES[idx % FAMILIES.len()]);
        let draw = sample_normal(mixed, key, idx as u64);
        *slot = draw;
        norm_sq += draw * draw;
    }
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = norm_sq.sqrt().recip();
        for value in &mut vec {
            *value *= inv;
        }
    } else {
        vec[0] = 1.0;
    }
    vec
}

#[derive(Clone, Copy)]
struct StepRecord {
    base_slot: usize,
    radius: f32,
    seed: u64,
}

/// Host-only O(H) geometry tracker over the exact `materialize_gaussian` PRNG
/// stream so candidate pools receive distinct, Euclidean-consistent squared
/// distances to every history slot without extra GPU memory.
struct SeedGeometry {
    steps: Vec<StepRecord>,
    coords: Vec<[f64; SKETCH_DIM]>,
}

impl SeedGeometry {
    fn new() -> Self {
        Self {
            steps: vec![
                StepRecord {
                    base_slot: usize::MAX,
                    radius: 0.0,
                    seed: 0,
                };
                MAX_HISTORY
            ],
            coords: vec![[0.0; SKETCH_DIM]; MAX_HISTORY],
        }
    }

    fn candidate(&self, base_slot: usize, radius: f32, seed: u64) -> [f64; SKETCH_DIM] {
        let r = f64::from(radius);
        let dir = unit_direction(seed);
        let mut coord = self.coords[base_slot];
        for (value, step) in coord.iter_mut().zip(dir) {
            *value += r * step;
        }
        coord
    }

    fn distance_row(
        &self,
        history_len: usize,
        base_slot: usize,
        radius: f32,
        seed: u64,
        coord: &[f64; SKETCH_DIM],
    ) -> Vec<f64> {
        let r2 = f64::from(radius).powi(2);
        (0..history_len)
            .map(|j| {
                if j == base_slot {
                    r2
                } else if self.steps[j].base_slot == base_slot
                    && self.steps[j].seed == seed
                    && self.steps[j].radius.to_bits() == radius.to_bits()
                {
                    0.0
                } else {
                    let mut d2 = 0.0_f64;
                    for (a, b) in coord.iter().zip(&self.coords[j]) {
                        let diff = a - b;
                        d2 += diff * diff;
                    }
                    d2.max(0.0)
                }
            })
            .collect()
    }

    fn record(
        &mut self,
        slot: usize,
        base_slot: usize,
        radius: f32,
        seed: u64,
        coord: [f64; SKETCH_DIM],
    ) {
        self.steps[slot] = StepRecord {
            base_slot,
            radius,
            seed,
        };
        self.coords[slot] = coord;
    }
}

pub(super) fn configure_task(task: &Mhc4Task, model: &mut FbtModel) -> CudaResult<()> {
    if let Some(corpus) = &task.corpus {
        model.configure_causal(&corpus.batch)
    } else {
        model.configure_mhc4(&task.prompt, task.targets.len(), Some(&task.targets))
    }
}

struct RoundProposal {
    round_radius: f32,
    root: u64,
    proposal_seed: u64,
    selected: usize,
    coord: [f64; SKETCH_DIM],
    geometry_row: Vec<f64>,
    selection: PoolSelection,
    acquisition_score: f32,
    candidate_mean: f32,
    candidate_se: f32,
    incumbent_mean: f32,
    incumbent_se: f32,
    initializing: bool,
    proposal_ms: f32,
}

pub(super) struct BoLoop {
    pub(super) controller: RadiusController,
    pub(super) history: NeighborValueEstimator,
    geometry: SeedGeometry,
    current_stats: ScoreStats,
    current_nlls: Vec<f32>,
    pub(super) best_reward: f32,
    pub(super) accepted_rounds: usize,
    pub(super) round_wall: f64,
    pub(super) proposal_ms: f32,
    pub(super) eval_ms: f32,
    pub(super) incumbent_ms: f32,
    pub(super) restore_ms: f32,
    pub(super) candidate_tokens: usize,
    pub(super) incumbent_tokens: usize,
    pub(super) committed_tokens: usize,
    pub(super) total_observations: usize,
    pub(super) observations: Vec<Value>,
    pub(super) stage_profiles: Vec<Value>,
    pub(super) validation_records: Vec<Value>,
    pub(super) candidate: Option<Mhc4Evaluation>,
    pub(super) stats: Option<ScoreStats>,
}

fn pair_response(
    cfg: &BoConfig,
    incumbent_nlls: &[f32],
    candidate_nlls: &[f32],
    evaluated: &mut Mhc4Evaluation,
) -> CudaResult<(Vec<f32>, f32, f32)> {
    if candidate_nlls.len() != incumbent_nlls.len() || candidate_nlls.is_empty() {
        return Err("CUDA mHC-4 paired patch response shape changed".into());
    }
    if cfg.window_tokens.is_some() {
        let estimate = evaluated
            .estimate
            .ok_or("CUDA causal objective omitted its paired estimate")?;
        return Ok((
            evaluated
                .patch_gains
                .take()
                .ok_or("CUDA causal objective omitted patch responses")?,
            estimate
                .improvement
                .ok_or("CUDA causal objective omitted paired gain")?,
            estimate
                .paired_variance
                .ok_or("CUDA causal objective omitted paired variance")?,
        ));
    }
    let responses = incumbent_nlls
        .iter()
        .zip(candidate_nlls)
        .map(|(inc, cand)| inc - cand)
        .collect::<Vec<_>>();
    let n = responses.len() as f64;
    let mean = responses.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let variance = if responses.len() > 1 {
        responses
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (n * (n - 1.0))
    } else {
        0.0
    };
    Ok((responses, mean as f32, variance as f32))
}

impl BoLoop {
    fn new(cfg: &BoConfig, base_stats: ScoreStats, base_nlls: Vec<f32>) -> CudaResult<Self> {
        Ok(Self {
            controller: RadiusController::new(cfg.radius, cfg.radius_min, cfg.radius_max)?,
            // Paired Metal search is relative: the measured initial incumbent
            // is the zero origin, and accepted response means/variances
            // accumulate from it.
            history: NeighborValueEstimator::with_spec(
                0.0,
                0.0,
                cfg.acquisition_seed,
                cfg.surrogate,
            )?,
            geometry: SeedGeometry::new(),
            current_stats: base_stats,
            current_nlls: base_nlls,
            best_reward: base_stats.reward,
            accepted_rounds: 0,
            round_wall: 0.0,
            proposal_ms: 0.0,
            eval_ms: 0.0,
            incumbent_ms: 0.0,
            restore_ms: 0.0,
            candidate_tokens: 0,
            incumbent_tokens: 0,
            committed_tokens: 0,
            total_observations: 1,
            observations: Vec::with_capacity(cfg.bo_rounds),
            stage_profiles: Vec::with_capacity(cfg.stage_samples.min(cfg.bo_rounds)),
            validation_records: Vec::new(),
            candidate: None,
            stats: None,
        })
    }

    fn measure_incumbent(
        &mut self,
        cfg: &BoConfig,
        model: &mut FbtModel,
        task: &Mhc4Task,
        round_seed: u64,
        retain_fixed: bool,
    ) -> CudaResult<(ScoreStats, Vec<f32>, f32)> {
        if !retain_fixed {
            configure_task(task, model)?;
        }
        let out = if cfg.training.fixed() {
            (self.current_stats, self.current_nlls.clone(), 0.0_f32)
        } else {
            let incumbent = model.evaluate_mhc4(cfg.visits, cfg.temperature, round_seed, false)?;
            let stats = incumbent
                .stats
                .ok_or("CUDA mHC-4 round incumbent was not scored")?;
            let nlls = incumbent
                .patch_nlls
                .ok_or("CUDA mHC-4 round incumbent patch losses were not returned")?;
            self.incumbent_tokens = self
                .incumbent_tokens
                .checked_add(task.targets().len())
                .ok_or("CUDA mHC-4 incumbent token count overflow")?;
            (stats, nlls, incumbent.device_ms)
        };
        self.incumbent_ms += out.2;
        if cfg.window_tokens.is_some() {
            model.capture_pair()?;
        }
        Ok(out)
    }

    fn propose(
        &mut self,
        cfg: &BoConfig,
        model: &mut FbtModel,
        backup: &WeightBackup,
        round: usize,
    ) -> CudaResult<RoundProposal> {
        let round_radius = self.controller.radius();
        let root = cfg
            .proposal_seed
            .checked_add(round as u64)
            .ok_or("CUDA mHC-4 proposal seed overflow")?;
        let seeds = (0..cfg.pool_shape.count())
            .map(|c| cfg.pool_shape.seed(root, c))
            .collect::<Vec<_>>();
        let base_slot = self.history.base_slot();
        let history_len = self.history.len();
        let coords = seeds
            .iter()
            .map(|&seed| self.geometry.candidate(base_slot, round_radius, seed))
            .collect::<Vec<_>>();
        let geometry_f64 = seeds
            .iter()
            .zip(&coords)
            .map(|(&seed, coord)| {
                self.geometry
                    .distance_row(history_len, base_slot, round_radius, seed, coord)
            })
            .collect::<Vec<_>>();
        let incumbent_pred = self.history.incumbent_prediction()?;
        let selection = if geometry_f64.len() == 1 {
            self.history.evaluate_singleton(&geometry_f64[0])?
        } else {
            let round_acquire = cfg
                .acquisition_seed
                .checked_add(round as u64)
                .ok_or("CUDA mHC-4 acquisition seed overflow")?;
            let rule = if cfg.acquisition == "thompson" {
                AcquisitionRule::Thompson {
                    seed: round_acquire,
                }
            } else {
                AcquisitionRule::Ucb { beta: cfg.beta }
            };
            self.history
                .select_pool(&geometry_f64, round as u32, rule, None)?
        };
        let selected = selection.selected;
        let initializing = selection.initializing;
        let cand_pred = selection.candidate;
        let proposal_ms = model.weights.materialize_gaussian(
            backup,
            &model.module,
            &model.stream,
            round_radius,
            seeds[selected],
        )?;
        self.proposal_ms += proposal_ms;
        Ok(RoundProposal {
            round_radius,
            root,
            proposal_seed: seeds[selected],
            selected,
            coord: coords[selected],
            geometry_row: geometry_f64[selected].clone(),
            selection,
            acquisition_score: if initializing { 0.0 } else { cand_pred.score },
            candidate_mean: cand_pred.mean,
            candidate_se: cand_pred.standard_error,
            incumbent_mean: incumbent_pred.mean,
            incumbent_se: incumbent_pred.standard_error,
            initializing,
            proposal_ms,
        })
    }

    fn apply_decision(
        &mut self,
        cfg: &BoConfig,
        model: &mut FbtModel,
        backup: &mut WeightBackup,
        task: &Mhc4Task,
        prop: &RoundProposal,
        evaluated: &mut Mhc4Evaluation,
        incumbent_nlls: &[f32],
        rewarming: bool,
    ) -> CudaResult<(
        baux::semantics::optimizer::StepDecision,
        f32,
        f32,
        f32,
        f32,
        usize,
        f32,
    )> {
        let evaluated_stats = evaluated
            .stats
            .ok_or("CUDA mHC-4 candidate was not scored")?;
        let candidate_nlls = evaluated
            .patch_nlls
            .as_ref()
            .ok_or("CUDA mHC-4 candidate patch losses were not returned")?
            .clone();
        let (responses, paired_mean, paired_var) =
            pair_response(cfg, incumbent_nlls, &candidate_nlls, evaluated)?;
        let opt_cand = self.history.base_value() + paired_mean;
        let opt_var = paired_var;
        let pred_gain = f64::from(prop.candidate_mean) - f64::from(prop.incumbent_mean);
        let _ = rewarming;
        let decision = if prop.initializing {
            self.controller.initial_evidence(
                f64::from(opt_cand) - f64::from(self.history.base_value()),
                pred_gain,
                0.0,
            )?
        } else {
            let (controller, decision) = self.controller.evaluate_selection(
                opt_cand,
                paired_var,
                prop.round_radius,
                &prop.selection,
            )?;
            self.controller = controller;
            decision
        };
        let base_slot = self.history.base_slot();
        let (history, slot) = self.history.clone().append(
            &prop.geometry_row,
            opt_cand,
            opt_var,
            decision.accepted,
        )?;
        self.history = history;
        self.geometry.record(
            slot,
            base_slot,
            prop.round_radius,
            prop.proposal_seed,
            prop.coord,
        );
        let restore_round = if decision.accepted {
            self.accepted_rounds += 1;
            self.best_reward = evaluated_stats.reward;
            self.committed_tokens = self
                .committed_tokens
                .checked_add(task.targets().len())
                .ok_or("CUDA mHC-4 committed token count overflow")?;
            let elapsed = model.weights.commit(backup, &model.stream)?;
            model.commit_index(true);
            if cfg.training.fixed() {
                self.current_stats = evaluated_stats;
                self.current_nlls = candidate_nlls;
            }
            elapsed
        } else {
            let elapsed = model.weights.restore(backup, &model.stream)?;
            model.commit_index(false);
            elapsed
        };
        self.restore_ms += restore_round;
        self.total_observations += 1;
        Ok((
            decision,
            opt_cand,
            opt_var,
            paired_mean,
            paired_var,
            responses.len(),
            restore_round,
        ))
    }

    fn step_round(
        &mut self,
        cfg: &BoConfig,
        model: &mut FbtModel,
        backup: &mut WeightBackup,
        round: usize,
        retain_fixed: bool,
        progress: &mut BufWriter<fs::File>,
        val_progress: &mut Option<BufWriter<fs::File>>,
    ) -> CudaResult<()> {
        let iter_wall = std::time::Instant::now();
        let task = cfg.training.task(round)?;
        validate_task(&task, cfg.generated)?;
        let seed_cond = condition_seed(cfg.evaluation_seed, round)?;
        let round_seed = task.sample_seed(if cfg.training.fixed() {
            cfg.evaluation_seed
        } else {
            splitmix64(seed_cond ^ 0x7361_6d70_6c65_2d78)
        });
        let (inc_stats, inc_nlls, round_inc) =
            self.measure_incumbent(cfg, model, &task, round_seed, retain_fixed)?;
        let rewarming = self.total_observations > self.history.len();
        let prop = self.propose(cfg, model, backup, round)?;
        let mut evaluated = model.evaluate_mhc4(cfg.visits, cfg.temperature, round_seed, false)?;
        self.eval_ms += evaluated.device_ms;
        self.candidate_tokens = self
            .candidate_tokens
            .checked_add(task.targets().len())
            .ok_or("CUDA mHC-4 candidate token count overflow")?;
        let evaluated_stats = evaluated
            .stats
            .ok_or("CUDA mHC-4 candidate was not scored")?;
        let outcome = self.apply_decision(
            cfg,
            model,
            backup,
            &task,
            &prop,
            &mut evaluated,
            &inc_nlls,
            rewarming,
        )?;
        let timed_wall = iter_wall.elapsed().as_secs_f64() * 1000.0;
        record_stage(
            cfg,
            model,
            round,
            round_seed,
            outcome.0.accepted,
            &mut self.stage_profiles,
        )?;
        let observation = self.format_round(
            cfg,
            round,
            seed_cond,
            round_seed,
            &task,
            &prop,
            &inc_stats,
            &evaluated,
            &evaluated_stats,
            round_inc,
            timed_wall,
            &outcome,
        );
        writeln!(
            progress,
            "{}",
            baux::artifact::json::to_string(&observation).map_err(|e| e.to_string())?
        )
        .map_err(|e| format!("write round log: {e}"))?;
        progress
            .flush()
            .map_err(|e| format!("flush round log: {e}"))?;
        self.observations.push(observation);
        self.candidate = Some(evaluated);
        self.stats = Some(evaluated_stats);
        self.round_wall += timed_wall;
        let completed = round + 1;
        let scheduled = cfg
            .validation_interval
            .is_some_and(|interval| completed % interval == 0)
            || (cfg.window_tokens.is_none() && learning_checkpoint(completed));
        if completed < cfg.bo_rounds
            && scheduled
            && let Some(vp) = val_progress.as_mut()
        {
            self.validation_records.push(validate_tasks(
                model,
                &cfg.validation,
                cfg,
                completed,
                "checkpoint",
                vp,
            )?);
        }
        Ok(())
    }

    fn format_round(
        &self,
        cfg: &BoConfig,
        round: usize,
        seed_cond: u64,
        round_seed: u64,
        task: &Mhc4Task,
        prop: &RoundProposal,
        inc_stats: &ScoreStats,
        evaluated: &Mhc4Evaluation,
        eval_stats: &ScoreStats,
        round_inc: f32,
        timed_wall: f64,
        outcome: &(
            baux::semantics::optimizer::StepDecision,
            f32,
            f32,
            f32,
            f32,
            usize,
            f32,
        ),
    ) -> Value {
        let (decision, opt_cand, opt_var, paired_mean, paired_var, channels, restore_round) =
            outcome;
        let round_ms = prop.proposal_ms + round_inc + evaluated.device_ms + restore_round;
        json!({
            "round": round,
            "condition": {
                "task": if cfg.training.fixed() { 0 } else { round },
                "seed": seed_cond,
                "evaluation_seed": round_seed,
                "input_tokens": task.input().len(),
                "target_tokens": task.targets().len(),
                "corpus_offset": task.corpus.as_ref().map(|c| c.batch.offset),
                "source": task.corpus.as_ref().map(|c| c.source.as_str()),
                "causal": cfg.window_tokens.is_some()
            },
            "phase": if prop.initializing { "initialization" } else { "single_state_bo" },
            "radius": prop.round_radius,
            "next_radius": decision.next_radius,
            "proposal_root": prop.root,
            "proposal_seed": prop.proposal_seed,
            "selected": prop.selected,
            "acquisition_score": prop.acquisition_score,
            "predicted_mean": prop.candidate_mean,
            "predicted_standard_error": prop.candidate_se,
            "incumbent_mean": prop.incumbent_mean,
            "incumbent_standard_error": prop.incumbent_se,
            "reward": eval_stats.reward,
            "incumbent_condition_reward": inc_stats.reward,
            "incumbent_condition_nll": inc_stats.mean_nll,
            "optimizer_reward": opt_cand,
            "optimizer_variance": opt_var,
            "paired_patch_improvement": paired_mean,
            "paired_patch_variance": paired_var,
            "paired_patch_channels": channels,
            "mean_nll": eval_stats.mean_nll,
            "last_accepted_condition_reward": self.best_reward,
            "optimizer_incumbent": self.history.base_value(),
            "accepted": decision.accepted,
            "observed_improvement": decision.improvement,
            "acceptance_threshold": decision.threshold,
            "predicted_improvement": decision.predicted_improvement,
            "reliability_action": decision.action.name(),
            "agreement_ratio": decision.agreement_ratio,
            "accepted_rounds": self.accepted_rounds,
            "history": self.history.len(),
            "acceptance_rate": self.accepted_rounds as f64 / (round + 1) as f64,
            "proposal_device_ms": prop.proposal_ms,
            "incumbent_evaluation_device_ms": round_inc,
            "candidate_evaluation_device_ms": evaluated.device_ms,
            "evaluation_device_ms": round_inc + evaluated.device_ms,
            "restore_device_ms": restore_round,
            "device_ms": round_ms,
            "evaluation_wall_ms": evaluated.wall_ms,
            "wall_ms": timed_wall,
            "candidate_evaluated_tokens": self.candidate_tokens,
            "incumbent_evaluated_tokens": self.incumbent_tokens,
            "evaluated_tokens": self.candidate_tokens + self.incumbent_tokens,
            "committed_tokens": self.committed_tokens
        })
    }
}

/// Run the resident Gaussian ENN experiment with the shared host controller.
/// Optional reliability and surrogate JSON carry the resolved TOML settings.
pub fn mhc4_bo(args: &[String]) -> CudaResult<()> {
    let cfg = BoConfig::parse(args)?;
    let output = std::path::Path::new(&cfg.output_dir);
    fs::create_dir(output).map_err(|e| format!("create fresh output directory: {e}"))?;
    let mut progress = BufWriter::new(
        fs::File::create(output.join("rounds.jsonl"))
            .map_err(|e| format!("create round log: {e}"))?,
    );
    let mut val_progress = if cfg.validation.is_empty() {
        None
    } else {
        Some(BufWriter::new(
            fs::File::create(output.join("validation.jsonl"))
                .map_err(|e| format!("create validation log: {e}"))?,
        ))
    };
    let mut model = FbtModel::initialize_mhc4(cfg.model_seed, cfg.core_rows, cfg.core_context)?;
    let mut backup = model.weights.backup(&model.stream)?;
    let physical = model.weights.physical_elements();
    let logical = physical - model.weights.embedding.len() as u64;
    configure_task(&cfg.primary, &mut model)?;
    let base = model.evaluate_mhc4(
        cfg.visits,
        cfg.temperature,
        cfg.primary.sample_seed(cfg.evaluation_seed),
        false,
    )?;
    let base_stats = base.stats.ok_or("CUDA mHC-4 baseline was not scored")?;
    let base_nlls = base
        .patch_nlls
        .as_ref()
        .ok_or("CUDA mHC-4 baseline patch losses were not returned")?
        .clone();
    let mut state = BoLoop::new(&cfg, base_stats, base_nlls)?;
    if let Some(vp) = val_progress.as_mut() {
        state.validation_records.push(validate_tasks(
            &mut model,
            &cfg.validation,
            &cfg,
            0,
            "initial",
            vp,
        )?);
    }
    let retain_fixed = cfg.training.fixed() && cfg.validation.is_empty();
    for round in 0..cfg.bo_rounds {
        state.step_round(
            &cfg,
            &mut model,
            &mut backup,
            round,
            retain_fixed,
            &mut progress,
            &mut val_progress,
        )?;
    }
    if let Some(vp) = val_progress.as_mut() {
        state.validation_records.push(validate_tasks(
            &mut model,
            &cfg.validation,
            &cfg,
            cfg.bo_rounds,
            "final",
            vp,
        )?);
    }
    finish_bo(
        &cfg,
        &mut model,
        &state,
        &base,
        &base_stats,
        (logical, physical),
        retain_fixed,
        output,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use baux::semantics::optimizer::SurrogateSpec;

    #[test]
    fn distinct_rows() {
        let mut history = NeighborValueEstimator::with_spec(
            0.0,
            0.01,
            7,
            SurrogateSpec {
                neighbors: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut geom = SeedGeometry::new();
        for (idx, (radius, seed, value, accept)) in [
            (0.05_f32, 101_u64, 0.25_f32, true),
            (0.05_f32, 202_u64, -0.40_f32, false),
            (0.04_f32, 303_u64, 0.60_f32, true),
        ]
        .into_iter()
        .enumerate()
        {
            let base = history.base_slot();
            let coord = geom.candidate(base, radius, seed);
            let row = geom.distance_row(history.len(), base, radius, seed, &coord);
            assert_eq!(row.len(), idx + 1);
            assert!((row[base] - f64::from(radius).powi(2)).abs() <= 1e-12);
            let (next, slot) = history.append(&row, value, 0.01, accept).unwrap();
            history = next;
            geom.record(slot, base, radius, seed, coord);
        }
        assert_eq!(history.len(), 4);
        let base = history.base_slot();
        let radius = 0.03_f32;
        let r2 = f64::from(radius).powi(2);
        let seeds: Vec<u64> = (0..8).map(|i| 1000 + i * 17).collect();
        let rows: Vec<Vec<f64>> = seeds
            .iter()
            .map(|&seed| {
                let coord = geom.candidate(base, radius, seed);
                geom.distance_row(history.len(), base, radius, seed, &coord)
            })
            .collect();
        for row in &rows {
            assert_eq!(row.len(), history.len());
            assert_eq!(row[base], r2);
            assert!(row.iter().all(|&d| d.is_finite() && d >= 0.0));
        }
        for i in 0..rows.len() {
            for j in (i + 1)..rows.len() {
                assert_ne!(
                    rows[i], rows[j],
                    "distinct seeds {i} and {j} collapsed to identical distance rows"
                );
            }
        }
        // Re-proposing an already-recorded (base_slot, radius, seed) step
        // yields exact 0.0.
        let dup_coord = geom.candidate(1, 0.05, 202);
        let dup_row = geom.distance_row(history.len(), 1, 0.05, 202, &dup_coord);
        assert_eq!(dup_row[2], 0.0);
    }

    #[test]
    fn nondegenerate_pool() {
        let mut history = NeighborValueEstimator::with_spec(
            0.0,
            0.01,
            13,
            SurrogateSpec {
                neighbors: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut geom = SeedGeometry::new();
        for (radius, seed, value, accept) in [
            (0.05_f32, 11_u64, 0.30_f32, true),
            (0.05_f32, 22_u64, -0.50_f32, false),
            (0.05_f32, 33_u64, 0.80_f32, true),
            (0.04_f32, 44_u64, -0.20_f32, false),
            (0.04_f32, 55_u64, 1.10_f32, true),
        ] {
            let base = history.base_slot();
            let coord = geom.candidate(base, radius, seed);
            let row = geom.distance_row(history.len(), base, radius, seed, &coord);
            let (next, slot) = history.append(&row, value, 0.01, accept).unwrap();
            history = next;
            geom.record(slot, base, radius, seed, coord);
        }
        assert!(!history.is_initializing());
        let base = history.base_slot();
        let radius = 0.04_f32;
        let rows: Vec<Vec<f64>> = (0..8)
            .map(|c| {
                let seed = 5000 + c * 31;
                let coord = geom.candidate(base, radius, seed);
                geom.distance_row(history.len(), base, radius, seed, &coord)
            })
            .collect();
        let ucb = history
            .select_pool(&rows, 5, AcquisitionRule::Ucb { beta: 1.5 }, None)
            .unwrap();
        assert!(!ucb.initializing);
        let first_mean = ucb.pool_predictions[0].0;
        let first_score = ucb.pool_predictions[0].2;
        assert!(
            ucb.pool_predictions
                .iter()
                .any(|&(m, _, _)| (m - first_mean).abs() > 1e-6),
            "UCB posterior means collapsed across distinct candidate seeds"
        );
        assert!(
            ucb.pool_predictions
                .iter()
                .any(|&(_, _, s)| (s - first_score).abs() > 1e-6),
            "UCB acquisition scores collapsed across distinct candidate seeds"
        );
        let best_score = ucb
            .pool_predictions
            .iter()
            .map(|&(_, _, s)| s)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((ucb.candidate.score - best_score).abs() <= 1e-6);

        let ts = history
            .select_pool(&rows, 5, AcquisitionRule::Thompson { seed: 42 }, None)
            .unwrap();
        let ts_first = ts.pool_predictions[0].2;
        assert!(
            ts.pool_predictions
                .iter()
                .any(|&(_, _, s)| (s - ts_first).abs() > 1e-6),
            "Thompson acquisition scores collapsed across distinct candidate seeds"
        );
    }
}
