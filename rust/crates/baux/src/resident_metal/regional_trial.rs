//! Small resident workload for checking the complete multi-start lifecycle.
//! This synthetic experiment is not evidence of training quality or scaling.
use super::*;
use crate::hash::{Prng, prng};
use crate::optimizer::multi_tr::SharingPolicy;
use baux::semantics::optimizer::portfolio::Allocation;
use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub struct RegionalTrial {
    pub dimensions: usize,
    pub regions: usize,
    pub evaluations: usize,
    pub seed: u64,
    pub allocation: Allocation,
    pub sharing: SharingPolicy,
    pub clustered: bool,
}

pub struct RegionalEvidence {
    pub trace: Vec<(usize, f64)>,
    pub seconds: f64,
    pub proposal_seconds: f64,
    pub objective_seconds: f64,
    pub tell_seconds: f64,
    pub final_sync_seconds: f64,
    pub resident_bytes: u64,
    pub region_evaluations: Vec<usize>,
    pub restarts: usize,
    pub delivered_imports: u64,
    pub device: String,
}

struct Objective {
    runtime: Arc<Runtime>,
    pipeline: ComputePipelineState,
    output: Buffer,
    dimensions: usize,
}

impl Objective {
    fn evaluate(&self, row: &Buffer) -> Result<f32, String> {
        let spec = baux::semantics::ir::bo::bo_regobj();
        let count = self.dimensions as u32;
        let l = baux::semantics::ir::metal::launch(&spec, &[("count", count)])?;
        let command = self.runtime.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(row), 0);
        encoder.set_buffer(1, Some(&self.output), 0);
        encoder.set_bytes(2, size_of::<u32>() as u64, (&count as *const u32).cast());
        encoder.dispatch_thread_groups(
            metal::MTLSize::new(
                u64::from(l.groups[0]),
                u64::from(l.groups[1]),
                u64::from(l.groups[2]),
            ),
            metal::MTLSize::new(u64::from(l.threads), 1, 1),
        );
        encoder.end_encoding();
        finish(command)?;
        let value = read::<f32>(&self.output, 1)[0];
        if !value.is_finite() {
            return Err("nonfinite regional objective".into());
        }
        Ok(value)
    }

    fn start(&self, mut rng: Prng) -> Result<(SearchState, Prng), String> {
        let mut base = Vec::with_capacity(self.dimensions);
        for _ in 0..self.dimensions {
            let (next_rng, value) = rng.range_f32(-0.75, 0.75);
            rng = next_rng;
            base.push((value.to_bits() >> 16) as u16);
        }
        let value = self.evaluate(&self.runtime.buffer_with(&base))?;
        let state = SearchState::new(
            &base,
            value,
            0.0,
            vec![ParamBlock::new(1, 0, base.len(), 0.25, 1.0)?],
            8,
            1,
            TRLengthConfig::new(0.2, 0.005, 0.8),
        )?;
        Ok((state, rng))
    }
}

pub fn regional_trial(config: RegionalTrial) -> Result<RegionalEvidence, String> {
    if config.dimensions == 0
        || config.dimensions > 65536
        || config.regions == 0
        || config.regions > 32
        || config.evaluations < config.regions + 4
    {
        return Err("regional trial requires dimensions 1..=65536, regions 1..=32 and at least regions+4 evaluations".into());
    }
    autoreleasepool(|| run_trial(config))
}

fn seed_regions(
    objective: &Objective,
    config: RegionalTrial,
) -> Result<(Vec<SearchState>, Prng), String> {
    let mut starts_rng = prng(config.seed);
    let mut states = Vec::with_capacity(config.regions);
    for _ in 0..config.regions {
        if config.clustered {
            let (st, _) = objective.start(prng(config.seed))?;
            states.push(st);
        } else {
            let (st, next_rng) = objective.start(starts_rng)?;
            starts_rng = next_rng;
            states.push(st);
        }
    }
    Ok((states, starts_rng))
}

fn eval_round(
    search: RegionalSearch,
    objective: &Objective,
    seed: u64,
    evaluation: usize,
) -> Result<(RegionalSearch, usize, [Duration; 3]), String> {
    let mut ask = RoundConfig::default();
    ask.surrogate.neighbors = 1;
    ask.acquisition.seed = seed.wrapping_add(evaluation as u64);
    let t0 = Instant::now();
    let (search, proposal) = search.ask(crate::hash::splitmix64(ask.acquisition.seed), ask)?;
    let d_prop = t0.elapsed();
    let t1 = Instant::now();
    let value = objective.evaluate(&search.buffer(&proposal)?)?;
    let d_obj = t1.elapsed();
    let t2 = Instant::now();
    let (search, _decision) = search.tell(&proposal, value, 0.0)?;
    let d_tell = t2.elapsed();
    Ok((
        search,
        proposal.ticket().region.slot,
        [d_prop, d_obj, d_tell],
    ))
}

fn run_trial(config: RegionalTrial) -> Result<RegionalEvidence, String> {
    let runtime = Runtime::shared()?;
    let spec = baux::semantics::ir::bo::bo_regobj();
    let msl = baux::semantics::ir::metal::emit_metal(&spec)?;
    let objective = Objective {
        pipeline: runtime.precise(&msl, "regional-objective", spec.name)?,
        output: runtime.buffer::<f32>(1),
        runtime,
        dimensions: config.dimensions,
    };
    let (states, mut starts_rng) = seed_regions(&objective, config)?;
    let mut search = RegionalSearch::with_sharing(states, config.allocation, config.sharing)?;
    let mut best = search.best().1;
    let mut trace = vec![(config.regions, best)];
    let mut counts = vec![1; config.regions];
    let mut restarts = 0;
    let start = Instant::now();
    let mut times = [Duration::ZERO; 3];
    for evaluation in config.regions..config.evaluations {
        if evaluation == config.evaluations / 2 {
            let slot = (search.best().0 + 1) % config.regions;
            let (st, next_rng) = objective.start(starts_rng)?;
            starts_rng = next_rng;
            search = search.restart(slot, st)?;
            counts[slot] += 1;
            restarts += 1;
        } else {
            let (next_search, slot, dt) = eval_round(search, &objective, config.seed, evaluation)?;
            search = next_search;
            for i in 0..3 {
                times[i] += dt[i];
            }
            counts[slot] += 1;
        }
        best = best.max(search.best().1);
        trace.push((evaluation + 1, best));
    }
    let sync_start = Instant::now();
    for slot in 0..config.regions {
        search = search.flush_sharing(slot)?;
    }
    Ok(RegionalEvidence {
        trace,
        seconds: start.elapsed().as_secs_f64(),
        proposal_seconds: times[0].as_secs_f64(),
        objective_seconds: times[1].as_secs_f64(),
        tell_seconds: times[2].as_secs_f64(),
        final_sync_seconds: sync_start.elapsed().as_secs_f64(),
        resident_bytes: search.memory_bytes(),
        region_evaluations: counts,
        restarts,
        delivered_imports: search.delivered_imports(),
        device: objective.runtime.info().name.clone(),
    })
}
