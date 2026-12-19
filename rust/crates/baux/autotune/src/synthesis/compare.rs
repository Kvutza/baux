//! Paired steady-state runs with matched step counters.

use super::super::ab::{AbVerdict, BenchConfig, verdict};
use super::Workload;
use ::executor::target::State;
use ::synth::synth::{ErrorStats, Interface, Tolerance};
use baux::artifact::autotune::elapsed_ns;

pub(super) fn interface<W: Workload>(model: &W::Model) -> Result<Interface, String> {
    let (plan, specs) = W::parts(model);
    Interface::new(plan, specs)
}

/// Validate twice per case to include feedback into later updates. Check at
/// each step so a later overwrite cannot mask a bad intermediate state.
pub(super) fn validate<W: Workload>(
    job: &W,
    base: &W::Model,
    cand: &W::Model,
    io: &Interface,
    case: usize,
    tol: Tolerance,
) -> Result<ErrorStats, String> {
    if *io != interface::<W>(cand)? {
        return Err("incompatible persistent inputs or outputs".into());
    }
    let mut a = job.load(base, case)?;
    let mut b = job.load(cand, case)?;
    io.compare(&a, &b, Tolerance::default())?;
    let mut result = ErrorStats::default();
    for _ in 0..2 {
        a = job.run(base, a)?;
        b = job.run(cand, b)?;
        let stats = io.compare(&a, &b, tol)?;
        result.elements += stats.elements;
        result.max_abs = result.max_abs.max(stats.max_abs);
        result.max_rel = result.max_rel.max(stats.max_rel);
    }
    Ok(result)
}

fn sample<W: Workload>(
    job: &W,
    plan: &W::Model,
    mut state: State<W::Device>,
    count: usize,
    times: &mut Vec<f64>,
) -> Result<State<W::Device>, String> {
    for _ in 0..count {
        let mut next = Err(String::new());
        let ns = elapsed_ns(|| {
            next = job.run(plan, state);
        });
        state = next?;
        times.push(ns);
    }
    Ok(state)
}

/// Each arm owns a fresh, pre-warmed state. Matched A/B/B/A blocks advance
/// both optimizers through the identical sequence of batches and updates.
/// Host comparison, setup, compilation and input seeding are outside timing.
pub(super) fn measure<W: Workload>(
    job: &W,
    base: &W::Model,
    cand: &W::Model,
    io: &Interface,
    cfg: BenchConfig,
    tol: Tolerance,
) -> Result<AbVerdict, String> {
    let mut a = job.load(base, 0)?;
    let mut b = job.load(cand, 0)?;
    for _ in 0..cfg.warmup {
        a = job.run(base, a)?;
        b = job.run(cand, b)?;
    }
    io.compare(&a, &b, tol)?;
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    for _ in 0..cfg.pairs {
        a = sample(job, base, a, cfg.iters, &mut ta)?;
        b = sample(job, cand, b, cfg.iters, &mut tb)?;
        b = sample(job, cand, b, cfg.iters, &mut tb)?;
        a = sample(job, base, a, cfg.iters, &mut ta)?;
    }
    io.compare(&a, &b, tol)?;
    Ok(verdict(cfg, ta, tb))
}
