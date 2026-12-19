use super::super::ab;
use super::super::engine::{AuditStats, RejectReason};
use super::super::ir_metal::{IrMetalHandle, IrMetalTarget};
use super::super::manifest::seed_key;
use super::cache;
use crate::engine::Tunable;
use ::uop::uop as ir;
use baux::apple_gpu::{Runtime, Target};
use baux::config::{InitStrategy, turbo_enn};
use baux::morbo::{MorboTRSettings, Rescalarize};
use baux::optimizer::BayesOptimizer;
use baux::optimizer_config::CandidateSampler;
use baux::semantics::autotune as sa;
use baux::sense::Minimize;
use baux::strategy::Strategy;
use baux::trust_region;
use engine::typestate::TypedOptimizer;
use ndarray::Array2;
use std::collections::HashMap;

pub type ChainStep<'a> = (
    &'a cache::CompiledKernel,
    &'a [(&'a str, u32)],
    &'a [f32],
    &'a [cache::SlotRef<'a>],
);

/// Tuple-slice convenience entry point delegating to [`exec_arena`].
pub fn run_chain(
    rt: &Runtime,
    arena: &cache::MetalArena,
    steps: &[ChainStep<'_>],
) -> Result<(), String> {
    let mapped: Vec<cache::ArenaStep<'_>> = steps
        .iter()
        .map(|&(kernel, env, scalars, bindings)| cache::ArenaStep {
            kernel,
            env,
            scalars,
            bindings,
            barrier: true,
        })
        .collect();
    cache::exec_arena(rt, arena, &mapped)
}

pub(crate) const fn arch_tag(target: Target) -> &'static str {
    match target {
        Target::G13 => "apple-g13",
        Target::G14 => "apple-g14",
        Target::G15 => "apple-g15",
        Target::G16 => "apple-g16",
        Target::Unknown => "apple-gpu",
    }
}

#[cfg(test)]
pub(crate) use super::super::ir_metal::fill_f32;
pub(crate) use super::super::ir_metal::synth_bufs;

pub(crate) struct SearchOut {
    pub(crate) schedule: ir::TileSchedule,
    pub(crate) sample: ab::BenchSample,
    pub(crate) stats: AuditStats,
    pub(crate) floor_ns: f64,
    pub(crate) eff: f64,
}

struct MorboBest {
    spec: ir::TileSchedule,
    handle: IrMetalHandle,
    stats: AuditStats,
    sample: ab::BenchSample,
}

fn roofline_pair(target: &IrMetalTarget, ctx: sa::ShapeContext, p50_ns: f64) -> (f64, f64) {
    match target.workload(ctx) {
        Some(work) => {
            let caps = target.caps();
            (
                sa::roofline_ns(work, caps),
                sa::roofline_eff(work, caps, p50_ns),
            )
        }
        None => (0.0, 0.0),
    }
}

fn reject_ns(best: Option<&MorboBest>, reason: &RejectReason) -> [f64; 2] {
    let base = best
        .map(|b| b.sample.score)
        .filter(|v| v.is_finite())
        .unwrap_or(1.0e8)
        .max(1.0e6);
    let pen = match reason {
        RejectReason::Spill(bytes) => base * 4.0 + f64::from(*bytes) * 1.0e3,
        RejectReason::Atomic(cnt) => base * 5.0 + f64::from(*cnt) * 1.0e3,
        RejectReason::Parity(_) => base * 6.0,
        RejectReason::Build(_) => base * 8.0,
    };
    [pen, pen]
}

#[allow(clippy::too_many_arguments)]
fn eval_morbo(
    target: &IrMetalTarget,
    spec: ir::TileSchedule,
    action: &[f64],
    ctx: sa::ShapeContext,
    bench: ab::BenchConfig,
    best: &mut Option<MorboBest>,
    seen: &mut HashMap<String, [f64; 2]>,
    pool: &mut ::implpool::implpool::ImplPool,
) -> [f64; 2] {
    let tag = target.tag(spec);
    if let Some(&cached) = seen.get(&tag) {
        return cached;
    }
    let (handle, stats) = match target.audit(spec, ctx) {
        Ok(v) => v,
        Err(reason) => {
            let pen = reject_ns(best.as_ref(), &reason);
            seen.insert(tag, pen);
            return pen;
        }
    };
    if stats.spill_bytes > 0 {
        let pen = reject_ns(best.as_ref(), &RejectReason::Spill(stats.spill_bytes));
        seen.insert(tag, pen);
        return pen;
    }
    if stats.fp_atomics > 0 {
        let pen = reject_ns(best.as_ref(), &RejectReason::Atomic(stats.fp_atomics));
        seen.insert(tag, pen);
        return pen;
    }
    if let Err(reason) = target.verify(&handle, ctx) {
        let pen = reject_ns(best.as_ref(), &reason);
        seen.insert(tag, pen);
        return pen;
    }
    if let Some(cur) = best.as_mut() {
        if cur.spec == spec {
            let pair = [cur.sample.p50_ns, cur.sample.p99_ns];
            seen.insert(tag, pair);
            return pair;
        }
        let verdict = ab::compare_clean(
            bench,
            || target.scrub(),
            || target.run(&cur.handle, ctx),
            || target.run(&handle, ctx),
        );
        cur.sample = verdict.base;
        if verdict.promoted {
            *cur = MorboBest {
                spec,
                handle,
                stats,
                sample: verdict.cand,
            };
        }
        let pair = [verdict.cand.p50_ns, verdict.cand.p99_ns];
        {
            let mut full = target.base().clone();
            full.schedule = spec;
            pool.register(
                full,
                action.to_vec(),
                &ctx,
                target.hw(),
                pair[0],
                pair[1],
                stats.regs,
                stats.smem,
                stats.spill_bytes,
                stats.fp_atomics,
            );
        }
        seen.insert(tag, pair);
        pair
    } else {
        let sample = ab::measure_steady(bench, || target.run(&handle, ctx));
        let pair = [sample.p50_ns, sample.p99_ns];
        {
            let mut full = target.base().clone();
            full.schedule = spec;
            pool.register(
                full,
                action.to_vec(),
                &ctx,
                target.hw(),
                pair[0],
                pair[1],
                stats.regs,
                stats.smem,
                stats.spill_bytes,
                stats.fp_atomics,
            );
        }
        *best = Some(MorboBest {
            spec,
            handle,
            stats,
            sample,
        });
        seen.insert(tag, pair);
        pair
    }
}

fn morbo_cfg() -> baux::optimizer_config::OptimizerConfig {
    let mut cfg = turbo_enn();
    cfg.candidates.candidate_rv = CandidateSampler::RAASP;
    cfg.noise_aware = true;
    cfg.trust_region = trust_region::TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: trust_region::TRLengthConfig::default(),
        rescalarize: Rescalarize::OnPropose,
        noise_aware: true,
    });
    cfg
}

fn seed_design(
    target: &IrMetalTarget,
    ctx: sa::ShapeContext,
    pool: &::implpool::implpool::ImplPool,
    x_init: &mut Array2<f64>,
) {
    let (init_n, dim) = (x_init.nrows(), x_init.ncols());
    for (row, prior) in target.priors(ctx).into_iter().take(init_n).enumerate() {
        if prior.len() == dim {
            for (j, &val) in prior.iter().enumerate() {
                x_init[[row, j]] = val;
            }
        }
    }
    for (row, e) in pool
        .top(target.base(), &ctx, target.hw(), init_n)
        .into_iter()
        .enumerate()
    {
        if e.action.len() == dim {
            for (j, &val) in e.action.iter().enumerate() {
                x_init[[row, j]] = val;
            }
        }
    }
}

fn eval_warmup(
    target: &IrMetalTarget,
    x_init: &Array2<f64>,
    ctx: sa::ShapeContext,
    bench: ab::BenchConfig,
    best: &mut Option<MorboBest>,
    seen: &mut HashMap<String, [f64; 2]>,
    pool: &mut ::implpool::implpool::ImplPool,
) -> Array2<f64> {
    let init_n = x_init.nrows();
    let mut y_init = Array2::<f64>::zeros((init_n, 2));
    for row in 0..init_n {
        let action = x_init.row(row).to_vec();
        let spec = target.decode(&action, ctx);
        let pair = eval_morbo(target, spec, &action, ctx, bench, best, seen, pool);
        y_init[[row, 0]] = pair[0];
        y_init[[row, 1]] = pair[1];
    }
    y_init
}

fn hit_roofline(
    target: &IrMetalTarget,
    ctx: sa::ShapeContext,
    roofline: f64,
    best: Option<&MorboBest>,
) -> bool {
    roofline.is_finite()
        && roofline > 0.0
        && best.is_some_and(|cur| roofline_pair(target, ctx, cur.sample.p50_ns).1 >= roofline)
}

pub(crate) fn tune_morbo(
    target: &IrMetalTarget,
    ctx: sa::ShapeContext,
    trials: usize,
    bench: ab::BenchConfig,
    roofline: f64,
    digest: &str,
    pool: &mut ::implpool::implpool::ImplPool,
) -> Result<SearchOut, String> {
    let dim = target.action_dim().max(1);
    let total = trials.max(4);
    let init_n = (dim + 1).clamp(3, total.min(8));
    let (draw_key, k0) = seed_key(target.hw(), target.family(), ctx, digest.as_bytes()).step();
    let bounds = Array2::from_shape_fn((dim, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 });
    let (inner, _) = BayesOptimizer::new_strategy(
        bounds,
        morbo_cfg(),
        Strategy::hybrid(InitStrategy::LHD, init_n),
        draw_key.prng(),
    )
    .map_err(|e| e.to_string())?;
    let (mut x_init, warmup, k1) = TypedOptimizer::new(inner, Minimize)
        .design_step(init_n, k0)
        .map_err(|e| e.to_string())?;
    seed_design(target, ctx, pool, &mut x_init);

    let mut seen: HashMap<String, [f64; 2]> = HashMap::new();
    let mut best: Option<MorboBest> = None;
    let y_init = eval_warmup(target, &x_init, ctx, bench, &mut best, &mut seen, pool);
    let (mut opt, mut cur_key) = warmup
        .activate_ready(&x_init.view(), &y_init.view(), k1)
        .map_err(|e| e.to_string())?;

    for _ in init_n..total {
        if hit_roofline(target, ctx, roofline, best.as_ref()) {
            break;
        }
        let (pending, ticket, k_mid) = opt.ask_step(1, cur_key).map_err(|e| e.to_string())?;
        let action = ticket.as_array().row(0).to_vec();
        let pair = eval_morbo(
            target,
            target.decode(&action, ctx),
            &action,
            ctx,
            bench,
            &mut best,
            &mut seen,
            pool,
        );
        let y =
            Array2::from_shape_vec((1, 2), vec![pair[0], pair[1]]).map_err(|e| e.to_string())?;
        (opt, cur_key) = pending
            .tell_step(ticket, &y.view(), k_mid)
            .map_err(|e| e.to_string())?;
    }

    let win = best.ok_or_else(|| "all MORBO autotune candidates rejected".to_string())?;
    let (floor_ns, eff) = roofline_pair(target, ctx, win.sample.p50_ns);
    Ok(SearchOut {
        schedule: win.spec,
        sample: win.sample,
        stats: win.stats,
        floor_ns,
        eff,
    })
}
