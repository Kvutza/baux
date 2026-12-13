use super::super::ab;
use super::super::engine::{AuditStats, RejectReason};
use super::super::ir_metal::{IrMetalHandle, IrMetalTarget};
use super::super::manifest::seed_key;
use super::cache;
use crate::engine::Tunable;
use baux::apple_gpu::{Runtime, Target};
use baux::config::{InitStrategy, turbo_enn};
use baux::morbo::{MorboTRSettings, Rescalarize};
use baux::optimizer::BayesOptimizer;
use baux::optimizer_config::CandidateSampler;
use baux::semantics::autotune as sa;
use baux::sense::Minimize;
use baux::strategy::Strategy;
use baux::trust_region;
use baux_engine::typestate::TypedOptimizer;
use baux_ir as ir;
use ndarray::Array2;
use std::collections::HashMap;

/// Tuple-slice convenience entry point delegating to [`exec_arena`].
pub fn run_chain(
    rt: &Runtime,
    arena: &cache::MetalArena,
    steps: &[(
        &cache::CompiledKernel,
        &[(&str, u32)],
        &[f32],
        &[cache::SlotRef<'_>],
    )],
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

pub(crate) fn fill_f32(n: usize, seed: u64, positive: bool) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            if positive { 0.1 + 0.8 * u } else { u - 0.5 }
        })
        .collect()
}

fn synth_pattern(
    spec: &ir::KernelSpec,
    env: &[(&str, u32)],
    u32s: &mut [Vec<u32>],
) -> Result<(), String> {
    match &spec.pattern {
        ir::Pattern::RaggedGemm {
            experts,
            tokens,
            off_buf,
            tok_buf,
            ..
        } => {
            let ne = experts.resolve_in(&spec.dims, env)?.max(1) as usize;
            let nt = tokens.resolve_in(&spec.dims, env)? as usize;
            let rows = ir::Dim::Sym("rows")
                .resolve_in(&spec.dims, env)
                .unwrap_or(1)
                .max(1) as usize;
            if let Some(off) = u32s.get_mut(*off_buf) {
                for (e, slot) in off.iter_mut().enumerate().take(ne + 1) {
                    *slot = ((e * nt) / ne) as u32;
                }
            }
            if let Some(tok) = u32s.get_mut(*tok_buf) {
                for (p, slot) in tok.iter_mut().enumerate() {
                    *slot = (p % rows) as u32;
                }
            }
        }
        ir::Pattern::CsrAccum {
            vocab,
            uniq_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            ..
        } => {
            let v = vocab.resolve_in(&spec.dims, env)?.max(1) as usize;
            let toks = ir::Dim::Sym("tokens")
                .resolve_in(&spec.dims, env)
                .unwrap_or(1)
                .max(1) as usize;
            let pairs = ir::Dim::Sym("pairs")
                .resolve_in(&spec.dims, env)
                .unwrap_or(0);
            if let Some(uniq) = u32s.get_mut(*uniq_buf) {
                for (s, slot) in uniq.iter_mut().enumerate() {
                    *slot = (s % v) as u32;
                }
            }
            if let Some(off) = u32s.get_mut(*off_buf) {
                off.fill(0);
            }
            if let Some(cnt) = u32s.get_mut(*cnt_buf) {
                cnt.fill(pairs.min(1));
            }
            if let Some(rows) = u32s.get_mut(*rows_buf) {
                for (q, slot) in rows.iter_mut().enumerate() {
                    *slot = (q % toks) as u32;
                }
            }
        }
        ir::Pattern::BlockSparseAttn {
            sel_k,
            sel_buf,
            cnt_buf,
            ..
        } => {
            let sk = sel_k.resolve_in(&spec.dims, env)?.min(1);
            if let Some(sel) = u32s.get_mut(*sel_buf) {
                sel.fill(0);
            }
            if let Some(cnt) = u32s.get_mut(*cnt_buf) {
                cnt.fill(sk);
            }
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn synth_bufs(
    spec: &ir::KernelSpec,
    env: &[(&str, u32)],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<u32>>), String> {
    let mut f32s = Vec::with_capacity(spec.bufs.len());
    let mut u32s = Vec::with_capacity(spec.bufs.len());
    for (idx, b) in spec.bufs.iter().enumerate() {
        let elems = b.shape.elems_in(&spec.dims, env)?;
        match b.dtype {
            ir::DType::U32 | ir::DType::I32 => {
                f32s.push(Vec::new());
                u32s.push(vec![0u32; elems]);
            }
            ir::DType::F32
            | ir::DType::F16
            | ir::DType::Bf16
            | ir::DType::Fp8E4M3
            | ir::DType::Fp8E5M2
            | ir::DType::Fp4E2M1 => {
                let data = if b.access == ir::Access::Write {
                    vec![0.0f32; elems]
                } else {
                    let positive = matches!(b.shape, ir::Shape::Vec(_))
                        || matches!(b.name, "w" | "quantile" | "prec_ema");
                    fill_f32(elems, 0x9e37_79b9u64.wrapping_add(idx as u64), positive)
                };
                f32s.push(data);
                u32s.push(Vec::new());
            }
        }
    }
    synth_pattern(spec, env, &mut u32s)?;
    Ok((f32s, u32s))
}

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

fn eval_morbo(
    target: &IrMetalTarget,
    spec: ir::TileSchedule,
    action: &[f64],
    ctx: sa::ShapeContext,
    bench: ab::BenchConfig,
    best: &mut Option<MorboBest>,
    seen: &mut HashMap<String, [f64; 2]>,
    pool: &mut baux_ir::ImplPool,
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
    pool: &baux_ir::ImplPool,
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
    pool: &mut baux_ir::ImplPool,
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
    pool: &mut baux_ir::ImplPool,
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
