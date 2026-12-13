use std::sync::Arc;
use std::time::Instant;

use baux_bayesop::{self as bop, GraphSpec, TrainPlan};
use baux_ir::target::State;
use baux_ir::tileir::TileIrVersion;
use baux_ir::uop::{DType, TileSchedule};
use cuda_core::{CudaContext, CudaStream};

use super::bits::shuffle_u32;
use super::launch::sync_profile;
use super::module::device_sm;
use super::target::Cuda;
use super::tileiras;
use super::train_cfg::{self, IrTrainCfg};
use crate::artifact::pretrain::{CausalBatch, CorpusSet};
use crate::capture::{CudaResult, cuda_error};

fn cold_start(
    tp: &TrainPlan,
    mut st: State<Cuda>,
    train_set: &CorpusSet,
    c: &IrTrainCfg,
) -> CudaResult<State<Cuda>> {
    tp.set_lr(&mut st, 0.0, 0.0, 0.0)?;
    for w in 0..c.cold {
        let b = train_set.causal_batch(c.seq as usize, c.seed, w)?.batch;
        tp.write_batch(&mut st, &b.tokens, &b.labels)?;
        tp.rotate_kacz(&mut st, u64::from(w))?;
        st = st.run()?;
    }
    st.write_f32(tp.slots.g_ema, &[0.0])?;
    st.write_f32(tp.slots.g_bk, &[0.0])?;
    st.write_f32(tp.slots.g_acc, &[0.0])?;
    Ok(st)
}

fn run_rounds(
    tp: &TrainPlan,
    mut st: State<Cuda>,
    train_set: &CorpusSet,
    val_wins: &[CausalBatch],
    c: &IrTrainCfg,
    bpt: f64,
) -> CudaResult<(State<Cuda>, Vec<f64>, f64)> {
    let sched = bop::LrSchedule::Wsd {
        warmup_frac: 0.05,
        decay_frac: 0.20,
    };
    let mut step_ms = Vec::with_capacity(c.rounds as usize);
    let mut last_train = 0.0f64;
    for r in 0..c.rounds {
        let eta = bop::schedule_eta(sched, r, c.rounds);
        let b = train_set
            .causal_batch(c.seq as usize, c.seed, r + c.cold)?
            .batch;
        let t0 = Instant::now();
        tp.set_lr(&mut st, c.lr * eta, c.elr * eta, r as f32)?;
        tp.write_batch(&mut st, &b.tokens, &b.labels)?;
        tp.rotate_kacz(&mut st, u64::from(r + c.cold))?;
        st = st.run()?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= 2 {
            step_ms.push(dt);
        }
        let mid_val = c.val_interval > 0 && (r + 1) % c.val_interval == 0 && r + 1 < c.rounds;
        if r == 0 || r + 1 == c.rounds || mid_val {
            let nll = st.read_f32(tp.slots.nll, c.seq as usize)?;
            last_train = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / (c.seq as f64);
            let bk = st.read_f32(tp.slots.g_bk, 1)?[0];
            if mid_val {
                let mut vs = 0.0f64;
                for wb in val_wins {
                    let (ns, vl) = tp.eval_loss(st, &wb.tokens, &wb.labels)?;
                    st = ns;
                    vs += vl;
                }
                let mv4 = vs / (val_wins.len() as f64);
                println!(
                    "ir-train r={:4}/{} eta={eta:.3} train={last_train:.4} val4={mv4:.4} bpb={:.4} bk={bk:.0} dt={dt:.2}ms",
                    r + 1,
                    c.rounds,
                    bop::to_bpb(mv4, bpt),
                );
            } else {
                println!(
                    "ir-train r={:4}/{} eta={eta:.3} train={last_train:.4} bpb={:.4} bk={bk:.0} dt={dt:.2}ms",
                    r + 1,
                    c.rounds,
                    bop::to_bpb(last_train, bpt),
                );
            }
        }
    }
    Ok((st, step_ms, last_train))
}

struct EvalSetup {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    ver: TileIrVersion,
    gsched: TileSchedule,
    gemm_dtype: Option<DType>,
}

fn eval_final(
    tp: &TrainPlan,
    mut st: State<Cuda>,
    graph: &GraphSpec,
    val_wins: &[CausalBatch],
    shuf_tok: &[u32],
    c: &IrTrainCfg,
    ev: EvalSetup,
) -> CudaResult<(State<Cuda>, f64, f64, f64)> {
    let (ep_opt, mut est_opt) = if c.flash_eval {
        let ep = bop::lower_eval(graph, c.seq, ev.gsched, ev.gemm_dtype)?;
        let et = Cuda::new(ev.ctx, ev.stream, ev.ver).with_graph(c.use_graph);
        let es = State::new(et, ep.plan.clone(), &ep.specs, Vec::new())?;
        (Some(ep), Some(es))
    } else {
        (None, None)
    };
    if let (Some(ep), Some(es)) = (&ep_opt, est_opt.as_mut()) {
        ep.sync_train(es, tp, &st)?;
    }
    let mut vsum = 0.0f64;
    let mut val0 = 0.0f64;
    for (wi, wb) in val_wins.iter().enumerate() {
        let vl = if let (Some(ep), Some(es)) = (&ep_opt, est_opt.take()) {
            let (ns, l) = ep.eval_loss(es, &wb.tokens, &wb.labels)?;
            est_opt = Some(ns);
            l
        } else {
            let (ns, l) = tp.eval_loss(st, &wb.tokens, &wb.labels)?;
            st = ns;
            l
        };
        if wi == 0 {
            val0 = vl;
        }
        vsum += vl;
    }
    let val4 = vsum / (val_wins.len() as f64);
    let shuf_val = if let (Some(ep), Some(es)) = (&ep_opt, est_opt.take()) {
        let (_, l) = ep.eval_loss(es, shuf_tok, &val_wins[0].labels)?;
        l
    } else {
        let (ns, l) = tp.eval_loss(st, shuf_tok, &val_wins[0].labels)?;
        st = ns;
        l
    };
    Ok((st, val0, val4, shuf_val))
}

fn print_profile(tp: &TrainPlan, st: &State<Cuda>) -> CudaResult<()> {
    let resolved = st.target().resolve_exec(
        st.plan(),
        st.persistent_map(),
        st.arena(),
        st.persistent(),
        st.kernels(),
    )?;
    let (total_ms, fwd_ms, rows_p) = sync_profile(
        st.target().stream(),
        &st.plan().steps,
        st.kernels(),
        &resolved,
        tp.eval_steps,
    )?;
    println!(
        "ir-train PROFILE total_sync_ms={total_ms:.2} fwd_ms={fwd_ms:.2} ({:.1}%) bwd_opt_ms={:.2} ({:.1}%)",
        100.0 * fwd_ms / total_ms.max(1e-6),
        total_ms - fwd_ms,
        100.0 * (total_ms - fwd_ms) / total_ms.max(1e-6),
    );
    for (name, cnt, ms) in rows_p {
        println!(
            "  profile {:18} calls={cnt:4} ms={ms:7.2} ({:5.1}%)",
            name,
            100.0 * ms / total_ms.max(1e-6),
        );
    }
    Ok(())
}

fn print_banner(
    c: &IrTrainCfg,
    dev: &str,
    sm: u32,
    ver: TileIrVersion,
    graph: &GraphSpec,
    tp: &TrainPlan,
    bpt: f64,
    build_ms: f64,
) {
    println!(
        "ir-train: dev={dev} sm_{sm} ver={} graph={} mode={} pull={} dtype={} kron_rank={} polar_steps={} metric_gs={} kacz_iters={} kacz_vel={:.3} ridge={} flash_eval={} deflate={} mona={:.2} L={} D={} H={}/{} FF={} V={} params={:.2}M T={} rounds={} cold={} lr={} elr={} wd={} seed={} bpt={bpt:.4} specs={} steps={} persist={:.1}MB scratch={:.1}MB compile={build_ms:.0}ms",
        ver.tag(),
        c.use_graph,
        c.mode_str,
        c.pull_str,
        c.dtype_str,
        c.kron_rank,
        c.polar_steps,
        c.metric_gs,
        c.kacz_iters,
        c.kacz_vel,
        c.ridge,
        c.flash_eval,
        c.deflate,
        c.mona,
        c.layers,
        c.width,
        c.heads,
        c.kv_heads,
        c.ff,
        c.vocab,
        f64::from(graph.total_params) / 1.0e6,
        c.seq,
        c.rounds,
        c.cold,
        c.lr,
        c.elr,
        c.decay,
        c.seed,
        tp.specs.len(),
        tp.plan.steps.len(),
        tp.plan.persistent_bytes as f64 / (1024.0 * 1024.0),
        tp.plan.scratch_bytes() as f64 / (1024.0 * 1024.0),
    );
}

fn load_vals(c: &IrTrainCfg) -> CudaResult<(Vec<CausalBatch>, Vec<u32>)> {
    let val_set = CorpusSet::load(&c.corpus.join("validation.bauxptn"))?;
    let mut val_wins = Vec::with_capacity(4);
    for w in 0..4u32 {
        val_wins.push(val_set.causal_batch(c.seq as usize, c.seed, w)?.batch);
    }
    let shuf_tok = shuffle_u32(&val_wins[0].tokens, c.seed.wrapping_add(1));
    Ok((val_wins, shuf_tok))
}

fn print_done(
    c: &IrTrainCfg,
    tp: &TrainPlan,
    st: &State<Cuda>,
    last_train: f64,
    vals: (f64, f64, f64),
    bpt: f64,
    step_ms: &mut [f64],
) -> CudaResult<()> {
    let (val0, val4, shuf_val) = vals;
    let ctx_gain = shuf_val - val0;
    let bk = st.read_f32(tp.slots.g_bk, 1)?[0];
    step_ms.sort_by(f64::total_cmp);
    let med_ms = step_ms.get(step_ms.len() / 2).copied().unwrap_or(0.0);
    let mean_ms = if step_ms.is_empty() {
        0.0
    } else {
        step_ms.iter().sum::<f64>() / (step_ms.len() as f64)
    };
    let toks = if med_ms > 0.0 {
        f64::from(c.seq) / (med_ms / 1000.0)
    } else {
        0.0
    };
    println!(
        "ir-train DONE mode={} pull={} graph={} tokens={} train={last_train:.4} val0={val0:.4} val4={val4:.4} bpb4={:.4} shuf={shuf_val:.4} ctx_gain={ctx_gain:+.4} bk={bk:.0} med_ms={med_ms:.2} mean_ms={mean_ms:.2} tok_s={toks:.0}",
        c.mode_str,
        c.pull_str,
        c.use_graph,
        u64::from(c.rounds) * u64::from(c.seq),
        bop::to_bpb(val4, bpt),
    );
    Ok(())
}

struct DeviceEnv {
    ctx: Arc<CudaContext>,
    dev: String,
    sm: u32,
    ver: TileIrVersion,
    stream: Arc<CudaStream>,
}

fn init_device() -> CudaResult<DeviceEnv> {
    let ctx = CudaContext::new(0).map_err(cuda_error)?;
    let dev = ctx.device_name().map_err(cuda_error)?;
    let (maj, min, sm) = device_sm(&ctx)?;
    let avail = tileiras::probe_tileiras().ok_or("tileiras not found")?;
    let ver = tileiras::pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
    let stream = ctx.new_stream().map_err(cuda_error)?;
    Ok(DeviceEnv {
        ctx,
        dev,
        sm,
        ver,
        stream,
    })
}

/// Live single-source `State<Cuda>` (`CompiledPlan` + `CudaGraph`) Transformer
/// pretraining runner over real `.bauxptn` corpora (`baux-cuda ir-train`).
pub fn run_ir_train(args: &[String]) -> CudaResult<()> {
    let mut c = train_cfg::parse_train(args)?;
    for rep in 0..c.reps {
        c.seed = baux_opt::tune_seed("fit", "seed", rep, 0);
        println!("IR_TRAIN rep={rep}/{} seed={}", c.reps, c.seed);
        one_rep(&c)?;
    }
    Ok(())
}

fn one_rep(c: &IrTrainCfg) -> CudaResult<()> {
    let (graph, cfg, gsched, gemm_dtype, bpt) = train_cfg::build_train(c)?;
    let env = init_device()?;
    let ev = EvalSetup {
        ctx: Arc::clone(&env.ctx),
        stream: Arc::clone(&env.stream),
        ver: env.ver,
        gsched,
        gemm_dtype,
    };

    let t_build = Instant::now();
    let tp = bop::lower_train(&graph, cfg, gsched)?;
    let target = Cuda::new(env.ctx, env.stream, env.ver).with_graph(c.use_graph);
    let mut st = State::new(target, tp.plan.clone(), &tp.specs, Vec::new())?;
    tp.init_state(&mut st, c.seed, 0.0, 0.0)?;
    print_banner(
        c,
        &env.dev,
        env.sm,
        env.ver,
        &graph,
        &tp,
        bpt,
        t_build.elapsed().as_secs_f64() * 1000.0,
    );

    let train_set = CorpusSet::load(&c.corpus.join("train.bauxptn"))?;
    let (val_wins, shuf_tok) = load_vals(c)?;
    st = cold_start(&tp, st, &train_set, c)?;
    let (st, mut step_ms, last_train) = run_rounds(&tp, st, &train_set, &val_wins, c, bpt)?;
    let (st, val0, val4, shuf_val) = eval_final(&tp, st, &graph, &val_wins, &shuf_tok, c, ev)?;
    if c.profile_steps {
        print_profile(&tp, &st)?;
    }
    print_done(
        c,
        &tp,
        &st,
        last_train,
        (val0, val4, shuf_val),
        bpt,
        &mut step_ms,
    )
}
