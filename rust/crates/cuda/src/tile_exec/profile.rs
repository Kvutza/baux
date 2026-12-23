use std::time::Instant;

use ::executor::target::State;
use ::uop::uop::{DType, TileSchedule};
use bayesop::OptMode;
use bayesop::lower::{MhcCfg, MhcPlan, lower_mhc};
use bayesop::model::{HeadKind, ModelConfig, YarnConfig};
use cuda_core::CudaContext;

use super::dag::build_dag;
use super::launch::sync_profile;
use super::module::device_sm;
use super::target::Cuda;
use super::tileiras::{pick_version, probe_tileiras};
use crate::capture::{CudaResult, cuda_error};

struct ProfileArgs {
    exact: bool,
    mode: OptMode,
    ada_ns: bool,
    metric_gs: bool,
    ctx_len: u32,
    chunk_rows: u32,
}

struct BenchOut {
    full_ms: f64,
    gpu_only_ms: f64,
    fwd_ch_ms: f64,
    bwd_ch_ms: f64,
    host_bind_ms: f64,
    loss: f64,
}

fn parse_profile(args: &[String]) -> CudaResult<ProfileArgs> {
    let exact = args.iter().any(|a| a == "--exact");
    let mode = if args.iter().any(|a| a == "--polar") {
        OptMode::Polar
    } else if args.iter().any(|a| a == "--strip-polar") {
        OptMode::HadamardPolar
    } else if args.iter().any(|a| a == "--poly-polar") {
        OptMode::BlockPolar
    } else if args.iter().any(|a| a == "--rel-faml") {
        OptMode::SecantSpiked
    } else {
        OptMode::SpikedPolar
    };
    let ada_ns = args.iter().any(|a| a == "--ada-ns");
    let metric_gs = args.iter().any(|a| a == "--mgs");
    let mut ctx_len = 4096u32;
    let mut chunk_opt: Option<u32> = None;
    let mut ai = 0;
    while ai < args.len() {
        if args[ai] == "--context" && ai + 1 < args.len() {
            ctx_len = args[ai + 1]
                .parse()
                .map_err(|e| format!("invalid --context {}: {e}", args[ai + 1]))?;
            ai += 2;
        } else if args[ai] == "--chunk-rows" && ai + 1 < args.len() {
            chunk_opt = Some(
                args[ai + 1]
                    .parse()
                    .map_err(|e| format!("invalid --chunk-rows {}: {e}", args[ai + 1]))?,
            );
            ai += 2;
        } else {
            ai += 1;
        }
    }
    let chunk_rows = chunk_opt.unwrap_or_else(|| {
        if ctx_len > 65_536 && ctx_len.is_multiple_of(32_768) {
            32_768
        } else {
            ctx_len
        }
    });
    Ok(ProfileArgs {
        exact,
        mode,
        ada_ns,
        metric_gs,
        ctx_len,
        chunk_rows,
    })
}

fn build_mhc(p: &ProfileArgs) -> (ModelConfig, MhcCfg, u32) {
    let kron_rank = if matches!(p.mode, OptMode::SecantSpiked) {
        16
    } else {
        8
    };
    let vocab = if p.exact { 50_304 } else { 262_144 };
    let head = if p.exact {
        HeadKind::ExactSoftmax { vocab }
    } else {
        HeadKind::UniformNegs { vocab, negs: 8 }
    };
    let model = ModelConfig {
        d_model: 512,
        layers: 5,
        kv_anchors: 3,
        q_heads: 8,
        kv_heads: 1,
        head_dim: 64,
        ffn_width: 256,
        experts: 64,
        top_k: 3,
        context: p.ctx_len,
        chunk_rows: p.chunk_rows,
        yarn: YarnConfig::for_context(4096, p.ctx_len, 10_000.0),
        head,
        arch: Default::default(),
    };
    let cfg = MhcCfg {
        mode: p.mode,
        gemm_dtype: Some(DType::Bf16),
        kron_rank,
        strip_width: 16u32,
        ada_ns: p.ada_ns,
        metric_gs: p.metric_gs,
        ..MhcCfg::default()
    };
    (model, cfg, vocab)
}

fn bench_mhc(
    mp: &MhcPlan,
    model: &ModelConfig,
    mut st: State<Cuda>,
    toks: &[u32],
    lbls: &[u32],
    is_stream: bool,
) -> CudaResult<(State<Cuda>, BenchOut)> {
    let n_warm = if is_stream { 1u64 } else { 2u64 };
    let n_avg = if is_stream { 2u64 } else { 5u64 };
    for s in 0..n_warm {
        let (ns, _) = mp.step_mhc(st, toks, lbls, 100 + s)?;
        st = ns;
    }
    let t_full = Instant::now();
    let mut loss = 0.0f64;
    for s in 0..n_avg {
        let (ns, l) = mp.step_mhc(st, toks, lbls, 102 + s)?;
        st = ns;
        loss = l;
    }
    let full_ms = t_full.elapsed().as_secs_f64() * 1000.0 / (n_avg as f64);

    let t_gpu = Instant::now();
    for _ in 0..n_avg {
        st = st.run()?;
    }
    let gpu_only_ms = t_gpu.elapsed().as_secs_f64() * 1000.0 / (n_avg as f64);
    let (fwd_ch_ms, bwd_ch_ms) = if is_stream {
        let tf = Instant::now();
        for _ in 0..n_avg {
            st = st.run_prefix(mp.eval_steps)?;
        }
        let f_ms = tf.elapsed().as_secs_f64() * 1000.0 / (n_avg as f64);
        let tb = Instant::now();
        for _ in 0..n_avg {
            st = st.run_prefix(mp.bwd_steps)?;
        }
        let b_ms = tb.elapsed().as_secs_f64() * 1000.0 / (n_avg as f64);
        (f_ms, b_ms)
    } else {
        (0.0, 0.0)
    };
    let host_bind_ms = if is_stream {
        let nc = f64::from(model.num_chunks());
        (full_ms - (nc * fwd_ch_ms + (nc - 1.0) * bwd_ch_ms + gpu_only_ms)).max(0.0)
    } else {
        (full_ms - gpu_only_ms).max(0.0)
    };
    Ok((
        st,
        BenchOut {
            full_ms,
            gpu_only_ms,
            fwd_ch_ms,
            bwd_ch_ms,
            host_bind_ms,
            loss,
        },
    ))
}

fn print_report(p: &ProfileArgs, mp: &MhcPlan, st: &State<Cuda>, b: &BenchOut) -> CudaResult<()> {
    let persist_gb = mp.plan.persistent_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let scratch_gb = mp.plan.scratch_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gb = persist_gb + scratch_gb;
    let tok_s = f64::from(p.ctx_len) / (b.full_ms * 1.0e-3);
    let min_1b = 1.0e9 / (tok_s * 60.0);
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
        mp.eval_steps,
    )?;
    let n_steps = st.plan().steps.len();
    let (dag_w, dag_d, dag_e) = build_dag(&st.plan().steps, st.kernels(), &resolved)
        .map_or((1, n_steps as u32, 0), |d| (d.used, d.depth, d.ev_count));
    println!(
        "mhc-profile({:?}, exact={}, T={}, chunk={}, steps={n_steps}, eval={}/{}, dag={dag_w}w/{dag_d}d/{dag_e}e, vram={total_gb:.2}GB [p={persist_gb:.2} s={scratch_gb:.2}]): full_ms={:.2} gpu_run_ms={:.2} fwd_ch_ms={:.2} bwd_ch_ms={:.2} host_bind_ms={:.2} tok_s={tok_s:.0} min_1b={min_1b:.1} loss={:.4}",
        p.mode,
        p.exact,
        p.ctx_len,
        p.chunk_rows,
        mp.eval_steps,
        mp.bwd_steps,
        b.full_ms,
        b.gpu_only_ms,
        b.fwd_ch_ms,
        b.bwd_ch_ms,
        b.host_bind_ms,
        b.loss,
    );
    println!(
        "mhc-profile: sync_gpu_ms={total_ms:.2} fwd_ms={fwd_ms:.2} ({:.1}%) bwd_opt_ms={:.2} ({:.1}%)",
        100.0 * fwd_ms / total_ms.max(1e-6),
        total_ms - fwd_ms,
        100.0 * (total_ms - fwd_ms) / total_ms.max(1e-6),
    );
    for (name, cnt, ms) in rows_p.into_iter().take(25) {
        println!(
            "  mhc {:24} calls={cnt:4} ms={ms:7.2} ({:5.1}%)",
            name,
            100.0 * ms / total_ms.max(1e-6),
        );
    }
    Ok(())
}

/// Profiles one warmed step of the `265.62M` `FBT mHC4 + PISA` model (`5L x
/// 512`, `64` experts, `262,144` vocab, `4,096` context, `bf16`, default
/// `rmt-polar` or `--polar`/`--strip-polar`/`--rel-faml`), separating host
/// `bind_batch` time from per-kernel synchronized GPU times.
pub fn mhc_profile(args: &[String]) -> CudaResult<()> {
    let p = parse_profile(args)?;
    let (model, cfg, vocab) = build_mhc(&p);
    let sched = TileSchedule {
        bm: 128,
        bn: 128,
        bk: 64,
        swizzle_log: 2,
        load_latency: 4,
        ..TileSchedule::default()
    };
    let mp = lower_mhc(&model, cfg, sched)?;
    let ctx = CudaContext::new(0).map_err(cuda_error)?;
    let (maj, min, sm) = device_sm(&ctx)?;
    let avail = probe_tileiras().ok_or("tileiras not found")?;
    let ver = pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
    let stream = ctx.new_stream().map_err(cuda_error)?;
    let target = Cuda::new(ctx, stream, ver);
    let mut st = State::new(target, mp.plan.clone(), &mp.specs, Vec::new())?;
    mp.init_mhc(&mut st, 42, 0.0025, 0.0005)?;
    let toks: Vec<u32> = (0..p.ctx_len).map(|i| (i * 17 + 3) % vocab).collect();
    let lbls: Vec<u32> = (0..p.ctx_len).map(|i| (i * 17 + 4) % vocab).collect();
    let (st, bench) = bench_mhc(&mp, &model, st, &toks, &lbls, p.ctx_len > p.chunk_rows)?;
    print_report(&p, &mp, &st, &bench)
}
