use std::path::{Path, PathBuf};

use baux_bayesop::{GraphSpec, OptMode, PullMode, TrainCfg};
use baux_ir::uop::{DType, TileSchedule};

use crate::capture::CudaResult;

pub(super) struct IrTrainCfg {
    pub(super) corpus: PathBuf,
    pub(super) mode_str: String,
    pub(super) pull_str: String,
    pub(super) dtype_str: String,
    pub(super) layers: u32,
    pub(super) width: u32,
    pub(super) heads: u32,
    pub(super) kv_heads: u32,
    pub(super) ff: u32,
    pub(super) vocab: u32,
    pub(super) seq: u32,
    pub(super) rounds: u32,
    pub(super) cold: u32,
    pub(super) kacz_iters: u32,
    pub(super) kacz_vel: f32,
    pub(super) kron_rank: u32,
    pub(super) strip_width: u32,
    pub(super) polar_steps: u32,
    pub(super) metric_gs: bool,
    pub(super) tied_cap: f32,
    pub(super) ada_ns: bool,
    pub(super) lr: f32,
    pub(super) elr: f32,
    pub(super) ridge: f32,
    pub(super) decay: f32,
    pub(super) bm: u32,
    pub(super) bn: u32,
    pub(super) bk: u32,
    pub(super) swizzle: u32,
    pub(super) latency: u32,
    pub(super) mona: f32,
    pub(super) deflate: bool,
    pub(super) use_graph: bool,
    pub(super) flash_eval: bool,
    pub(super) profile_steps: bool,
    pub(super) seed: u64,
    pub(super) reps: u32,
    pub(super) bpt: f64,
    pub(super) val_interval: u32,
}

impl Default for IrTrainCfg {
    fn default() -> Self {
        Self {
            corpus: PathBuf::from("/corpora/slowrun_gpt2_100m"),
            mode_str: String::from("mnd-polar"),
            pull_str: String::from("expect"),
            dtype_str: String::from("bf16"),
            layers: 12,
            width: 768,
            heads: 12,
            kv_heads: 12,
            ff: 2048,
            vocab: 50_304,
            seq: 1024,
            rounds: 64,
            cold: 48,
            kacz_iters: 0,
            kacz_vel: 0.0,
            kron_rank: 32,
            strip_width: 16,
            polar_steps: 5,
            metric_gs: false,
            tied_cap: 0.0,
            ada_ns: false,
            lr: 0.0015,
            elr: 0.0005,
            ridge: 1.0e-4,
            decay: 0.01,
            bm: 128,
            bn: 128,
            bk: 64,
            swizzle: 2,
            latency: 4,
            mona: 0.0,
            deflate: true,
            use_graph: true,
            flash_eval: false,
            profile_steps: false,
            seed: baux_opt::tune_seed("fit", "seed", 0, 0),
            reps: 1,
            bpt: 0.0,
            val_interval: 32,
        }
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> CudaResult<&'a str> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_num<T: std::str::FromStr>(args: &[String], i: &mut usize, flag: &str) -> CudaResult<T>
where
    T::Err: std::fmt::Display,
{
    next_val(args, i, flag)?
        .parse()
        .map_err(|e| format!("{flag}: {e}"))
}

fn flag_shape(c: &mut IrTrainCfg, flag: &str, args: &[String], i: &mut usize) -> CudaResult<bool> {
    match flag {
        "--corpus" => c.corpus = PathBuf::from(next_val(args, i, flag)?),
        "--mode" => c.mode_str = next_val(args, i, flag)?.to_owned(),
        "--pull" => c.pull_str = next_val(args, i, flag)?.to_owned(),
        "--dtype" => c.dtype_str = next_val(args, i, flag)?.to_owned(),
        "--layers" => c.layers = parse_num(args, i, flag)?,
        "--width" => c.width = parse_num(args, i, flag)?,
        "--heads" => c.heads = parse_num(args, i, flag)?,
        "--kv-heads" => c.kv_heads = parse_num(args, i, flag)?,
        "--ff" => c.ff = parse_num(args, i, flag)?,
        "--vocab" => c.vocab = parse_num(args, i, flag)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn flag_opt(c: &mut IrTrainCfg, flag: &str, args: &[String], i: &mut usize) -> CudaResult<bool> {
    match flag {
        "--kacz-iters" => c.kacz_iters = parse_num(args, i, flag)?,
        "--kacz-vel" => c.kacz_vel = parse_num(args, i, flag)?,
        "--kron-rank" => c.kron_rank = parse_num(args, i, flag)?,
        "--strip-width" => c.strip_width = parse_num(args, i, flag)?,
        "--polar-steps" => c.polar_steps = parse_num(args, i, flag)?,
        "--metric-gs" => c.metric_gs = true,
        "--tied-cap" => c.tied_cap = parse_num(args, i, flag)?,
        "--ada-ns" => c.ada_ns = true,
        "--lr" => c.lr = parse_num(args, i, flag)?,
        "--elr" => c.elr = parse_num(args, i, flag)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn flag_sched(c: &mut IrTrainCfg, flag: &str, args: &[String], i: &mut usize) -> CudaResult<bool> {
    match flag {
        "--ridge" => c.ridge = parse_num(args, i, flag)?,
        "--decay" => c.decay = parse_num(args, i, flag)?,
        "--mona" => c.mona = parse_num(args, i, flag)?,
        "--bm" => c.bm = parse_num(args, i, flag)?,
        "--bn" => c.bn = parse_num(args, i, flag)?,
        "--bk" => c.bk = parse_num(args, i, flag)?,
        "--swizzle" => c.swizzle = parse_num(args, i, flag)?,
        "--latency" => c.latency = parse_num(args, i, flag)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn flag_run(c: &mut IrTrainCfg, flag: &str, args: &[String], i: &mut usize) -> CudaResult<bool> {
    match flag {
        "--seq" => c.seq = parse_num(args, i, flag)?,
        "--rounds" => c.rounds = parse_num(args, i, flag)?,
        "--cold" => c.cold = parse_num(args, i, flag)?,
        "--reps" => c.reps = parse_num(args, i, flag)?,
        "--bpt" => c.bpt = parse_num(args, i, flag)?,
        "--val-interval" => c.val_interval = parse_num(args, i, flag)?,
        "--no-graph" => c.use_graph = false,
        "--no-deflate" => c.deflate = false,
        "--flash-eval" => c.flash_eval = true,
        "--profile-steps" => c.profile_steps = true,
        _ => return Ok(false),
    }
    Ok(true)
}

pub(super) fn parse_train(args: &[String]) -> CudaResult<IrTrainCfg> {
    let mut cfg = IrTrainCfg::default();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let matched = flag_shape(&mut cfg, flag, args, &mut i)?
            || flag_opt(&mut cfg, flag, args, &mut i)?
            || flag_sched(&mut cfg, flag, args, &mut i)?
            || flag_run(&mut cfg, flag, args, &mut i)?;
        if !matched {
            return Err(format!("unknown ir-train flag {flag:?}"));
        }
        i += 1;
    }
    if cfg.reps == 0 {
        return Err(String::from("--reps must be at least 1"));
    }
    Ok(cfg)
}

fn manifest_bpt(corpus: &Path) -> Option<f64> {
    let raw = std::fs::read_to_string(corpus.join("manifest.json")).ok()?;
    let key = "\"bytes_per_token\"";
    let pos = raw.find(key)?;
    let rest = raw[pos + key.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest
        .find(|ch: char| {
            !ch.is_ascii_digit() && ch != '.' && ch != 'e' && ch != 'E' && ch != '-' && ch != '+'
        })
        .unwrap_or(rest.len());
    let val = rest[..end].parse::<f64>().ok()?;
    (val.is_finite() && val > 0.0).then_some(val)
}

fn parse_mode(s: &str) -> CudaResult<OptMode> {
    match s {
        "mnd-polar" => Ok(OptMode::MndPolar),
        "mnd-diag" => Ok(OptMode::MndDiag),
        "polar" => Ok(OptMode::Polar),
        "polya" => Ok(OptMode::Polya),
        "kron-polar" => Ok(OptMode::KronPolar),
        "kron-diag" => Ok(OptMode::KronDiag),
        "newton-polar" | "newton_polar" => Ok(OptMode::NewtonPolar),
        "rmt-polar" | "rmt_polar" => Ok(OptMode::RmtPolar),
        "rel-faml" | "rel_faml" => Ok(OptMode::RelFaml),
        "strip-polar" | "strip_polar" => Ok(OptMode::StripPolar),
        "poly-polar" | "poly_polar" => Ok(OptMode::PolyPolar),
        other => Err(format!("unknown --mode {other:?}")),
    }
}

pub(super) fn build_train(
    c: &IrTrainCfg,
) -> CudaResult<(GraphSpec, TrainCfg, TileSchedule, Option<DType>, f64)> {
    let mode = parse_mode(&c.mode_str)?;
    let pull = match c.pull_str.as_str() {
        "expect" => PullMode::Expect,
        "kacz" => PullMode::Kacz,
        "nat" => PullMode::Nat,
        other => return Err(format!("unknown --pull {other:?}")),
    };
    let gemm_dtype = match c.dtype_str.as_str() {
        "bf16" => Some(DType::Bf16),
        "f16" => Some(DType::F16),
        "f32" | "fp32" => None,
        other => return Err(format!("unknown --dtype {other:?}")),
    };
    let bpt = if c.bpt > 0.0 {
        c.bpt
    } else {
        manifest_bpt(&c.corpus).unwrap_or(4.30)
    };
    let graph = GraphSpec::dense_transformer(c.width, c.layers, c.heads, c.kv_heads, c.ff, c.vocab);
    let mut cfg = TrainCfg::for_seq(c.seq, mode);
    cfg.pull = pull;
    cfg.kacz_rows = 32;
    cfg.kacz_iters = c.kacz_iters;
    cfg.kacz_vel = c.kacz_vel;
    cfg.kron_rank = c.kron_rank;
    cfg.strip_width = c.strip_width;
    cfg.polar_steps = c.polar_steps;
    cfg.metric_gs = c.metric_gs;
    cfg.tied_cap = c.tied_cap;
    cfg.ada_ns = c.ada_ns;
    cfg.gemm_dtype = gemm_dtype;
    cfg.ridge = c.ridge;
    cfg.decay = c.decay;
    cfg.deflate = c.deflate;
    cfg.mona_beta = (c.mona > 0.0).then_some(c.mona);
    let gsched = TileSchedule {
        bm: c.bm,
        bn: c.bn,
        bk: c.bk,
        swizzle_log: c.swizzle,
        load_latency: c.latency,
        ..TileSchedule::default()
    };
    Ok((graph, cfg, gsched, gemm_dtype, bpt))
}
