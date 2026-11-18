//! Pure-Rust NVIDIA CUDA Tile IR GEMM auto-tuner (`baux-cuda tile-tune`)
//! powered by `baux_opt::autotune::ContextTuner` (`TuRBO-ENN` + `RAASP`).
//!
//! Zero C++ CUDA strings, zero `nvcc`, and zero `nvrtc`: every candidate
//! schedule is lowered via `baux_opt::semantics::ir::tileir::emit_bytecode`,
//! assembled to `.cubin` ELF with `tileiras`, spill-gated at `0 B` local
//! memory, verified against an exact CPU reference slice, and timed on live
//! NVIDIA silicon with pre-warmed interleaved `A/B/B/A` measurement.

use std::sync::Arc;

use baux_opt::autotune::{AuditStats, BenchConfig, ContextTuner, RejectReason, Tunable, TuneCache};
use baux_opt::config::turbo_enn;
use baux_opt::optimizer_config::CandidateSampler;
use baux_opt::semantics::autotune::{HardwareProfile, OpDtype, OpFamily, OpWorkload, ShapeContext};
use baux_opt::semantics::ir::ops;
use baux_opt::semantics::ir::schedule::{
    ACTION_DIM, decode_ctx, legal_sched, roofline_priors, schedule_tag,
};
use baux_opt::semantics::ir::tileir::{self, TileIrVersion};
use baux_opt::semantics::ir::uop::{DType, KernelSpec, TileSchedule};
use baux_opt::strategy::Strategy;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, sys};
use half::f16;

use crate::capture::{CudaResult, copy_prefix, cuda_error, read_prefix, upload, zeros};
use crate::tile_exec::{
    TileModule, compile_cubin, decode_bf16_bits, device_sm, encode_bf16_bits, fill_vec,
    find_tileiras, pick_version, probe_tileiras,
};

const VERIFY_CAP: usize = 256;

/// Candidate 16D Pallas/Mosaic schedule explored by `ContextTuner` over Tile IR
/// GEMM.
pub type TileGemmSpec = TileSchedule;

/// Loaded, `0 B`-spill-audited Tile IR GEMM kernel handle.
pub struct TileGemmHandle {
    module: TileModule,
    func: sys::CUfunction,
    spec: KernelSpec,
}

/// Element precision for Tile IR GEMM auto-tuning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemmDtype {
    F16,
    Bf16,
    F32,
}

impl GemmDtype {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }

    const fn op_dtype(self) -> OpDtype {
        match self {
            Self::F16 => OpDtype::F16,
            Self::Bf16 => OpDtype::Bf16,
            Self::F32 => OpDtype::Tf32,
        }
    }
}

enum GemmBufs {
    F16 {
        a: DeviceBuffer<u16>,
        b: DeviceBuffer<u16>,
        c: DeviceBuffer<u16>,
    },
    Bf16 {
        a: DeviceBuffer<u16>,
        b: DeviceBuffer<u16>,
        c: DeviceBuffer<f32>,
    },
    F32 {
        a: DeviceBuffer<f32>,
        b: DeviceBuffer<f32>,
        c: DeviceBuffer<f32>,
    },
}

impl GemmBufs {
    fn ptrs(&self) -> [u64; 3] {
        match self {
            Self::F16 { a, b, c } => [a.cu_deviceptr(), b.cu_deviceptr(), c.cu_deviceptr()],
            Self::Bf16 { a, b, c } => [a.cu_deviceptr(), b.cu_deviceptr(), c.cu_deviceptr()],
            Self::F32 { a, b, c } => [a.cu_deviceptr(), b.cu_deviceptr(), c.cu_deviceptr()],
        }
    }

    fn poison_out(&self, stream: &CudaStream, len: usize) -> CudaResult<()> {
        match self {
            Self::F16 { c, .. } => {
                let sentinel = vec![f16::from_f32(-999.0).to_bits(); len];
                copy_prefix(c, &sentinel, stream)
            }
            Self::Bf16 { c, .. } | Self::F32 { c, .. } => {
                let sentinel = vec![-999.0f32; len];
                copy_prefix(c, &sentinel, stream)
            }
        }
    }

    fn read_out(&self, stream: &CudaStream, len: usize) -> CudaResult<Vec<f32>> {
        match self {
            Self::F16 { c, .. } => Ok(read_prefix(c, stream, len)?
                .into_iter()
                .map(|bits| f16::from_bits(bits).to_f32())
                .collect()),
            Self::Bf16 { c, .. } | Self::F32 { c, .. } => read_prefix(c, stream, len),
        }
    }
}

fn detect_hw(ctx: &CudaContext) -> HardwareProfile {
    match ctx.compute_capability() {
        Ok((maj, _)) if maj >= 10 => HardwareProfile::CudaSm100a,
        Ok((9, _)) => HardwareProfile::CudaSm90a,
        _ => HardwareProfile::CudaSm80,
    }
}

fn decode_spec(u: &[f64], dtype: GemmDtype, hw: HardwareProfile, shape: [u32; 3]) -> TileGemmSpec {
    let base = gemm_spec(TileSchedule::default(), dtype);
    let env = [
        ("batch", 1u32),
        ("m", shape[0]),
        ("n", shape[1]),
        ("k", shape[2]),
    ];
    decode_ctx(&base, u, hw, &env)
}

fn prior_actions(dtype: GemmDtype, hw: HardwareProfile, shape: [u32; 3]) -> Vec<Vec<f64>> {
    let base = gemm_spec(TileSchedule::default(), dtype);
    let env = [
        ("batch", 1u32),
        ("m", shape[0]),
        ("n", shape[1]),
        ("k", shape[2]),
    ];
    roofline_priors(&base, &env, hw, hw.caps())
}

fn gemm_spec(sched: TileGemmSpec, dtype: GemmDtype) -> KernelSpec {
    match dtype {
        GemmDtype::Bf16 => ops::bgemm_bf16(false, false, false, sched),
        GemmDtype::F16 => {
            let mut spec = ops::bgemm(false, false, false, sched);
            spec.name = "bgemm_nn_f16";
            for b in &mut spec.bufs {
                b.dtype = DType::F16;
            }
            spec
        }
        GemmDtype::F32 => ops::bgemm(false, false, false, sched),
    }
}

fn ref_slice(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let check_len = m.saturating_mul(n).min(VERIFY_CAP);
    let mut out = Vec::with_capacity(check_len);
    for idx in 0..check_len {
        let row = idx / n;
        let col = idx % n;
        let mut acc = 0.0f64;
        for l in 0..k {
            acc += f64::from(a[row * k + l]) * f64::from(b[l * n + col]);
        }
        out.push(acc as f32);
    }
    out
}

/// Live NVIDIA GPU `Tunable` target for pure-Rust Tile IR GEMM (`F16`/`F32`).
pub struct TileGemmTarget {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    hw: HardwareProfile,
    sm: u32,
    ver: TileIrVersion,
    dtype: GemmDtype,
    m: u32,
    n: u32,
    k: u32,
    bufs: GemmBufs,
    ref_c: Vec<f32>,
    tol: f32,
}

impl TileGemmTarget {
    /// Allocate device operands and precompute the CPU reference slice for
    /// `[m, n, k]` in `dtype`.
    pub fn new(
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        sm: u32,
        ver: TileIrVersion,
        dtype: GemmDtype,
        shape: [u32; 3],
    ) -> CudaResult<Self> {
        let [m, n, k] = shape;
        if m == 0 || n == 0 || k == 0 {
            return Err("tile-tune GEMM dimensions m, n, k must be > 0".into());
        }
        let (m_us, n_us, k_us) = (m as usize, n as usize, k as usize);
        let mk = m_us
            .checked_mul(k_us)
            .ok_or("tile-tune lhs element count overflow")?;
        let kn = k_us
            .checked_mul(n_us)
            .ok_or("tile-tune rhs element count overflow")?;
        let mn = m_us
            .checked_mul(n_us)
            .ok_or("tile-tune out element count overflow")?;
        let scale = (1.0f32 / (k as f32).sqrt()).clamp(0.02, 0.5);
        let mut a_host = fill_vec(mk, 4001, scale);
        let mut b_host = fill_vec(kn, 4002, scale);
        let bufs = match dtype {
            GemmDtype::F16 => {
                let mut a_bits = Vec::with_capacity(mk);
                for v in &mut a_host {
                    let h = f16::from_f32(*v);
                    *v = h.to_f32();
                    a_bits.push(h.to_bits());
                }
                let mut b_bits = Vec::with_capacity(kn);
                for v in &mut b_host {
                    let h = f16::from_f32(*v);
                    *v = h.to_f32();
                    b_bits.push(h.to_bits());
                }
                GemmBufs::F16 {
                    a: upload(&stream, &a_bits)?,
                    b: upload(&stream, &b_bits)?,
                    c: zeros::<u16>(&stream, mn)?,
                }
            }
            GemmDtype::Bf16 => {
                let mut a_bits = Vec::with_capacity(mk);
                for v in &mut a_host {
                    let b = encode_bf16_bits(*v);
                    *v = decode_bf16_bits(b);
                    a_bits.push(b);
                }
                let mut b_bits = Vec::with_capacity(kn);
                for v in &mut b_host {
                    let b = encode_bf16_bits(*v);
                    *v = decode_bf16_bits(b);
                    b_bits.push(b);
                }
                GemmBufs::Bf16 {
                    a: upload(&stream, &a_bits)?,
                    b: upload(&stream, &b_bits)?,
                    c: zeros::<f32>(&stream, mn)?,
                }
            }
            GemmDtype::F32 => GemmBufs::F32 {
                a: upload(&stream, &a_host)?,
                b: upload(&stream, &b_host)?,
                c: zeros::<f32>(&stream, mn)?,
            },
        };
        let ref_c = ref_slice(&a_host, &b_host, m_us, n_us, k_us);
        let hw = detect_hw(&ctx);
        Ok(Self {
            ctx,
            stream,
            hw,
            sm,
            ver,
            dtype,
            m,
            n,
            k,
            bufs,
            ref_c,
            tol: 5e-2,
        })
    }
}

impl Tunable for TileGemmTarget {
    type Spec = TileGemmSpec;
    type Handle = TileGemmHandle;

    fn family(&self) -> OpFamily {
        OpFamily::Gemm
    }

    fn hw(&self) -> HardwareProfile {
        self.hw
    }

    fn action_dim(&self) -> usize {
        ACTION_DIM
    }

    fn decode(&self, u: &[f64], _ctx: ShapeContext) -> TileGemmSpec {
        decode_spec(u, self.dtype, self.hw, [self.m, self.n, self.k])
    }

    fn tag(&self, spec: TileGemmSpec) -> String {
        schedule_tag(spec)
    }

    fn workload(&self, ctx: ShapeContext) -> Option<OpWorkload> {
        Some(OpWorkload::gemm(
            ctx.n as u32,
            ctx.d as u32,
            ctx.k as u32,
            ctx.batch as u32,
            self.dtype.op_dtype(),
            false,
        ))
    }

    fn priors(&self, _ctx: ShapeContext) -> Vec<Vec<f64>> {
        prior_actions(self.dtype, self.hw, [self.m, self.n, self.k])
    }

    fn audit(
        &self,
        cand: TileGemmSpec,
        _ctx: ShapeContext,
    ) -> Result<(TileGemmHandle, AuditStats), RejectReason> {
        let spec = gemm_spec(cand, self.dtype);
        legal_sched(&spec, cand, self.hw).map_err(RejectReason::Build)?;
        let dim_div = 1u64 << (self.m | self.n | self.k).trailing_zeros().min(4);
        let bytecode =
            tileir::emit_aligned(&spec, self.sm, self.ver, dim_div).map_err(RejectReason::Build)?;
        let cubin = compile_cubin(&bytecode, self.sm).map_err(RejectReason::Build)?;
        let module = TileModule::load_cubin(self.ctx.clone(), &cubin, self.sm)
            .map_err(RejectReason::Build)?;
        let (func, regs, smem, local) =
            module.func_stats(spec.name).map_err(RejectReason::Build)?;
        if local > 0 {
            return Err(RejectReason::Spill(local));
        }
        let handle = TileGemmHandle { module, func, spec };
        let stats = AuditStats {
            regs,
            smem,
            spill_bytes: local,
            fp_atomics: 0,
        };
        Ok((handle, stats))
    }

    fn verify(&self, handle: &TileGemmHandle, _ctx: ShapeContext) -> Result<(), RejectReason> {
        let env = [("batch", 1u32), ("m", self.m), ("n", self.n), ("k", self.k)];
        let scalars: &[f32] = match self.dtype {
            GemmDtype::Bf16 => &[],
            GemmDtype::F16 | GemmDtype::F32 => &[1.0f32],
        };
        let check_len = self.ref_c.len();
        self.bufs
            .poison_out(&self.stream, check_len)
            .map_err(RejectReason::Build)?;
        let ptrs = self.bufs.ptrs();
        handle
            .module
            .launch_func(
                handle.func,
                &self.stream,
                &handle.spec,
                &env,
                scalars,
                &ptrs,
            )
            .map_err(RejectReason::Build)?;
        self.stream
            .synchronize()
            .map_err(|e| RejectReason::Build(cuda_error(e)))?;
        let got = self
            .bufs
            .read_out(&self.stream, check_len)
            .map_err(RejectReason::Build)?;
        let mut max_err = 0.0f32;
        for (&g, &w) in got.iter().zip(&self.ref_c) {
            if !g.is_finite() || !w.is_finite() {
                return Err(RejectReason::Parity(f64::INFINITY));
            }
            max_err = max_err.max((g - w).abs());
        }
        if max_err > self.tol {
            return Err(RejectReason::Parity(f64::from(max_err)));
        }
        Ok(())
    }

    fn run(&self, handle: &TileGemmHandle, _ctx: ShapeContext) {
        let env = [("batch", 1u32), ("m", self.m), ("n", self.n), ("k", self.k)];
        let scalars: &[f32] = match self.dtype {
            GemmDtype::Bf16 => &[],
            GemmDtype::F16 | GemmDtype::F32 => &[1.0f32],
        };
        let ptrs = self.bufs.ptrs();
        handle
            .module
            .launch_func(
                handle.func,
                &self.stream,
                &handle.spec,
                &env,
                scalars,
                &ptrs,
            )
            .expect("tile-tune launch_func");
        self.stream.synchronize().expect("tile-tune stream sync");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DtypeMode {
    F16,
    Bf16,
    F32,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TuneArgs {
    m: u32,
    n: u32,
    k: u32,
    dtype: DtypeMode,
    budget: usize,
}

fn parse_u32(flag: &str, raw: Option<&String>) -> CudaResult<u32> {
    let val = raw
        .ok_or_else(|| format!("missing value for {flag}"))?
        .parse::<u32>()
        .map_err(|e| format!("invalid {flag}: {e}"))?;
    if val == 0 {
        return Err(format!("{flag} must be > 0"));
    }
    Ok(val)
}

fn parse_usize(flag: &str, raw: Option<&String>) -> CudaResult<usize> {
    let val = raw
        .ok_or_else(|| format!("missing value for {flag}"))?
        .parse::<usize>()
        .map_err(|e| format!("invalid {flag}: {e}"))?;
    if val == 0 {
        return Err(format!("{flag} must be > 0"));
    }
    Ok(val)
}

fn parse_args(args: &[String]) -> CudaResult<TuneArgs> {
    let mut cfg = TuneArgs {
        m: 2048,
        n: 2048,
        k: 2048,
        dtype: DtypeMode::Both,
        budget: 12,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--m" => {
                cfg.m = parse_u32("--m", args.get(i + 1))?;
                i += 2;
            }
            "--n" => {
                cfg.n = parse_u32("--n", args.get(i + 1))?;
                i += 2;
            }
            "--k" => {
                cfg.k = parse_u32("--k", args.get(i + 1))?;
                i += 2;
            }
            "--dtype" => {
                let raw = args.get(i + 1).ok_or("missing value for --dtype")?;
                cfg.dtype = match raw.as_str() {
                    "f16" => DtypeMode::F16,
                    "bf16" => DtypeMode::Bf16,
                    "f32" => DtypeMode::F32,
                    "both" => DtypeMode::Both,
                    other => {
                        return Err(format!(
                            "unknown --dtype {other:?} (expected f16, bf16, f32, or both)"
                        ));
                    }
                };
                i += 2;
            }
            "--budget" => {
                cfg.budget = parse_usize("--budget", args.get(i + 1))?;
                i += 2;
            }
            other => return Err(format!("unknown tile-tune flag: {other}")),
        }
    }
    Ok(cfg)
}

fn tune_dtype(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    sm: u32,
    ver: TileIrVersion,
    dtype: GemmDtype,
    cfg: TuneArgs,
) -> CudaResult<()> {
    let target = TileGemmTarget::new(
        ctx.clone(),
        stream.clone(),
        sm,
        ver,
        dtype,
        [cfg.m, cfg.n, cfg.k],
    )?;
    let bench = BenchConfig {
        warmup: 3,
        pairs: 3,
        iters: 4,
        ..BenchConfig::default()
    };
    let mut opt = turbo_enn();
    opt.candidates.candidate_rv = CandidateSampler::RAASP;
    let domain = format!("tile-gemm-{}-sm{sm}-{}", dtype.tag(), ver.tag());
    let tuner = ContextTuner::new(target, TuneCache::memory(), bench)
        .with_optimizer(opt, Strategy::turbo())
        .with_domain(domain);
    let shape = ShapeContext::new(u64::from(cfg.m), u64::from(cfg.n), 1, u64::from(cfg.k));
    let (tuner, rep) = tuner
        .tune(shape, cfg.budget)
        .map_err(|e| format!("tile-tune {}: {e}", dtype.tag()))?;
    let tag = tuner.target().tag(rep.winner);
    let flops = 2.0 * f64::from(cfg.m) * f64::from(cfg.n) * f64::from(cfg.k);
    let tflops = if rep.sample.p50_ns > 0.0 {
        flops / (rep.sample.p50_ns * 1.0e3)
    } else {
        0.0
    };
    let p50_ms = rep.sample.p50_ns / 1.0e6;
    let p99_ms = rep.sample.p99_ns / 1.0e6;
    println!(
        "tile-tune {} {}x{}x{}: winner={tag} regs={} smem={}B local={}B p50={p50_ms:.3}ms p99={p99_ms:.3}ms tflops={tflops:.2} eff={:.3}",
        dtype.tag(),
        cfg.m,
        cfg.n,
        cfg.k,
        rep.stats.regs,
        rep.stats.smem,
        rep.stats.spill_bytes,
        rep.eff,
    );
    Ok(())
}

/// CLI entrypoint for `baux-cuda tile-tune [--m N] [--n N] [--k N] [--dtype
/// f16|f32|both] [--budget N]`.
pub fn run_tune(args: &[String]) -> CudaResult<()> {
    let cfg = parse_args(args)?;
    let ctx = CudaContext::new(0).map_err(cuda_error)?;
    let dev = ctx.device_name().map_err(cuda_error)?;
    let (maj, min, sm) = device_sm(&ctx)?;
    let bin = find_tileiras();
    let avail = probe_tileiras().ok_or_else(|| {
        format!(
            "tileiras not found at {} (requires CUDA 13.2/13.3+)",
            bin.display()
        )
    })?;
    let ver = pick_version(maj, min, &avail)
        .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
    let hw = detect_hw(&ctx);
    let stream = ctx.default_stream();
    println!(
        "tile-tune: device={dev} sm_{sm} hw={} ver={} shape={}x{}x{} budget={} tileiras={}",
        hw.tag(),
        ver.tag(),
        cfg.m,
        cfg.n,
        cfg.k,
        cfg.budget,
        bin.display(),
    );
    let dtypes: &[GemmDtype] = match cfg.dtype {
        DtypeMode::F16 => &[GemmDtype::F16],
        DtypeMode::Bf16 => &[GemmDtype::Bf16],
        DtypeMode::F32 => &[GemmDtype::F32],
        DtypeMode::Both => &[GemmDtype::F16, GemmDtype::F32],
    };
    for &dtype in dtypes {
        tune_dtype(&ctx, &stream, sm, ver, dtype, cfg)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_decode() {
        let hw = HardwareProfile::CudaSm100a;
        let shape = [2048, 2048, 2048];
        let priors = prior_actions(GemmDtype::Bf16, hw, shape);
        assert!(!priors.is_empty());
        let base = gemm_spec(TileSchedule::default(), GemmDtype::Bf16);
        for p in &priors {
            assert_eq!(p.len(), ACTION_DIM);
            let sc = decode_spec(p, GemmDtype::Bf16, hw, shape);
            assert!(legal_sched(&base, sc, hw).is_ok());
        }
        let lo = decode_spec(&[0.0; ACTION_DIM], GemmDtype::Bf16, hw, shape);
        assert_eq!((lo.bm, lo.bn, lo.bk, lo.stages), (32, 32, 16, 1));
        let hi = decode_spec(&[1.0; ACTION_DIM], GemmDtype::Bf16, hw, shape);
        assert_eq!((hi.bm, hi.bn, hi.bk, hi.collective), (256, 256, 128, 2));
        assert!(hi.dynamic_grid);
        assert!(hi.sched_barrier);
    }

    #[test]
    fn arg_parse() {
        let def = parse_args(&[]).unwrap();
        assert_eq!(
            def,
            TuneArgs {
                m: 2048,
                n: 2048,
                k: 2048,
                dtype: DtypeMode::Both,
                budget: 12,
            }
        );
        let custom: Vec<String> = [
            "--m", "1024", "--n", "512", "--k", "256", "--dtype", "f16", "--budget", "8",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(
            parse_args(&custom).unwrap(),
            TuneArgs {
                m: 1024,
                n: 512,
                k: 256,
                dtype: DtypeMode::F16,
                budget: 8,
            }
        );
        assert!(parse_args(&["--dtype".into(), "fp8".into()]).is_err());
        assert!(parse_args(&["--m".into(), "0".into()]).is_err());
        assert!(parse_args(&["--bogus".into()]).is_err());
    }

    #[test]
    fn spec_dtype() {
        let cand = TileGemmSpec {
            bm: 128,
            bn: 128,
            bk: 32,
            swizzle_log: 2,
            load_latency: 4,
            ..TileSchedule::default()
        };
        let f16_s = gemm_spec(cand, GemmDtype::F16);
        assert_eq!(f16_s.name, "bgemm_nn_f16");
        assert!(f16_s.bufs.iter().all(|b| b.dtype == DType::F16));
        assert_eq!(f16_s.schedule.swizzle_log, 2);
        assert_eq!(f16_s.schedule.load_latency, 4);

        let f32_s = gemm_spec(cand, GemmDtype::F32);
        assert_eq!(f32_s.name, "bgemm_nn");
        assert!(f32_s.bufs.iter().all(|b| b.dtype == DType::F32));
    }
}
