//! Universal Apple Metal 4 `Tunable` adapter for ANY `baux::ir::KernelSpec`.
//!
//! Connects `msl::metal`, `cpu::cpu`, and `schedule::schedule` directly into
//! BAUX's `ContextTuner` (`TuRBO-ENN`, `RAASP`, `Sobol`, `Strategy::hybrid`,
//! etc.) with `Audited<H>` (`0 B` spills, `0` FP atomics), `Verified<H>` (exact
//! `ir::cpu::eval_kernel` parity), analytical `roofline.rs` warm-start priors,
//! and pre-warmed steady-state `A/B/B/A` timing on live Apple Silicon.

use std::sync::Arc;

use ::metal::{Buffer, ComputePipelineState, MTLResourceOptions, MTLSize};

use ::cpu::cpu::eval_kernel;
use ::msl::metal;
use ::msl::metal::launch;
use ::schedule::schedule as schedule_m;
use ::schedule::schedule::workload;
use ::uop::uop as ir_m;
use ::uop::uop::DType;
use baux::apple_gpu;
use baux::apple_gpu::PipeSpec;
use baux::semantics::autotune;
use baux::semantics::autotune::HardwareProfile;

use super::engine::{AuditStats, RejectReason, Tunable};
use super::metal::{compile_audited, compile_contract, metal_caps};

/// IEEE-754 binary32 -> binary16 (round-to-nearest-even) without external
/// crates.
pub fn encode_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x80_0000) >> (1 - e);
        let round = (m + 0x1000) >> 13;
        return sign | (round as u16);
    }
    let round_bit = frac & 0x1fff;
    let mut h = ((e as u32) << 10) | (frac >> 13);
    if round_bit > 0x1000 || (round_bit == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    sign | (h as u16)
}

/// IEEE-754 binary16 -> binary32.
pub fn decode_f16(h: u16) -> f32 {
    let sign = (u32::from(h & 0x8000)) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let e = 127 - 15 - shift + 1;
            let f = (frac << shift) & 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// IEEE-754 binary32 -> bfloat16 (round-to-nearest-even).
pub fn encode_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// bfloat16 -> binary32.
pub fn decode_bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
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
    spec: &ir_m::KernelSpec,
    env: &[(&str, u32)],
    u32s: &mut [Vec<u32>],
) -> Result<(), String> {
    match &spec.pattern {
        ir_m::Pattern::RaggedGemm {
            experts,
            tokens,
            off_buf,
            tok_buf,
            ..
        } => {
            let ne = experts.resolve_in(&spec.dims, env)?.max(1) as usize;
            let nt = tokens.resolve_in(&spec.dims, env)? as usize;
            let rows = ir_m::Dim::Sym("rows")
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
        ir_m::Pattern::CsrAccum {
            vocab,
            uniq_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            ..
        } => {
            let v = vocab.resolve_in(&spec.dims, env)?.max(1) as usize;
            let toks = ir_m::Dim::Sym("tokens")
                .resolve_in(&spec.dims, env)
                .unwrap_or(1)
                .max(1) as usize;
            let pairs = ir_m::Dim::Sym("pairs")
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
        ir_m::Pattern::BlockSparseAttn {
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

pub(crate) type SynthBufs = (Vec<Vec<f32>>, Vec<Vec<u32>>);

pub(crate) fn synth_bufs(
    spec: &ir_m::KernelSpec,
    env: &[(&str, u32)],
) -> Result<SynthBufs, String> {
    let mut f32s = Vec::with_capacity(spec.bufs.len());
    let mut u32s = Vec::with_capacity(spec.bufs.len());
    for (idx, b) in spec.bufs.iter().enumerate() {
        let elems = b.shape.elems_in(&spec.dims, env)?;
        match b.dtype {
            ir_m::DType::U32 | ir_m::DType::I32 => {
                f32s.push(Vec::new());
                u32s.push(vec![0u32; elems]);
            }
            ir_m::DType::F32
            | ir_m::DType::F16
            | ir_m::DType::Bf16
            | ir_m::DType::Fp8E4M3
            | ir_m::DType::Fp8E5M2
            | ir_m::DType::Fp4E2M1 => {
                let data = if b.access == ir_m::Access::Write {
                    vec![0.0f32; elems]
                } else {
                    let positive = matches!(b.shape, ir_m::Shape::Vec(_))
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

fn quantize_oracle(dt: DType, v: f32) -> f32 {
    match dt {
        DType::F16 => decode_f16(encode_f16(v)),
        DType::Bf16 => decode_bf16(encode_bf16(v)),
        _ => v,
    }
}

/// Reduced proxy shape used to keep the exact CPU parity oracle cheap for
/// large batched GEMMs while still timing the full production shape.
struct VerifyCtx {
    env: Vec<(&'static str, u32)>,
    words: Vec<u32>,
    init_f32: Vec<Vec<f32>>,
    expected_f32: Vec<Vec<f32>>,
    bufs: Vec<Buffer>,
}

fn raw_buf<T>(rt: &apple_gpu::Runtime, vals: &[T]) -> Buffer {
    let options =
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
    if vals.is_empty() {
        return rt.device.new_buffer(16, options);
    }
    rt.device.new_buffer_with_data(
        vals.as_ptr().cast(),
        std::mem::size_of_val(vals) as u64,
        options,
    )
}

fn gpu_bufs(
    rt: &apple_gpu::Runtime,
    base: &ir_m::KernelSpec,
    init_f32: &[Vec<f32>],
    u32_bufs: &[Vec<u32>],
) -> Vec<Buffer> {
    base.bufs
        .iter()
        .enumerate()
        .map(|(i, b)| match b.dtype {
            DType::F32 => raw_buf(rt, &init_f32[i]),
            DType::F16 => {
                let h: Vec<u16> = init_f32[i].iter().map(|&v| encode_f16(v)).collect();
                raw_buf(rt, &h)
            }
            DType::Bf16 => {
                let h: Vec<u16> = init_f32[i].iter().map(|&v| encode_bf16(v)).collect();
                raw_buf(rt, &h)
            }
            DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => {
                let h: Vec<u8> = init_f32[i].iter().map(|&v| v as u8).collect();
                raw_buf(rt, &h)
            }
            DType::U32 | DType::I32 => raw_buf(rt, &u32_bufs[i]),
        })
        .collect()
}

fn quantize(bufs: &ir_m::KernelSpec, f32_bufs: &mut [Vec<f32>]) {
    for (i, b) in bufs.bufs.iter().enumerate() {
        if matches!(b.dtype, DType::F16 | DType::Bf16) {
            for v in &mut f32_bufs[i] {
                *v = quantize_oracle(b.dtype, *v);
            }
        }
    }
}

fn heavy_kernel(base: &ir_m::KernelSpec, env: &[(&'static str, u32)]) -> bool {
    let max_elems = base
        .bufs
        .iter()
        .map(|b| b.shape.elems_in(&base.dims, env).unwrap_or(0) as u64)
        .max()
        .unwrap_or(0);
    if let ir_m::Pattern::Gemm { batch, m, n, k, .. } = &base.pattern {
        let res = |d: ir_m::Dim| u64::from(d.resolve_in(&base.dims, env).unwrap_or(0));
        let ops = res(*batch)
            .saturating_mul(res(*m))
            .saturating_mul(res(*n))
            .saturating_mul(res(*k));
        ops > 2_000_000 || max_elems > 1_000_000
    } else {
        max_elems > 200_000
    }
}

fn proxy_env(base: &ir_m::KernelSpec, env: &[(&'static str, u32)]) -> Vec<(&'static str, u32)> {
    let cap = if matches!(base.pattern, ir_m::Pattern::Gemm { .. }) {
        128
    } else {
        64
    };
    env.iter()
        .map(|&(name, val)| {
            let v = if name == "batch" {
                1
            } else {
                val.clamp(1, cap)
            };
            (name, v)
        })
        .collect()
}

fn reset_bufs(base: &ir_m::KernelSpec, init_f32: &[Vec<f32>], bufs: &[Buffer]) {
    for (i, b) in base.bufs.iter().enumerate() {
        if b.access == ir_m::Access::Read {
            continue;
        }
        // SAFETY: `bufs` belong exclusively to this reset call before command
        // submission.
        unsafe {
            match b.dtype {
                DType::F32 => {
                    let n = init_f32[i].len();
                    if let Ok(slice) = apple_gpu::slice_mut::<f32>(&bufs[i], n) {
                        slice.copy_from_slice(&init_f32[i]);
                    }
                }
                DType::F16 => {
                    let n = init_f32[i].len();
                    if let Ok(slice) = apple_gpu::slice_mut::<u16>(&bufs[i], n) {
                        for (slot, &v) in slice.iter_mut().zip(&init_f32[i]) {
                            *slot = encode_f16(v);
                        }
                    }
                }
                DType::Bf16 => {
                    let n = init_f32[i].len();
                    if let Ok(slice) = apple_gpu::slice_mut::<u16>(&bufs[i], n) {
                        for (slot, &v) in slice.iter_mut().zip(&init_f32[i]) {
                            *slot = encode_bf16(v);
                        }
                    }
                }
                DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => {
                    let n = init_f32[i].len();
                    if let Ok(slice) = apple_gpu::slice_mut::<u8>(&bufs[i], n) {
                        for (slot, &v) in slice.iter_mut().zip(&init_f32[i]) {
                            *slot = v as u8;
                        }
                    }
                }
                DType::U32 | DType::I32 => {}
            }
        }
    }
}

fn dispatch_args(
    rt: &apple_gpu::Runtime,
    pipe: &ComputePipelineState,
    bufs: &[Buffer],
    launch: &metal::Launch,
    words: &[u32],
    reps: usize,
) -> Option<f64> {
    let cmd = rt.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipe);
    for (i, b) in bufs.iter().enumerate() {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    enc.set_bytes(
        bufs.len() as u64,
        (words.len() * 4) as u64,
        words.as_ptr().cast(),
    );
    let g = MTLSize {
        width: u64::from(launch.groups[0]),
        height: u64::from(launch.groups[1]),
        depth: u64::from(launch.groups[2]),
    };
    let t = MTLSize {
        width: u64::from(launch.threads),
        height: 1,
        depth: 1,
    };
    for _ in 0..reps {
        enc.dispatch_thread_groups(g, t);
    }
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
    apple_gpu::gpu_interval(cmd)
        .map(|(s, e)| (e - s).max(0.0) * 1.0e9)
        .filter(|ns| ns.is_finite() && *ns > 0.0)
}

fn parity(
    base: &ir_m::KernelSpec,
    bufs: &[Buffer],
    expected_f32: &[Vec<f32>],
    tol: f64,
) -> Result<(), RejectReason> {
    let mut worst = 0.0f64;
    for (i, b) in base.bufs.iter().enumerate() {
        if b.access == ir_m::Access::Read || matches!(b.dtype, DType::U32 | DType::I32) {
            continue;
        }
        let want = &expected_f32[i];
        let n = want.len();
        match b.dtype {
            DType::F32 => {
                let got =
                    apple_gpu::buffer_slice::<f32>(&bufs[i], n).map_err(RejectReason::Build)?;
                for (&g, &w) in got.iter().zip(want) {
                    let e = (f64::from(g) - f64::from(w)).abs() / (1.0 + f64::from(w).abs());
                    if !e.is_finite() {
                        return Err(RejectReason::Parity(f64::INFINITY));
                    }
                    worst = worst.max(e);
                }
            }
            DType::F16 => {
                let got =
                    apple_gpu::buffer_slice::<u16>(&bufs[i], n).map_err(RejectReason::Build)?;
                for (&g, &w) in got.iter().zip(want) {
                    let gf = decode_f16(g);
                    let e = (f64::from(gf) - f64::from(w)).abs() / (1.0 + f64::from(w).abs());
                    if !e.is_finite() {
                        return Err(RejectReason::Parity(f64::INFINITY));
                    }
                    worst = worst.max(e);
                }
            }
            DType::Bf16 => {
                let got =
                    apple_gpu::buffer_slice::<u16>(&bufs[i], n).map_err(RejectReason::Build)?;
                for (&g, &w) in got.iter().zip(want) {
                    let gf = decode_bf16(g);
                    let e = (f64::from(gf) - f64::from(w)).abs() / (1.0 + f64::from(w).abs());
                    if !e.is_finite() {
                        return Err(RejectReason::Parity(f64::INFINITY));
                    }
                    worst = worst.max(e);
                }
            }
            DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => {
                let got =
                    apple_gpu::buffer_slice::<u8>(&bufs[i], n).map_err(RejectReason::Build)?;
                for (&g, &w) in got.iter().zip(want) {
                    let e = (f64::from(g) - f64::from(w)).abs() / (1.0 + f64::from(w).abs());
                    if !e.is_finite() {
                        return Err(RejectReason::Parity(f64::INFINITY));
                    }
                    worst = worst.max(e);
                }
            }
            DType::U32 | DType::I32 => {}
        }
    }
    if worst > tol {
        Err(RejectReason::Parity(worst))
    } else {
        Ok(())
    }
}

/// Compiled, spill-audited Metal 4 handle for one candidate `TileSchedule`.
pub struct IrMetalHandle {
    pub pipe: ComputePipelineState,
    pub launch: metal::Launch,
    pub spec: ir_m::TileSchedule,
}

/// Universal `Tunable` target wrapping ANY `baux::ir::KernelSpec` for online
/// Contextual BO auto-search on live Apple Silicon Metal 4.
pub struct IrMetalTarget {
    rt: Arc<apple_gpu::Runtime>,
    caps: autotune::HardwareCaps,
    base: ir_m::KernelSpec,
    env: Vec<(&'static str, u32)>,
    words: Vec<u32>,
    init_f32: Vec<Vec<f32>>,
    expected_f32: Vec<Vec<f32>>,
    bufs: Vec<Buffer>,
    verify: Option<VerifyCtx>,
    batch_reps: usize,
    tol: f64,
    contract: ir_m::PrecisionContract,
    scrub_pipe: Option<ComputePipelineState>,
    scrub_buf: Option<Buffer>,
}

impl IrMetalTarget {
    /// Construct a verified tuning target for `base` at concrete dimensions
    /// `env`, scalar uniforms `scalars`, and initial buffer contents
    /// `(f32_bufs, u32_bufs)`. Computes exact `ir::cpu::eval_kernel` reference
    /// outputs once on CPU.
    pub fn new(
        base: ir_m::KernelSpec,
        env: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        mut f32_bufs: Vec<Vec<f32>>,
        u32_bufs: Vec<Vec<u32>>,
        batch_reps: usize,
    ) -> Result<Self, String> {
        base.validate()?;
        let rt = apple_gpu::Runtime::shared()?;
        let caps = metal_caps(&rt);
        let words = metal::arg_words(&base, &env, &scalars)?;

        // Quantize float inputs to their buffer storage dtype before computing
        // the CPU reference oracle so FP16/BF16 parity checks match hardware.
        quantize(&base, &mut f32_bufs);
        let init_f32 = f32_bufs.clone();
        let heavy = heavy_kernel(&base, &env);
        let reps = if heavy { 1 } else { batch_reps.max(1) };
        let (expected_f32, bufs, verify) = if heavy {
            // Verification runs on a reduced proxy shape (cheap exact CPU
            // oracle); timing still runs at the full production shape below.
            let penv = proxy_env(&base, &env);
            let (mut pf, pu) = synth_bufs(&base, &penv)?;
            quantize(&base, &mut pf);
            let pinit = pf.clone();
            let mut pexp = pf;
            eval_kernel(&base, &penv, &scalars, &mut pexp, &pu)?;
            let pwords = metal::arg_words(&base, &penv, &scalars)?;
            let pbufs = gpu_bufs(&rt, &base, &pinit, &pu);
            let full_bufs = gpu_bufs(&rt, &base, &init_f32, &u32_bufs);
            (
                Vec::new(),
                full_bufs,
                Some(VerifyCtx {
                    env: penv,
                    words: pwords,
                    init_f32: pinit,
                    expected_f32: pexp,
                    bufs: pbufs,
                }),
            )
        } else {
            let mut expected_f32 = f32_bufs;
            eval_kernel(&base, &env, &scalars, &mut expected_f32, &u32_bufs)?;
            let full_bufs = gpu_bufs(&rt, &base, &init_f32, &u32_bufs);
            (expected_f32, full_bufs, None)
        };

        let has_low_prec = base
            .bufs
            .iter()
            .any(|b| matches!(b.dtype, DType::F16 | DType::Bf16));
        let tol = if has_low_prec { 5.0e-2 } else { 1.0e-3 };

        let (scrub_pipe, scrub_buf) = match compile_audited(
            &rt,
            metal::SCRUB_SRC,
            &[],
            "baux_scrub",
            "baux_scrub",
            PipeSpec::default(),
        ) {
            Ok((pipe, _)) => (Some(pipe), Some(rt.buffer::<f32>(16_777_216))),
            Err(_) => (None, None),
        };

        Ok(Self {
            rt,
            caps,
            base,
            env,
            words,
            init_f32,
            expected_f32,
            bufs,
            verify,
            batch_reps: reps,
            tol,
            contract: ir_m::PrecisionContract::EXACT,
            scrub_pipe,
            scrub_buf,
        })
    }

    /// Override numerical parity tolerance (`max |got - want| / (1 + |want|)`).
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Override the compiler precision contract governing `relax_fp` and
    /// reassociation freedoms during autotuning.
    #[must_use]
    pub fn with_contract(mut self, contract: ir_m::PrecisionContract) -> Self {
        self.contract = contract;
        self
    }

    /// Base spec being tuned (pool registration reconstructs measured
    /// implementations as `base` with a decoded schedule).
    pub fn base(&self) -> &ir_m::KernelSpec {
        &self.base
    }

    /// True when the tuned shape is heavy (`> 2M` GEMM ops or `> 200K`
    /// elements), so hardware-timestamped `A/B/B/A` needs fewer repetitions.
    pub fn is_heavy(&self) -> bool {
        self.verify.is_some()
    }
}

/// Normalize unused Metal 4 axes before looking up a measured schedule or
/// auditing it, matching `tile_gemm::gemm_spec`'s exact static-`bk` guard and
/// preserving the base kernel's typed `OpHint`.
pub(crate) fn metal_schedule(
    base: &ir_m::KernelSpec,
    mut sc: ir_m::TileSchedule,
) -> ir_m::TileSchedule {
    sc = sc.keep_hint(base.schedule.hint);
    if sc.use_tensorops {
        sc.load_latency = 0;
        if let ir_m::Pattern::Gemm {
            c_buf,
            accum,
            alpha_param,
            epilogue,
            ..
        } = &base.pattern
            && let Some(cb) = base.bufs.get(*c_buf)
        {
            let coop_fits = cb.dtype == DType::F32
                || sc.bm.saturating_mul(sc.bn) <= sc.threads.saturating_mul(16);
            let mirror = sc.hint == ir_m::OpHint::Symmetric
                && sc.bm == sc.bn
                && cb.dtype == DType::Bf16
                && !*accum
                && alpha_param.is_none()
                && epilogue.is_none();
            if mirror || !coop_fits {
                sc.bk = 0;
            }
        }
    }
    sc
}

impl Tunable for IrMetalTarget {
    type Spec = ir_m::TileSchedule;
    type Handle = IrMetalHandle;

    fn family(&self) -> autotune::OpFamily {
        schedule_m::op_family(&self.base)
    }

    fn hw(&self) -> HardwareProfile {
        HardwareProfile::Metal4
    }

    fn caps(&self) -> autotune::HardwareCaps {
        self.caps
    }

    fn action_dim(&self) -> usize {
        schedule_m::ACTION_DIM
    }

    fn decode(&self, u: &[f64], _ctx: autotune::ShapeContext) -> ir_m::TileSchedule {
        metal_schedule(
            &self.base,
            schedule_m::ctx_decode(
                &self.base,
                u,
                HardwareProfile::Metal4,
                &self.env,
                self.contract,
            ),
        )
    }

    fn tag(&self, spec: ir_m::TileSchedule) -> String {
        schedule_m::schedule_tag(spec)
    }

    fn candidates(&self, _ctx: autotune::ShapeContext) -> Vec<ir_m::TileSchedule> {
        let mut out = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for sc in schedule_m::csp_schedules(
            &self.base,
            &self.env,
            HardwareProfile::Metal4,
            self.contract,
        ) {
            let norm = metal_schedule(&self.base, sc);
            let tag = schedule_m::schedule_tag(norm);
            if seen.insert(tag) {
                out.push(norm);
            }
        }
        out
    }

    fn encode(&self, spec: ir_m::TileSchedule, _ctx: autotune::ShapeContext) -> Option<Vec<f64>> {
        schedule_m::encode_sched(
            &self.base,
            spec,
            HardwareProfile::Metal4,
            &self.env,
            self.contract,
        )
    }

    fn embed(&self, spec: ir_m::TileSchedule) -> Option<Vec<f64>> {
        Some(schedule_m::embed_sched(
            &self.base,
            spec,
            HardwareProfile::Metal4,
            self.contract,
        ))
    }

    fn prior_ns(&self, spec: ir_m::TileSchedule, _ctx: autotune::ShapeContext) -> Option<f64> {
        schedule_m::model_sched(
            &self.base,
            spec,
            &self.env,
            HardwareProfile::Metal4,
            self.caps,
        )
        .map(|ns| ns * f64::from(self.batch_reps as u32))
    }

    fn workload(&self, _ctx: autotune::ShapeContext) -> Option<autotune::OpWorkload> {
        let mut w = workload(&self.base, &self.env)?;
        let reps = self.batch_reps as u64;
        w.flops = w.flops.saturating_mul(reps);
        w.min_bytes = w.min_bytes.saturating_mul(reps);
        Some(w)
    }

    fn priors(&self, _ctx: autotune::ShapeContext) -> Vec<Vec<f64>> {
        let mut out = Vec::new();
        if let Some(base) = schedule_m::encode_ctx(
            &self.base,
            self.base.schedule,
            HardwareProfile::Metal4,
            &self.env,
        ) {
            out.push(base);
        }
        out.extend(schedule_m::roofline_priors(
            &self.base,
            &self.env,
            HardwareProfile::Metal4,
            self.caps,
        ));
        out
    }

    fn audit(
        &self,
        sched: ir_m::TileSchedule,
        _ctx: autotune::ShapeContext,
    ) -> Result<(IrMetalHandle, AuditStats), RejectReason> {
        schedule_m::legal_sched(&self.base, sched, HardwareProfile::Metal4)
            .map_err(RejectReason::Build)?;
        let mut spec = self.base.clone();
        spec.schedule = sched;
        spec.validate().map_err(RejectReason::Build)?;
        let l = launch(&spec, &self.env).map_err(RejectReason::Build)?;
        let src = metal::emit_metal(&spec).map_err(RejectReason::Build)?;
        let (pipe, stats) = compile_contract(
            &self.rt,
            &src,
            &[],
            spec.name,
            spec.name,
            PipeSpec::default(),
            sched.relax_fp,
        )?;
        Ok((
            IrMetalHandle {
                pipe,
                launch: l,
                spec: sched,
            },
            stats,
        ))
    }

    fn verify(
        &self,
        handle: &IrMetalHandle,
        _ctx: autotune::ShapeContext,
    ) -> Result<(), RejectReason> {
        if let Some(v) = &self.verify {
            let mut spec = self.base.clone();
            spec.schedule = handle.spec;
            let l = launch(&spec, &v.env).map_err(RejectReason::Build)?;
            reset_bufs(&self.base, &v.init_f32, &v.bufs);
            dispatch_args(&self.rt, &handle.pipe, &v.bufs, &l, &v.words, 1);
            return parity(&self.base, &v.bufs, &v.expected_f32, self.tol);
        }
        reset_bufs(&self.base, &self.init_f32, &self.bufs);
        dispatch_args(
            &self.rt,
            &handle.pipe,
            &self.bufs,
            &handle.launch,
            &self.words,
            1,
        );
        parity(&self.base, &self.bufs, &self.expected_f32, self.tol)
    }

    fn run(&self, handle: &IrMetalHandle, _ctx: autotune::ShapeContext) {
        let _ = dispatch_args(
            &self.rt,
            &handle.pipe,
            &self.bufs,
            &handle.launch,
            &self.words,
            self.batch_reps,
        );
    }

    fn run_ns(&self, handle: &IrMetalHandle, _ctx: autotune::ShapeContext) -> f64 {
        let t0 = std::time::Instant::now();
        dispatch_args(
            &self.rt,
            &handle.pipe,
            &self.bufs,
            &handle.launch,
            &self.words,
            self.batch_reps,
        )
        .unwrap_or_else(|| t0.elapsed().as_nanos() as f64)
    }

    fn scrub(&self) {
        let (Some(pipe), Some(buf)) = (&self.scrub_pipe, &self.scrub_buf) else {
            return;
        };
        let cmd = self.rt.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(buf), 0);
        enc.dispatch_thread_groups(
            MTLSize {
                width: 65_536,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
    }
}
