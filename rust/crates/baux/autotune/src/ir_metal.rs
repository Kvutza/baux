//! Universal Apple Metal 4 `Tunable` adapter for ANY `baux::ir::KernelSpec`.
//!
//! Connects `baux_ir::{metal, cpu, schedule}` directly into BAUX's
//! `ContextTuner` (`TuRBO-ENN`, `RAASP`, `Sobol`, `Strategy::hybrid`, etc.)
//! with `Audited<H>` (`0 B` spills, `0` FP atomics), `Verified<H>` (exact
//! `ir::cpu::eval_kernel` parity), analytical `roofline.rs` warm-start priors,
//! and pre-warmed steady-state `A/B/B/A` timing on live Apple Silicon.

use std::sync::Arc;

use ::metal::{Buffer, ComputePipelineState, MTLResourceOptions, MTLSize};

use baux::apple_gpu;
use baux::apple_gpu::PipeSpec;
use baux::semantics::autotune;
use baux::semantics::autotune::HardwareProfile;
use baux_ir as ir_m;
use baux_ir::DType;
use baux_ir::cpu::eval_kernel;
use baux_ir::metal;
use baux_ir::metal::launch;
use baux_ir::schedule as schedule_m;
use baux_ir::schedule::workload;

use super::engine::{AuditStats, RejectReason, Tunable};
use super::metal::{compile_audited, metal_caps};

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

fn dispatch_args(
    rt: &apple_gpu::Runtime,
    pipe: &ComputePipelineState,
    bufs: &[Buffer],
    launch: &metal::Launch,
    words: &[u32],
    reps: usize,
) {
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
            let (mut pf, pu) = crate::plan_metal::synth_bufs(&base, &penv)?;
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

    /// Base spec being tuned (pool registration reconstructs measured
    /// implementations as `base` with a decoded schedule).
    pub fn base(&self) -> &ir_m::KernelSpec {
        &self.base
    }
}

/// BF16 TensorOps writes the destination directly with dynamic K. Normalize
/// unused axes before the tuner looks up a measured schedule or audits it.
pub(crate) fn metal_schedule(
    base: &ir_m::KernelSpec,
    mut sc: ir_m::TileSchedule,
) -> ir_m::TileSchedule {
    if sc.use_tensorops
        && sc.split_k == 1
        && sc.hint == ir_m::TileSchedule::default().hint
        && let ir_m::Pattern::Gemm {
            a_buf,
            b_buf,
            c_buf,
            accum: false,
            alpha_param: None,
            epilogue: None,
            ..
        } = &base.pattern
        && [*a_buf, *b_buf, *c_buf]
            .iter()
            .all(|&i| base.bufs[i].dtype == DType::Bf16)
    {
        sc.bk = 0;
        sc.load_latency = 0;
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
            schedule_m::decode_ctx(&self.base, u, HardwareProfile::Metal4, &self.env),
        )
    }

    fn tag(&self, spec: ir_m::TileSchedule) -> String {
        schedule_m::schedule_tag(spec)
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
        let (pipe, stats) = compile_audited(
            &self.rt,
            &src,
            &[],
            spec.name,
            spec.name,
            PipeSpec::default(),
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
        dispatch_args(
            &self.rt,
            &handle.pipe,
            &self.bufs,
            &handle.launch,
            &self.words,
            self.batch_reps,
        );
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
