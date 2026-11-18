//! Universal Apple Metal 4 `Tunable` adapter for ANY `baux::ir::KernelSpec`.
//!
//! Connects `baux::semantics::ir::{metal, cpu, schedule}` directly into BAUX's
//! `ContextTuner` (`TuRBO-ENN`, `RAASP`, `Sobol`, `Strategy::hybrid`, etc.)
//! with `Audited<H>` (`0 B` spills, `0` FP atomics), `Verified<H>` (exact
//! `ir::cpu::eval_kernel` parity), analytical `roofline.rs` warm-start priors,
//! and pre-warmed steady-state `A/B/B/A` timing on live Apple Silicon.

use std::sync::Arc;

use metal::{Buffer, ComputePipelineState, MTLSize};

use crate::apple_gpu::{PipeSpec, Runtime, buffer_slice, slice_mut};
use crate::semantics::autotune::{
    HardwareCaps, HardwareProfile, OpFamily, OpWorkload, ShapeContext,
};
use crate::semantics::ir::cpu::eval_kernel;
use crate::semantics::ir::metal::{Launch, arg_words, emit_metal, launch};
use crate::semantics::ir::schedule::{
    ACTION_DIM, decode_ctx, legal_sched, op_family, roofline_priors, schedule_tag, workload,
};
use crate::semantics::ir::{Access, DType, KernelSpec, TileSchedule};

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

/// Compiled, spill-audited Metal 4 handle for one candidate `TileSchedule`.
pub struct IrMetalHandle {
    pub pipe: ComputePipelineState,
    pub launch: Launch,
    pub spec: TileSchedule,
}

/// Universal `Tunable` target wrapping ANY `baux::ir::KernelSpec` for online
/// Contextual BO auto-search on live Apple Silicon Metal 4.
pub struct IrMetalTarget {
    rt: Arc<Runtime>,
    caps: HardwareCaps,
    base: KernelSpec,
    env: Vec<(&'static str, u32)>,
    words: Vec<u32>,
    init_f32: Vec<Vec<f32>>,
    expected_f32: Vec<Vec<f32>>,
    bufs: Vec<Buffer>,
    batch_reps: usize,
    tol: f64,
}

impl IrMetalTarget {
    /// Construct a verified tuning target for `base` at concrete dimensions
    /// `env`, scalar uniforms `scalars`, and initial buffer contents
    /// `(f32_bufs, u32_bufs)`. Computes exact `ir::cpu::eval_kernel` reference
    /// outputs once on CPU.
    pub fn new(
        base: KernelSpec,
        env: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        mut f32_bufs: Vec<Vec<f32>>,
        u32_bufs: Vec<Vec<u32>>,
        batch_reps: usize,
    ) -> Result<Self, String> {
        base.validate()?;
        let rt = Runtime::shared()?;
        let caps = metal_caps(&rt);
        let words = arg_words(&base, &env, &scalars)?;

        // Quantize float inputs to their buffer storage dtype before computing
        // the CPU reference oracle so FP16/BF16 parity checks match hardware.
        for (i, b) in base.bufs.iter().enumerate() {
            if matches!(b.dtype, DType::F16 | DType::Bf16) {
                for v in &mut f32_bufs[i] {
                    *v = quantize_oracle(b.dtype, *v);
                }
            }
        }
        let init_f32 = f32_bufs.clone();
        let mut expected_f32 = f32_bufs;
        eval_kernel(&base, &env, &scalars, &mut expected_f32, &u32_bufs)?;

        let mut bufs = Vec::with_capacity(base.bufs.len());
        for (i, b) in base.bufs.iter().enumerate() {
            let gpu_buf = match b.dtype {
                DType::F32 => rt.buffer_with(&init_f32[i]),
                DType::F16 => {
                    let h: Vec<u16> = init_f32[i].iter().map(|&v| encode_f16(v)).collect();
                    rt.buffer_with(&h)
                }
                DType::Bf16 => {
                    let h: Vec<u16> = init_f32[i].iter().map(|&v| encode_bf16(v)).collect();
                    rt.buffer_with(&h)
                }
                DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => {
                    let h: Vec<u8> = init_f32[i].iter().map(|&v| v as u8).collect();
                    rt.buffer_with(&h)
                }
                DType::U32 | DType::I32 => rt.buffer_with(&u32_bufs[i]),
            };
            bufs.push(gpu_buf);
        }

        let has_low_prec = base
            .bufs
            .iter()
            .any(|b| matches!(b.dtype, DType::F16 | DType::Bf16));
        let tol = if has_low_prec { 5.0e-2 } else { 1.0e-3 };

        Ok(Self {
            rt,
            caps,
            base,
            env,
            words,
            init_f32,
            expected_f32,
            bufs,
            batch_reps: batch_reps.max(1),
            tol,
        })
    }

    /// Override numerical parity tolerance (`max |got - want| / (1 + |want|)`).
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    fn reset_writable(&self) {
        for (i, b) in self.base.bufs.iter().enumerate() {
            if b.access == Access::Read {
                continue;
            }
            match b.dtype {
                DType::F32 => {
                    let n = self.init_f32[i].len();
                    if let Ok(slice) = slice_mut::<f32>(&self.bufs[i], n) {
                        slice.copy_from_slice(&self.init_f32[i]);
                    }
                }
                DType::F16 => {
                    let n = self.init_f32[i].len();
                    if let Ok(slice) = slice_mut::<u16>(&self.bufs[i], n) {
                        for (slot, &v) in slice.iter_mut().zip(&self.init_f32[i]) {
                            *slot = encode_f16(v);
                        }
                    }
                }
                DType::Bf16 => {
                    let n = self.init_f32[i].len();
                    if let Ok(slice) = slice_mut::<u16>(&self.bufs[i], n) {
                        for (slot, &v) in slice.iter_mut().zip(&self.init_f32[i]) {
                            *slot = encode_bf16(v);
                        }
                    }
                }
                DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => {
                    let n = self.init_f32[i].len();
                    if let Ok(slice) = slice_mut::<u8>(&self.bufs[i], n) {
                        for (slot, &v) in slice.iter_mut().zip(&self.init_f32[i]) {
                            *slot = v as u8;
                        }
                    }
                }
                DType::U32 | DType::I32 => {}
            }
        }
    }

    fn dispatch(&self, handle: &IrMetalHandle, reps: usize) {
        let cmd = self.rt.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&handle.pipe);
        for (i, b) in self.bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), 0);
        }
        enc.set_bytes(
            self.bufs.len() as u64,
            (self.words.len() * 4) as u64,
            self.words.as_ptr().cast(),
        );
        let g = MTLSize {
            width: u64::from(handle.launch.groups[0]),
            height: u64::from(handle.launch.groups[1]),
            depth: u64::from(handle.launch.groups[2]),
        };
        let t = MTLSize {
            width: u64::from(handle.launch.threads),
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

    /// Base spec being tuned (pool registration reconstructs measured
    /// implementations as `base` with a decoded schedule).
    pub fn base(&self) -> &KernelSpec {
        &self.base
    }
}

impl Tunable for IrMetalTarget {
    type Spec = TileSchedule;
    type Handle = IrMetalHandle;

    fn family(&self) -> OpFamily {
        op_family(&self.base)
    }

    fn hw(&self) -> HardwareProfile {
        HardwareProfile::Metal4
    }

    fn caps(&self) -> HardwareCaps {
        self.caps
    }

    fn action_dim(&self) -> usize {
        ACTION_DIM
    }

    fn decode(&self, u: &[f64], _ctx: ShapeContext) -> TileSchedule {
        decode_ctx(&self.base, u, HardwareProfile::Metal4, &self.env)
    }

    fn tag(&self, spec: TileSchedule) -> String {
        schedule_tag(spec)
    }

    fn workload(&self, _ctx: ShapeContext) -> Option<OpWorkload> {
        let mut w = workload(&self.base, &self.env)?;
        let reps = self.batch_reps as u64;
        w.flops = w.flops.saturating_mul(reps);
        w.min_bytes = w.min_bytes.saturating_mul(reps);
        Some(w)
    }

    fn priors(&self, _ctx: ShapeContext) -> Vec<Vec<f64>> {
        roofline_priors(&self.base, &self.env, HardwareProfile::Metal4, self.caps)
    }

    fn audit(
        &self,
        sched: TileSchedule,
        _ctx: ShapeContext,
    ) -> Result<(IrMetalHandle, AuditStats), RejectReason> {
        legal_sched(&self.base, sched, HardwareProfile::Metal4).map_err(RejectReason::Build)?;
        let mut spec = self.base.clone();
        spec.schedule = sched;
        spec.validate().map_err(RejectReason::Build)?;
        let l = launch(&spec, &self.env).map_err(RejectReason::Build)?;
        let src = emit_metal(&spec).map_err(RejectReason::Build)?;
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

    fn verify(&self, handle: &IrMetalHandle, _ctx: ShapeContext) -> Result<(), RejectReason> {
        self.reset_writable();
        self.dispatch(handle, 1);
        let mut worst = 0.0f64;
        for (i, b) in self.base.bufs.iter().enumerate() {
            if b.access == Access::Read || matches!(b.dtype, DType::U32 | DType::I32) {
                continue;
            }
            let want = &self.expected_f32[i];
            let n = want.len();
            match b.dtype {
                DType::F32 => {
                    let got = buffer_slice::<f32>(&self.bufs[i], n).map_err(RejectReason::Build)?;
                    for (&g, &w) in got.iter().zip(want) {
                        let e = (f64::from(g) - f64::from(w)).abs() / (1.0 + f64::from(w).abs());
                        if !e.is_finite() {
                            return Err(RejectReason::Parity(f64::INFINITY));
                        }
                        worst = worst.max(e);
                    }
                }
                DType::F16 => {
                    let got = buffer_slice::<u16>(&self.bufs[i], n).map_err(RejectReason::Build)?;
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
                    let got = buffer_slice::<u16>(&self.bufs[i], n).map_err(RejectReason::Build)?;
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
                    let got = buffer_slice::<u8>(&self.bufs[i], n).map_err(RejectReason::Build)?;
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
        if worst > self.tol {
            Err(RejectReason::Parity(worst))
        } else {
            Ok(())
        }
    }

    fn run(&self, handle: &IrMetalHandle, _ctx: ShapeContext) {
        self.dispatch(handle, self.batch_reps);
    }
}
