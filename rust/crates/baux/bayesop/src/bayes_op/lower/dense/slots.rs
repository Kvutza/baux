use super::super::update;
use alloc::vec::Vec;
use baux_ir::ops;
use baux_ir::uop;
use baux_semantics::real::Real;

pub(crate) fn fdot_dt(dt: Option<uop::DType>) -> uop::KernelSpec {
    let mut s = ops::flash_dot();
    if let Some(d) = dt {
        s.name = if d == uop::DType::Bf16 {
            "flash_dot_bf16"
        } else {
            "flash_dot_h16"
        };
        s.bufs[0].dtype = d;
        s.bufs[1].dtype = d;
    }
    s
}

pub(crate) fn fpull_dt(
    causal: bool,
    dt: Option<uop::DType>,
    sched: uop::TileSchedule,
) -> uop::KernelSpec {
    let mut s = ops::flash_pull(causal, sched);
    if let Some(d) = dt {
        s.name = if d == uop::DType::Bf16 {
            "flash_pull_bf16"
        } else {
            "flash_pull_h16"
        };
        for idx in [0usize, 1, 2, 3, 5, 6, 7] {
            s.bufs[idx].dtype = d;
        }
    }
    s
}

/// Persistent SSA handles for one linear operator and its algebraic belief and
/// conditioning state (unified [`MatSlot`]).
pub type LinSlots = update::MatSlot;

/// Deterministic `#![no_std]` splitmix64 PRNG for reproducible seeded init.
#[derive(Clone, Copy)]
pub(crate) struct SplitMix(pub(crate) u64);

impl SplitMix {
    #[must_use]
    fn next_u64(self) -> (Self, u64) {
        let st = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (Self(st), z ^ (z >> 31))
    }

    #[must_use]
    fn unit_f32(self) -> (Self, f32) {
        let (nxt, raw) = self.next_u64();
        let bits = (raw >> 40) as u32;
        (nxt, ((bits as f32) + 0.5) / 16_777_216.0)
    }

    #[must_use]
    fn normal(self, std: f32) -> (Self, f32) {
        let (s1, v1) = self.unit_f32();
        let (s2, v2) = s1.unit_f32();
        let u1 = f64::from(v1.max(1.0e-7));
        let u2 = f64::from(v2);
        let r = Real::sqrt(-2.0 * Real::ln(u1));
        let th = core::f64::consts::TAU * u2;
        (s2, (r * Real::cos(th)) as f32 * std)
    }

    #[must_use]
    pub(super) fn vec_normal(mut self, len: usize, std: f32) -> (Self, Vec<f32>) {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let (nxt, val) = self.normal(std);
            self = nxt;
            out.push(val);
        }
        (self, out)
    }
}
