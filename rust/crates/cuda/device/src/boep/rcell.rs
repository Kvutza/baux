//! Coalesced 16-bin 1D bilinear SwiGLU inversion for 64 routed MoE experts.

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, thread};

use super::cell::bilinear_swiglu_slr;

/// Coalesced 16-bin 1D bilinear SwiGLU inversion across routed slots
/// (`arg.rows.div_ceil(32)` CTAs x 256).
#[inline(always)]
pub(crate) fn run_rcell(
    r_pre_gu: &[f32],
    r_act: &[u16],
    r_act_tgt: &[f32],
    _r_off: &[u32],
    _r_load: &[u32],
    r_gu_tgt: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    let r0 = thread::blockIdx_x() * 32;
    if r0 >= arg.rows {
        return;
    }
    bilinear_swiglu_slr(
        r_pre_gu,
        r_act,
        r_act_tgt,
        r_gu_tgt,
        r0,
        (arg.rows - r0).min(32),
        256,
    );
}
