//! Shared two-layer residual/readout step types and forward/loss lowering
//! used by [`lower_boep`](super::boep::lower_boep) and
//! [`lower_muon`](super::muon::lower_muon).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::low_model::{RMS_EPS, make_view};
use baux_ir::plan::{CompiledPlan, PlanBuilder, PlanStep, Sharding, ValId};
use baux_ir::uop::{KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

/// Dimensions of a two-layer residual/readout training step lowered into one
/// pure SSA [`CompiledPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepShape {
    pub seq: u32,
    pub dim: u32,
    pub hidden: u32,
    pub vocab: u32,
}

/// Resolved persistent SSA handles for reading/writing inputs, parameters,
/// optimizer beliefs, and per-token NLL loss across `State::run` steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSlots {
    pub x: ValId,
    pub labels: ValId,
    pub norm_w: ValId,
    pub w_in: ValId,
    pub w_out: ValId,
    pub msg_in: ValId,
    pub msg_out: ValId,
    pub prec_in: Option<ValId>,
    pub prec_out: Option<ValId>,
    pub whitener: Option<ValId>,
    pub nll: ValId,
}

/// Verified training step [`CompiledPlan`] paired with its canonical
/// [`KernelSpec`] list and persistent [`StepSlots`].
#[derive(Clone, Debug)]
pub struct StepPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: StepSlots,
}

pub(super) struct StepViews {
    pub(super) vx: ViewSpec,
    pub(super) vs: ViewSpec,
    pub(super) vd: ViewSpec,
    pub(super) vw1: ViewSpec,
    pub(super) vw2: ViewSpec,
    pub(super) vsh: ViewSpec,
    pub(super) vsv: ViewSpec,
}

pub(super) struct BasePersist {
    pub(super) x: ValId,
    pub(super) lbl: ValId,
    pub(super) nw: ValId,
    pub(super) w1: (ValId, ValId),
    pub(super) m1: (ValId, ValId),
    pub(super) w2: (ValId, ValId),
    pub(super) m2: (ValId, ValId),
}

pub(super) struct FwdScratch {
    pub(super) xn: ValId,
    pub(super) h1: ValId,
    pub(super) log: ValId,
    pub(super) del: ValId,
}

pub(super) fn check_shape(shape: StepShape, name: &str) -> Result<StepViews, String> {
    if shape.seq == 0 || shape.dim == 0 || shape.hidden == 0 || shape.vocab == 0 {
        return Err(format!("{name} requires positive dims, got {shape:?}"));
    }
    let (s, d, h, v) = (
        u64::from(shape.seq),
        u64::from(shape.dim),
        u64::from(shape.hidden),
        u64::from(shape.vocab),
    );
    let f32_l = BlockLayout::f32();
    Ok(StepViews {
        vx: make_view(&[s, d], f32_l, "x")?,
        vs: make_view(&[s], f32_l, "seq")?,
        vd: make_view(&[d], f32_l, "dim")?,
        vw1: make_view(&[d, h], f32_l, "w_in")?,
        vw2: make_view(&[h, v], f32_l, "w_out")?,
        vsh: make_view(&[s, h], f32_l, "h_act")?,
        vsv: make_view(&[s, v], f32_l, "logits")?,
    })
}

pub(super) fn alloc_head(
    name: &'static str,
    vw: &StepViews,
) -> Result<
    (
        PlanBuilder,
        ValId,
        ValId,
        ValId,
        (ValId, ValId),
        (ValId, ValId),
    ),
    String,
> {
    let f32_l = BlockLayout::f32();
    let (b, x) = PlanBuilder::new(name).persistent(f32_l, vw.vx, Sharding::Replicated);
    let (b, lbl) = b.persistent(f32_l, vw.vs, Sharding::Replicated);
    let (b, nw) = b.persistent(f32_l, vw.vd, Sharding::Replicated);
    let (b, w1_0) = b.persistent(f32_l, vw.vw1, Sharding::Replicated);
    let (b, w1_1) = b.linear(w1_0)?;
    let (b, m1_0) = b.persistent(f32_l, vw.vw1, Sharding::Replicated);
    let (b, m1_1) = b.linear(m1_0)?;
    Ok((b, x, lbl, nw, (w1_0, w1_1), (m1_0, m1_1)))
}

pub(super) fn alloc_layer2(
    b: PlanBuilder,
    vw: &StepViews,
) -> Result<(PlanBuilder, (ValId, ValId), (ValId, ValId)), String> {
    let f32_l = BlockLayout::f32();
    let (b, w2_0) = b.persistent(f32_l, vw.vw2, Sharding::Replicated);
    let (b, w2_1) = b.linear(w2_0)?;
    let (b, m2_0) = b.persistent(f32_l, vw.vw2, Sharding::Replicated);
    let (b, m2_1) = b.linear(m2_0)?;
    Ok((b, (w2_0, w2_1), (m2_0, m2_1)))
}

pub(super) fn emit_fwd(
    b: PlanBuilder,
    shape: StepShape,
    vw: &StepViews,
    base: &BasePersist,
    nll1: ValId,
    lse_base: usize,
) -> (PlanBuilder, FwdScratch) {
    let (s, d, h, v) = (shape.seq, shape.dim, shape.hidden, shape.vocab);
    let f32_l = BlockLayout::f32();
    let (b, ss) = b.scratch(f32_l, vw.vs, ArenaLane::Compute);
    let (b, xn) = b.scratch(f32_l, vw.vx, ArenaLane::Compute);
    let (b, h1) = b.scratch(f32_l, vw.vsh, ArenaLane::Compute);
    let (b, log) = b.scratch(f32_l, vw.vsv, ArenaLane::Compute);
    let (b, rmax) = b.scratch(f32_l, vw.vs, ArenaLane::Compute);
    let (b, lsum) = b.scratch(f32_l, vw.vs, ArenaLane::Compute);
    let (b, lse) = b.scratch(f32_l, vw.vs, ArenaLane::Compute);
    let (b, del) = b.scratch(f32_l, vw.vsv, ArenaLane::Compute);
    let inv_d = 1.0f32 / (d as f32);
    let inv_s = 1.0f32 / (s as f32);
    let b = b
        .step(PlanStep::kernel(
            "rms_norm",
            0,
            vec![("m", s), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![base.x, base.nw],
            vec![ss, xn],
            false,
        ))
        .step(PlanStep::kernel(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", s), ("n", h), ("k", d)],
            vec![1.0],
            vec![xn, base.w1.0],
            vec![h1],
            true,
        ))
        .step(PlanStep::kernel(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", s), ("n", v), ("k", h)],
            vec![1.0],
            vec![h1, base.w2.0],
            vec![log],
            true,
        ))
        .step(PlanStep::kernel(
            "lse_max",
            lse_base,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log],
            vec![rmax],
            true,
        ))
        .step(PlanStep::kernel(
            "lse_row",
            lse_base + 1,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log, rmax],
            vec![lsum, lse],
            true,
        ))
        .step(PlanStep::kernel(
            "nll_loss",
            lse_base + 2,
            vec![("m", s), ("n", v)],
            Vec::new(),
            vec![log, lse, base.lbl],
            vec![nll1],
            true,
        ))
        .step(PlanStep::kernel(
            "softmax_delta",
            lse_base + 3,
            vec![("m", s), ("n", v)],
            vec![inv_s],
            vec![log, lse, base.lbl],
            vec![del],
            true,
        ));
    (b, FwdScratch { xn, h1, log, del })
}
