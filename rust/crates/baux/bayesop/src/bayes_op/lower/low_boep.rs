//! Derivative-free, transpose-free BO-EP two-layer step lowering
//! (`lower_boep`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::low_model::make_view;
use super::step::{
    BasePersist, FwdScratch, StepPlan, StepShape, StepSlots, StepViews, alloc_head, alloc_layer2,
    check_shape, emit_fwd,
};
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, PlanStep, Sharding, ValId};
use baux_ir::uop::{KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

struct BoepAux {
    p1: ValId,
    p2: ValId,
    wh: (ValId, ValId),
    nll: (ValId, ValId),
    vvh: ViewSpec,
    vvv: ViewSpec,
}

fn alloc_aux(
    b: PlanBuilder,
    shape: StepShape,
    vw: &StepViews,
) -> Result<(PlanBuilder, ValId, BoepAux), String> {
    let f32_l = BlockLayout::f32();
    let (h, v) = (u64::from(shape.hidden), u64::from(shape.vocab));
    let vh = make_view(&[h], f32_l, "hidden")?;
    let vv = make_view(&[v], f32_l, "vocab")?;
    let vvh = make_view(&[v, h], f32_l, "dual")?;
    let vvv = make_view(&[v, v], f32_l, "gram")?;
    let (b, p1) = b.persistent(f32_l, vh, Sharding::Replicated);
    let (b, p2) = b.persistent(f32_l, vv, Sharding::Replicated);
    let (b, wh0) = b.persistent(f32_l, vvv, Sharding::Replicated);
    let (b, wh1) = b.linear(wh0)?;
    let (b, nll0) = b.persistent(f32_l, vw.vs, Sharding::Replicated);
    let (b, nll1) = b.linear(nll0)?;
    let aux = BoepAux {
        p1,
        p2,
        wh: (wh0, wh1),
        nll: (nll0, nll1),
        vvh,
        vvv,
    };
    Ok((b, p1, aux))
}

fn alloc_boep(
    shape: StepShape,
    vw: &StepViews,
) -> Result<(PlanBuilder, BasePersist, BoepAux), String> {
    let f32_l = BlockLayout::f32();
    let vh = make_view(&[u64::from(shape.hidden)], f32_l, "hidden")?;
    let (b, x, lbl, nw, w1, m1) = alloc_head("boep_step", vw)?;
    let (b, p1) = b.persistent(f32_l, vh, Sharding::Replicated);
    let (b, w2, m2) = alloc_layer2(b, vw)?;
    let (b, _, mut aux) = alloc_aux(b, shape, vw)?;
    aux.p1 = p1;
    Ok((
        b,
        BasePersist {
            x,
            lbl,
            nw,
            w1,
            m1,
            w2,
            m2,
        },
        aux,
    ))
}

fn emit_whiten(
    b: PlanBuilder,
    shape: StepShape,
    fwd: &FwdScratch,
    aux: &BoepAux,
    ridge: f32,
    spd_alpha: f32,
) -> (PlanBuilder, ValId) {
    let (s, h, v) = (shape.seq, shape.hidden, shape.vocab);
    let inv_s = 1.0f32 / (s as f32);
    let f32_l = BlockLayout::f32();
    let (b, cyh) = b.scratch(f32_l, aux.vvh, ArenaLane::Compute);
    let (b, gyy) = b.scratch(f32_l, aux.vvv, ArenaLane::Compute);
    let (b, greg) = b.scratch(f32_l, aux.vvv, ArenaLane::Compute);
    let (b, pg) = b.scratch(f32_l, aux.vvv, ArenaLane::Compute);
    let (b, lie) = b.scratch(f32_l, aux.vvv, ArenaLane::Compute);
    let (b, wtmp) = b.scratch(f32_l, aux.vvv, ArenaLane::Compute);
    let (b, what) = b.scratch(f32_l, aux.vvh, ArenaLane::Compute);
    let b = b
        .step(PlanStep::kernel(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", v), ("n", h), ("k", s)],
            vec![inv_s],
            vec![fwd.log, fwd.h1],
            vec![cyh],
            true,
        ))
        .step(PlanStep::kernel(
            "bgemm_tn",
            2,
            vec![("batch", 1), ("m", v), ("n", v), ("k", s)],
            vec![inv_s],
            vec![fwd.log, fwd.log],
            vec![gyy],
            true,
        ))
        .step(PlanStep::kernel(
            "axpby",
            9,
            vec![("m", v), ("n", v)],
            vec![1.0, 0.0, ridge],
            vec![gyy, aux.wh.0],
            vec![greg],
            true,
        ))
        .step(PlanStep::kernel(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", v), ("n", v), ("k", v)],
            vec![1.0],
            vec![aux.wh.0, greg],
            vec![pg],
            true,
        ))
        .step(PlanStep::kernel(
            "spd_congruence",
            7,
            vec![("n", v)],
            vec![spd_alpha],
            vec![pg],
            vec![lie],
            true,
        ))
        .step(PlanStep::kernel(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", v), ("n", v), ("k", v)],
            vec![1.0],
            vec![lie, aux.wh.0],
            vec![wtmp],
            true,
        ))
        .step(PlanStep::kernel(
            "axpby",
            9,
            vec![("m", v), ("n", v)],
            vec![1.0, 0.0, 0.0],
            vec![wtmp, aux.wh.0],
            vec![aux.wh.1],
            true,
        ))
        .step(PlanStep::kernel(
            "bgemm_nn",
            1,
            vec![("batch", 1), ("m", v), ("n", h), ("k", v)],
            vec![1.0],
            vec![aux.wh.1, cyh],
            vec![what],
            true,
        ));
    (b, what)
}

#[allow(clippy::too_many_arguments)]
fn emit_pg(
    b: PlanBuilder,
    shape: StepShape,
    vw: &StepViews,
    base: &BasePersist,
    fwd: &FwdScratch,
    aux: &BoepAux,
    what: ValId,
    pg_params: [f32; 4],
) -> PlanBuilder {
    let (s, d, h, v) = (shape.seq, shape.dim, shape.hidden, shape.vocab);
    let [lr, ridge, beta, decay] = pg_params;
    let f32_l = BlockLayout::f32();
    let (b, dh) = b.scratch(f32_l, vw.vsh, ArenaLane::Compute);
    let (b, g2) = b.scratch(f32_l, vw.vw2, ArenaLane::Compute);
    let (b, g1) = b.scratch(f32_l, vw.vw1, ArenaLane::Compute);
    b.step(PlanStep::kernel(
        "bgemm_nn",
        1,
        vec![("batch", 1), ("m", s), ("n", h), ("k", v)],
        vec![1.0],
        vec![fwd.del, what],
        vec![dh],
        true,
    ))
    .step(PlanStep::kernel(
        "bgemm_tn",
        2,
        vec![("batch", 1), ("m", h), ("n", v), ("k", s)],
        vec![1.0],
        vec![fwd.h1, fwd.del],
        vec![g2],
        true,
    ))
    .step(PlanStep::kernel(
        "bgemm_tn",
        2,
        vec![("batch", 1), ("m", d), ("n", h), ("k", s)],
        vec![1.0],
        vec![fwd.xn, dh],
        vec![g1],
        true,
    ))
    .step(PlanStep::kernel(
        "polya_gamma",
        8,
        vec![("m", h), ("n", v)],
        vec![1.0, beta, ridge, lr, decay],
        vec![base.w2.0, base.m2.0, g2, aux.p2],
        vec![base.w2.1, base.m2.1],
        true,
    ))
    .step(PlanStep::kernel(
        "polya_gamma",
        8,
        vec![("m", d), ("n", h)],
        vec![1.0, beta, ridge, lr, decay],
        vec![base.w1.0, base.m1.0, g1, aux.p1],
        vec![base.w1.1, base.m1.1],
        true,
    ))
}

fn boep_specs(gemm_sched: TileSchedule) -> Vec<(KernelSpec, TileSchedule)> {
    let def = TileSchedule::default();
    vec![
        (ops::rms_norm(), def),
        (ops::bgemm(false, false, false, gemm_sched), gemm_sched),
        (ops::bgemm(true, false, false, gemm_sched), gemm_sched),
        (ops::lse_max(), def),
        (ops::lse_row(), def),
        (ops::nll_loss(), def),
        (ops::softmax_delta(), def),
        (ops::spd_congruence(), def),
        (ops::polya_gamma(), def),
        (ops::axpby(), def),
    ]
}

/// Lower a full derivative-free, transpose-free BO-EP training step
/// (`BayesOp.lean` §2 operator identification + `[Li24]` left-Lie SPD whitener
/// + `BayesOp.lean` §5 Pólya–Gamma belief updates) into ONE pure SSA
/// [`CompiledPlan`](baux_ir::plan::CompiledPlan) executable on `Cpu`,
/// `Metal`, and `Cuda`.
#[allow(clippy::too_many_arguments)]
pub fn lower_boep(
    shape: StepShape,
    lr: f32,
    ridge: f32,
    beta: f32,
    decay: f32,
    spd_alpha: f32,
    gemm_sched: TileSchedule,
) -> Result<StepPlan, String> {
    let vw = check_shape(shape, "lower_boep")?;
    let (b, base, aux) = alloc_boep(shape, &vw)?;
    let (b, fwd) = emit_fwd(b, shape, &vw, &base, aux.nll.1, 3);
    let (b, what) = emit_whiten(b, shape, &fwd, &aux, ridge, spd_alpha);
    let plan = emit_pg(
        b,
        shape,
        &vw,
        &base,
        &fwd,
        &aux,
        what,
        [lr, ridge, beta, decay],
    )
    .compile()?;
    Ok(StepPlan {
        plan,
        specs: boep_specs(gemm_sched),
        slots: StepSlots {
            x: base.x,
            labels: base.lbl,
            norm_w: base.nw,
            w_in: base.w1.0,
            w_out: base.w2.0,
            msg_in: base.m1.0,
            msg_out: base.m2.0,
            prec_in: Some(aux.p1),
            prec_out: Some(aux.p2),
            whitener: Some(aux.wh.0),
            nll: aux.nll.0,
        },
    })
}
