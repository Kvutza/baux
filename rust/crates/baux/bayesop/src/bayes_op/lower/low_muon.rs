//! Polar-Express Muon two-layer training step lowering (`lower_muon`).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::low_model::make_view;
use super::step as step_m;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, PlanStep, Sharding, ValId};
use baux_ir::uop::{KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout};
use baux_semantics::muon::{MEQ_FLOOR, POLAR};

struct PolarArgs {
    rows: u32,
    cols: u32,
    grad_id: ValId,
    w_in: ValId,
    w_out: ValId,
    mom_in: ValId,
    mom_out: ValId,
    lr: f32,
    mu: f32,
    decay: f32,
}

fn append_polar(mut b: PlanBuilder, p: PolarArgs) -> Result<PlanBuilder, String> {
    let f32_l = BlockLayout::f32();
    let vw = make_view(&[u64::from(p.rows), u64::from(p.cols)], f32_l, "muon_w")?;
    let vrr = make_view(&[u64::from(p.rows), u64::from(p.rows)], f32_l, "muon_a")?;
    let v1 = make_view(&[1], f32_l, "muon_ssq")?;
    let (nb, upd_id) = b.scratch(f32_l, vw, ArenaLane::Compute);
    let (nb, ssq_id) = nb.scratch(f32_l, v1, ArenaLane::Compute);
    let (nb, mut cur_x) = nb.scratch(f32_l, vw, ArenaLane::Compute);
    b = nb
        .step(PlanStep::kernel(
            "muon_mom",
            8,
            vec![("m", p.rows), ("n", p.cols)],
            vec![p.mu],
            vec![p.grad_id, p.mom_in],
            vec![p.mom_out, upd_id],
            true,
        ))
        .step(PlanStep::kernel(
            "muon_norm",
            9,
            vec![("n", p.rows.saturating_mul(p.cols))],
            vec![MEQ_FLOOR],
            vec![upd_id],
            vec![ssq_id, cur_x],
            true,
        ));
    for poly in POLAR {
        let (nb, a_id) = b.scratch(f32_l, vrr, ArenaLane::Compute);
        let (nb, a2_id) = nb.scratch(f32_l, vrr, ArenaLane::Compute);
        let (nb, b_id) = nb.scratch(f32_l, vrr, ArenaLane::Compute);
        let (nb, nx_id) = nb.scratch(f32_l, vw, ArenaLane::Compute);
        b = nb
            .step(PlanStep::kernel(
                "bgemm_nt",
                3,
                vec![("batch", 1), ("m", p.rows), ("n", p.rows), ("k", p.cols)],
                vec![1.0],
                vec![cur_x, cur_x],
                vec![a_id],
                true,
            ))
            .step(PlanStep::kernel(
                "bgemm_nn",
                1,
                vec![("batch", 1), ("m", p.rows), ("n", p.rows), ("k", p.rows)],
                vec![1.0],
                vec![a_id, a_id],
                vec![a2_id],
                true,
            ))
            .step(PlanStep::kernel(
                "axpby",
                10,
                vec![("m", p.rows), ("n", p.rows)],
                vec![poly.b, poly.c, poly.a],
                vec![a_id, a2_id],
                vec![b_id],
                true,
            ))
            .step(PlanStep::kernel(
                "bgemm_nn",
                1,
                vec![("batch", 1), ("m", p.rows), ("n", p.cols), ("k", p.rows)],
                vec![1.0],
                vec![b_id, cur_x],
                vec![nx_id],
                true,
            ));
        cur_x = nx_id;
    }
    Ok(b.step(PlanStep::kernel(
        "axpby",
        10,
        vec![("m", p.rows), ("n", p.cols)],
        vec![1.0 - p.lr * p.decay, -p.lr, 0.0],
        vec![p.w_in, cur_x],
        vec![p.w_out],
        true,
    )))
}

fn alloc_muon(
    vw: &step_m::StepViews,
) -> Result<(PlanBuilder, step_m::BasePersist, (ValId, ValId)), String> {
    let (b, x, lbl, nw, w1, m1) = step_m::alloc_head("muon_step", vw)?;
    let (b, w2, m2) = step_m::alloc_layer2(b, vw)?;
    let (b, nll0) = b.persistent(BlockLayout::f32(), vw.vs, Sharding::Replicated);
    let (b, nll1) = b.linear(nll0)?;
    Ok((
        b,
        step_m::BasePersist {
            x,
            lbl,
            nw,
            w1,
            m1,
            w2,
            m2,
        },
        (nll0, nll1),
    ))
}

fn emit_grads(
    b: PlanBuilder,
    shape: step_m::StepShape,
    vw: &step_m::StepViews,
    base: &step_m::BasePersist,
    fwd: &step_m::FwdScratch,
) -> (PlanBuilder, ValId, ValId) {
    let (s, d, h, v) = (shape.seq, shape.dim, shape.hidden, shape.vocab);
    let f32_l = BlockLayout::f32();
    let (b, dh) = b.scratch(f32_l, vw.vsh, ArenaLane::Compute);
    let (b, g2) = b.scratch(f32_l, vw.vw2, ArenaLane::Compute);
    let (b, g1) = b.scratch(f32_l, vw.vw1, ArenaLane::Compute);
    let b = b
        .step(PlanStep::kernel(
            "bgemm_nt",
            3,
            vec![("batch", 1), ("m", s), ("n", h), ("k", v)],
            vec![1.0],
            vec![fwd.del, base.w2.0],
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
        ));
    (b, g1, g2)
}

fn muon_specs(gemm_sched: TileSchedule) -> Vec<(KernelSpec, TileSchedule)> {
    let def = TileSchedule::default();
    vec![
        (ops::rms_norm(), def),
        (ops::bgemm(false, false, false, gemm_sched), gemm_sched),
        (ops::bgemm(true, false, false, gemm_sched), gemm_sched),
        (ops::bgemm(false, true, false, gemm_sched), gemm_sched),
        (ops::lse_max(), def),
        (ops::lse_row(), def),
        (ops::nll_loss(), def),
        (ops::softmax_delta(), def),
        (ops::muon_mom(), def),
        (ops::muon_norm(), def),
        (ops::axpby(), def),
    ]
}

/// Lower a full Polar-Express Muon training step (`semantics::muon::POLAR`,
/// Amsel et al. arXiv:2505.16932v2) into ONE pure SSA
/// [`CompiledPlan`](baux_ir::plan::CompiledPlan) executable
/// identically on `Cpu`, `Metal`, and `Cuda`.
pub fn lower_muon(
    shape: step_m::StepShape,
    lr: f32,
    mu: f32,
    decay: f32,
    gemm_sched: TileSchedule,
) -> Result<step_m::StepPlan, String> {
    let vw = step_m::check_shape(shape, "lower_muon")?;
    let (b, base, nll) = alloc_muon(&vw)?;
    let (b, fwd) = step_m::emit_fwd(b, shape, &vw, &base, nll.1, 4);
    let (b, g1, g2) = emit_grads(b, shape, &vw, &base, &fwd);
    let b = append_polar(
        b,
        PolarArgs {
            rows: shape.hidden,
            cols: shape.vocab,
            grad_id: g2,
            w_in: base.w2.0,
            w_out: base.w2.1,
            mom_in: base.m2.0,
            mom_out: base.m2.1,
            lr,
            mu,
            decay,
        },
    )?;
    let b = append_polar(
        b,
        PolarArgs {
            rows: shape.dim,
            cols: shape.hidden,
            grad_id: g1,
            w_in: base.w1.0,
            w_out: base.w1.1,
            mom_in: base.m1.0,
            mom_out: base.m1.1,
            lr,
            mu,
            decay,
        },
    )?;
    let plan = b.compile()?;
    Ok(step_m::StepPlan {
        plan,
        specs: muon_specs(gemm_sched),
        slots: step_m::StepSlots {
            x: base.x,
            labels: base.lbl,
            norm_w: base.nw,
            w_in: base.w1.0,
            w_out: base.w2.0,
            msg_in: base.m1.0,
            msg_out: base.m2.0,
            prec_in: None,
            prec_out: None,
            whitener: None,
            nll: nll.0,
        },
    })
}
