//! SSA [`CompiledPlan`] lowering for batched Local Ordinary Kriging (`laGP`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ops;
use crate::plan::{CompiledPlan, PlanBuilder, PlanStep, Sharding, ValId};
use crate::uop::{KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use baux_semantics::optimizer::krig::{KrigKernel, MAX_K};

use super::kernels;

const TAU_FLOOR: f32 = 1.0e-9;

/// Static dimensions for batched Local Ordinary Kriging (`k <= MAX_K = 32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KrigShape {
    pub queries: u32,
    pub k: u32,
    pub dim: u32,
}

/// Hyperparameters for [`lower_krig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KrigCfg {
    pub kernel: KrigKernel,
    pub lengthscale: f32,
    pub nugget: f32,
    pub lip: f32,
    pub spd_steps: u32,
    pub spd_tol: f32,
}

impl Default for KrigCfg {
    fn default() -> Self {
        Self {
            kernel: KrigKernel::Matern52,
            lengthscale: 1.0,
            nugget: 1.0e-3,
            lip: 1.0,
            spd_steps: 48,
            spd_tol: 1.0e-5,
        }
    }
}

/// Persistent SSA slots exposed by [`lower_krig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KrigSlots {
    pub xs: ValId,
    pub qs: ValId,
    pub ys: ValId,
    pub qidx: ValId,
    pub pi: ValId,
    pub pj: ValId,
    pub mean: ValId,
    pub var: ValId,
    pub std: ValId,
    pub cone: ValId,
}

/// Compiled batched `laGP` plan runnable on `State<Cpu>`, `State<Metal>`, and
/// `State<Cuda>`.
#[derive(Clone, Debug)]
pub struct KrigPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: KrigSlots,
    pub shape: KrigShape,
}

#[derive(Clone, Copy)]
struct KrigDims {
    q: u32,
    k: u32,
    d: u32,
    qk: u32,
    qkk: u32,
}

#[derive(Clone, Copy)]
struct KrigViews {
    xs: ViewSpec,
    qs: ViewSpec,
    ys: ViewSpec,
    qk: ViewSpec,
    qkk: ViewSpec,
    q: ViewSpec,
    kk: ViewSpec,
}

#[derive(Clone, Copy)]
struct KrigOuts {
    mean: ValId,
    var: ValId,
    std: ValId,
    cone: ValId,
}

#[derive(Clone, Copy)]
struct KrigWork {
    d2: ValId,
    kmat: ValId,
    qd2: ValId,
    kq: ValId,
    ybar: ValId,
    yc: ValId,
    qfac: ValId,
    inv: ValId,
    sol1: ValId,
    soly: ValId,
    solk: ValId,
    s: [ValId; 6],
    tr_inv: ValId,
}

/// Builds the constant index vectors `(qidx [q*k], pi [q*k*k], pj [q*k*k])`.
#[must_use]
pub fn krig_indices(queries: u32, k: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let qk = (queries as usize).saturating_mul(k as usize);
    let qkk = qk.saturating_mul(k as usize);
    let mut qidx = Vec::with_capacity(qk);
    let mut pi = Vec::with_capacity(qkk);
    let mut pj = Vec::with_capacity(qkk);
    for q in 0..queries {
        let base = q * k;
        for i in 0..k {
            qidx.push(q);
            for j in 0..k {
                pi.push(base + i);
                pj.push(base + j);
            }
        }
    }
    (qidx, pi, pj)
}

fn view(dims: &[u64], bytes: u64, label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, bytes)
        .ok_or_else(|| format!("invalid krig view for {label}: dims={dims:?}"))
}

fn validate_dims(shape: KrigShape, cfg: KrigCfg) -> Result<KrigDims, String> {
    let bad_shape =
        shape.queries == 0 || shape.k == 0 || (shape.k as usize) > MAX_K || shape.dim == 0;
    let bad_cfg = !cfg.lengthscale.is_finite()
        || cfg.lengthscale <= 0.0
        || !cfg.nugget.is_finite()
        || cfg.nugget < 0.0
        || !cfg.lip.is_finite()
        || cfg.lip < 0.0
        || !cfg.spd_tol.is_finite()
        || cfg.spd_tol < 0.0;
    if bad_shape || bad_cfg {
        return Err(format!("invalid lower_krig inputs: {shape:?} {cfg:?}"));
    }
    let qk = shape
        .queries
        .checked_mul(shape.k)
        .ok_or_else(|| String::from("krig q * k overflow"))?;
    let qkk = qk
        .checked_mul(shape.k)
        .ok_or_else(|| String::from("krig q * k * k overflow"))?;
    Ok(KrigDims {
        q: shape.queries,
        k: shape.k,
        d: shape.dim,
        qk,
        qkk,
    })
}

fn build_views(d: KrigDims) -> Result<KrigViews, String> {
    Ok(KrigViews {
        xs: view(&[u64::from(d.qk), u64::from(d.d)], 4, "xs")?,
        qs: view(&[u64::from(d.q), u64::from(d.d)], 4, "qs")?,
        ys: view(&[u64::from(d.q), u64::from(d.k)], 4, "ys")?,
        qk: view(&[u64::from(d.qk)], 4, "qk")?,
        qkk: view(&[u64::from(d.qkk)], 4, "qkk")?,
        q: view(&[u64::from(d.q)], 4, "q")?,
        kk: view(&[u64::from(d.q), u64::from(d.k), u64::from(d.k)], 4, "kk")?,
    })
}

fn alloc_slots(v: &KrigViews) -> Result<(PlanBuilder, KrigSlots, KrigOuts), String> {
    let mut b = PlanBuilder::new("krig_batch");
    let mut ins = Vec::with_capacity(6);
    for vs in [v.xs, v.qs, v.ys, v.qk, v.qkk, v.qkk] {
        let (next, id) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
        b = next;
        ins.push(id);
    }
    let mut base = Vec::with_capacity(4);
    let mut lin = Vec::with_capacity(4);
    for _ in 0..4 {
        let (b1, id0) = b.persistent(BlockLayout::f32(), v.q, Sharding::Replicated);
        let (b2, id1) = b1.linear(id0)?;
        b = b2;
        base.push(id0);
        lin.push(id1);
    }
    let slots = KrigSlots {
        xs: ins[0],
        qs: ins[1],
        ys: ins[2],
        qidx: ins[3],
        pi: ins[4],
        pj: ins[5],
        mean: base[0],
        var: base[1],
        std: base[2],
        cone: base[3],
    };
    let outs = KrigOuts {
        mean: lin[0],
        var: lin[1],
        std: lin[2],
        cone: lin[3],
    };
    Ok((b, slots, outs))
}

fn alloc_work(mut b: PlanBuilder, v: &KrigViews) -> (PlanBuilder, KrigWork) {
    let views = [
        v.qkk, v.kk, v.qk, v.qk, v.q, v.qk, v.kk, v.kk, v.qk, v.qk, v.qk, v.q, v.q, v.q, v.q, v.q,
        v.q, v.q,
    ];
    let mut w = Vec::with_capacity(views.len());
    for vs in views {
        let (next, id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
        b = next;
        w.push(id);
    }
    let work = KrigWork {
        d2: w[0],
        kmat: w[1],
        qd2: w[2],
        kq: w[3],
        ybar: w[4],
        yc: w[5],
        qfac: w[6],
        inv: w[7],
        sol1: w[8],
        soly: w[9],
        solk: w[10],
        s: [w[11], w[12], w[13], w[14], w[15], w[16]],
        tr_inv: w[17],
    };
    (b, work)
}

fn emit_prep(
    b: PlanBuilder,
    d: KrigDims,
    cfg: KrigCfg,
    names: (&'static str, &'static str),
    s: &KrigSlots,
    o: &KrigOuts,
    w: &KrigWork,
) -> PlanBuilder {
    let inv_ell = 1.0 / cfg.lengthscale;
    let inv_k = 1.0 / (d.k as f32);
    b.step(PlanStep::kernel(
        names.0,
        0,
        vec![("qkk", d.qkk), ("qk", d.qk), ("d", d.d)],
        vec![inv_ell],
        vec![s.xs, s.pi, s.pj],
        vec![w.d2, w.kmat],
        false,
    ))
    .step(PlanStep::kernel(
        names.1,
        1,
        vec![("qk", d.qk), ("q", d.q), ("d", d.d)],
        vec![inv_ell],
        vec![s.xs, s.qs, s.qidx],
        vec![w.qd2, w.kq],
        true,
    ))
    .step(PlanStep::kernel(
        "krig_cone",
        8,
        vec![("q", d.q), ("k", d.k)],
        vec![cfg.lip],
        vec![w.qd2, s.ys],
        vec![o.cone],
        true,
    ))
    .step(PlanStep::kernel(
        "krig_ymean",
        2,
        vec![("q", d.q), ("k", d.k)],
        vec![inv_k],
        vec![s.ys],
        vec![w.ybar],
        true,
    ))
    .step(PlanStep::kernel(
        "krig_ycent",
        3,
        vec![("qk", d.qk), ("q", d.q)],
        vec![],
        vec![s.ys, w.ybar, s.qidx],
        vec![w.yc],
        true,
    ))
}

fn emit_solve(
    b: PlanBuilder,
    d: KrigDims,
    cfg: KrigCfg,
    s: &KrigSlots,
    w: &KrigWork,
) -> PlanBuilder {
    let steps = cfg.spd_steps.max(1);
    b.step(PlanStep::kernel(
        "spd_tiny",
        4,
        vec![("batch", d.q), ("dim", d.k), ("steps", steps)],
        vec![cfg.nugget, cfg.spd_tol],
        vec![w.kmat],
        vec![w.qfac, w.inv],
        true,
    ))
    .step(PlanStep::kernel(
        "krig_rsum",
        5,
        vec![("qk", d.qk), ("k", d.k)],
        vec![],
        vec![w.inv],
        vec![w.sol1],
        true,
    ))
    .step(PlanStep::kernel(
        "krig_mv",
        6,
        vec![("qk", d.qk), ("k", d.k)],
        vec![],
        vec![w.inv, w.yc, s.qidx],
        vec![w.soly],
        true,
    ))
    .step(PlanStep::kernel(
        "krig_mv",
        6,
        vec![("qk", d.qk), ("k", d.k)],
        vec![],
        vec![w.inv, w.kq, s.qidx],
        vec![w.solk],
        true,
    ))
    .step(PlanStep::kernel(
        "krig_trace",
        9,
        vec![("q", d.q), ("qk", d.qk), ("k", d.k)],
        vec![],
        vec![w.inv],
        vec![w.tr_inv],
        true,
    ))
}

fn emit_pred(b: PlanBuilder, d: KrigDims, cfg: KrigCfg, o: &KrigOuts, w: &KrigWork) -> PlanBuilder {
    let eta_eff = cfg.nugget.max(TAU_FLOOR);
    let qk_dims = vec![("q", d.q), ("k", d.k)];
    let dot_pairs = [
        (w.sol1, w.yc, w.s[1]),
        (w.sol1, w.kq, w.s[2]),
        (w.yc, w.soly, w.s[3]),
        (w.kq, w.soly, w.s[4]),
        (w.kq, w.solk, w.s[5]),
    ];
    let mut b = b.step(PlanStep::kernel(
        "krig_ymean",
        2,
        qk_dims.clone(),
        vec![1.0],
        vec![w.sol1],
        vec![w.s[0]],
        true,
    ));
    for (lhs, rhs, out) in dot_pairs {
        b = b.step(PlanStep::kernel(
            "krig_dot",
            7,
            qk_dims.clone(),
            vec![],
            vec![lhs, rhs],
            vec![out],
            true,
        ));
    }
    b.step(PlanStep::kernel(
        "krig_pred",
        10,
        vec![("q", d.q)],
        vec![d.k as f32, eta_eff],
        vec![
            w.s[0], w.s[1], w.s[2], w.s[3], w.s[4], w.s[5], w.ybar, w.tr_inv,
        ],
        vec![o.mean, o.var, o.std],
        true,
    ))
}

fn krig_specs(
    kernel: KrigKernel,
    d2_nm: &'static str,
    qd2_nm: &'static str,
) -> Vec<(KernelSpec, TileSchedule)> {
    let def = TileSchedule::default();
    let spd = ops::spd_tiny(def);
    let spd_sched = spd.schedule;
    vec![
        (kernels::krig_dist(kernel, d2_nm), def),
        (kernels::krig_qdist(kernel, qd2_nm), def),
        (kernels::krig_ymean(), def),
        (kernels::krig_ycent(), def),
        (spd, spd_sched),
        (kernels::krig_rsum(), def),
        (kernels::krig_mv(), def),
        (kernels::krig_dot(), def),
        (kernels::krig_cone(), def),
        (kernels::krig_trace(), def),
        (kernels::krig_pred(), def),
    ]
}

/// Lowers exact 24-bit FP32 batched Local Ordinary Kriging + Stage-1 Lipschitz
/// cone filter into one pure `#![no_std]` SSA [`CompiledPlan`].
pub fn lower_krig(
    shape: KrigShape,
    cfg: KrigCfg,
    _gemm_sched: TileSchedule,
) -> Result<KrigPlan, String> {
    let dims = validate_dims(shape, cfg)?;
    let views = build_views(dims)?;
    let (b, slots, outs) = alloc_slots(&views)?;
    let (b, work) = alloc_work(b, &views);
    let names = match cfg.kernel {
        KrigKernel::Matern52 => ("krig_d2_m52", "krig_qd2_m52"),
        KrigKernel::SquaredExp => ("krig_d2_rbf", "krig_qd2_rbf"),
    };
    let b = emit_prep(b, dims, cfg, names, &slots, &outs, &work);
    let b = emit_solve(b, dims, cfg, &slots, &work);
    let plan = emit_pred(b, dims, cfg, &outs, &work).compile()?;
    Ok(KrigPlan {
        plan,
        specs: krig_specs(cfg.kernel, names.0, names.1),
        slots,
        shape,
    })
}
