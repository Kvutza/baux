//! SSA [`CompiledPlan`] lowering for batched multi-trust-region Bayesian
//! optimization (`TuRBO-m` / `RAASP` + `ENN`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::plan::{CompiledPlan, PlanBuilder, PlanStep, Sharding, ValId};
use crate::uop::{KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use baux_semantics::neighbor::UncertaintyLaw;

use super::kernels;

/// Static dimensions for batched multi-trust-region Bayesian optimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoShape {
    /// Number of active trust regions `m >= 1`.
    pub regions: u32,
    /// Candidates per trust region `qtr >= 1` (`queries = regions * qtr`).
    pub qtr: u32,
    /// Nearest neighbors per query `k >= 1`.
    pub k: u32,
    /// Parameter space dimension `dim >= 1`.
    pub dim: u32,
}

impl BoShape {
    #[must_use]
    pub const fn queries(self) -> u32 {
        self.regions.saturating_mul(self.qtr)
    }
}

/// Hyperparameters for [`lower_bo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoCfg {
    pub epistemic: f32,
    pub aleatoric: f32,
    pub law: UncertaintyLaw,
    pub aff_a: f32,
    pub aff_b: f32,
    pub aff_c: f32,
    pub beta: f32,
}

impl Default for BoCfg {
    fn default() -> Self {
        Self {
            epistemic: 1.0,
            aleatoric: 0.0,
            law: UncertaintyLaw::InversePrecision,
            aff_a: 0.0,
            aff_b: 1.0,
            aff_c: 1.0,
            beta: 1.96,
        }
    }
}

/// Persistent SSA slots exposed by [`lower_bo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoSlots {
    pub cen: ValId,
    pub rad: ValId,
    pub lo: ValId,
    pub hi: ValId,
    pub udraw: ValId,
    pub mask: ValId,
    pub trid: ValId,
    pub qs: ValId,
    pub xs: ValId,
    pub ard: ValId,
    pub sscale: ValId,
    pub nvar: ValId,
    pub ys: ValId,
    pub qidx: ValId,
    pub znorm: ValId,
    pub mean: ValId,
    pub se: ValId,
    pub l2: ValId,
    pub ucb: ValId,
    pub ts: ValId,
    pub trbest: ValId,
}

/// Compiled multi-trust-region BO + ENN plan runnable on `State<Cpu>`,
/// `State<Metal>`, and `State<Cuda>`.
#[derive(Clone, Debug)]
pub struct BoPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: BoSlots,
    pub shape: BoShape,
}

#[derive(Clone, Copy)]
struct BoDims {
    m: u32,
    qtr: u32,
    q: u32,
    k: u32,
    d: u32,
    qk: u32,
}

#[derive(Clone, Copy)]
struct BoViews {
    md: ViewSpec,
    d: ViewSpec,
    qd: ViewSpec,
    qkd: ViewSpec,
    qk: ViewSpec,
    q: ViewSpec,
    m: ViewSpec,
}

#[derive(Clone, Copy)]
struct BoOuts {
    qs: ValId,
    mean: ValId,
    se: ValId,
    l2: ValId,
    ucb: ValId,
    ts: ValId,
    trbest: ValId,
}

#[derive(Clone, Copy)]
struct BoScratch {
    qd2: ValId,
    wraw: ValId,
    wsum: ValId,
    wnorm: ValId,
    w2nz: ValId,
    muraw: ValId,
    w2sum: ValId,
    vnoise: ValId,
    dvar: ValId,
    sqnz: ValId,
    zsum: ValId,
}

/// Builds the constant index vectors `(trid [q], qidx [q * k])` for
/// [`BoShape`].
#[must_use]
pub fn bo_indices(shape: BoShape) -> (Vec<u32>, Vec<u32>) {
    let q = shape.queries();
    let qk = (q as usize).saturating_mul(shape.k as usize);
    let mut trid = Vec::with_capacity(q as usize);
    let mut qidx = Vec::with_capacity(qk);
    for tr in 0..shape.regions {
        for j in 0..shape.qtr {
            let qi = tr * shape.qtr + j;
            trid.push(tr);
            for _ in 0..shape.k {
                qidx.push(qi);
            }
        }
    }
    (trid, qidx)
}

fn view(dims: &[u64], bytes: u64, label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, bytes)
        .ok_or_else(|| format!("invalid bo view for {label}: dims={dims:?}"))
}

fn validate_bo(shape: BoShape, cfg: BoCfg) -> Result<BoDims, String> {
    let bad_shape = shape.regions == 0 || shape.qtr == 0 || shape.k == 0 || shape.dim == 0;
    let bad_cfg = !cfg.epistemic.is_finite()
        || cfg.epistemic <= 0.0
        || !cfg.aleatoric.is_finite()
        || cfg.aleatoric < 0.0
        || !cfg.aff_a.is_finite()
        || !cfg.aff_b.is_finite()
        || !cfg.aff_c.is_finite()
        || cfg.aff_c <= 0.0
        || !cfg.beta.is_finite();
    if bad_shape || bad_cfg {
        return Err(format!("invalid lower_bo inputs: {shape:?} {cfg:?}"));
    }
    let q = shape
        .regions
        .checked_mul(shape.qtr)
        .ok_or_else(|| String::from("bo regions * qtr overflow"))?;
    let qk = q
        .checked_mul(shape.k)
        .ok_or_else(|| String::from("bo q * k overflow"))?;
    Ok(BoDims {
        m: shape.regions,
        qtr: shape.qtr,
        q,
        k: shape.k,
        d: shape.dim,
        qk,
    })
}

fn bo_views(d: BoDims) -> Result<BoViews, String> {
    Ok(BoViews {
        md: view(&[u64::from(d.m), u64::from(d.d)], 4, "md")?,
        d: view(&[u64::from(d.d)], 4, "d")?,
        qd: view(&[u64::from(d.q), u64::from(d.d)], 4, "qd")?,
        qkd: view(&[u64::from(d.qk), u64::from(d.d)], 4, "qkd")?,
        qk: view(&[u64::from(d.qk)], 4, "qk")?,
        q: view(&[u64::from(d.q)], 4, "q")?,
        m: view(&[u64::from(d.m)], 4, "m")?,
    })
}

fn push_persist(mut b: PlanBuilder, views: &[ViewSpec], out: &mut Vec<ValId>) -> PlanBuilder {
    for &vs in views {
        let (next, id) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
        b = next;
        out.push(id);
    }
    b
}

fn alloc_slots(v: &BoViews) -> Result<(PlanBuilder, BoSlots, BoOuts), String> {
    let mut ins = Vec::with_capacity(15);
    let b = push_persist(
        PlanBuilder::new("bo_batch"),
        &[v.md, v.md, v.d, v.d, v.qd, v.qd, v.q],
        &mut ins,
    );
    let (b, qs0) = b.persistent(BlockLayout::f32(), v.qd, Sharding::Replicated);
    let (b, qs1) = b.linear(qs0)?;
    ins.push(qs0);
    let mut b = push_persist(b, &[v.qkd, v.d, v.qk, v.qk, v.qk, v.qk, v.qk], &mut ins);
    let mut base = Vec::with_capacity(6);
    let mut lin = Vec::with_capacity(6);
    for vs in [v.q, v.q, v.q, v.q, v.q, v.m] {
        let (b1, id0) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
        let (b2, id1) = b1.linear(id0)?;
        b = b2;
        base.push(id0);
        lin.push(id1);
    }
    let slots = BoSlots {
        cen: ins[0],
        rad: ins[1],
        lo: ins[2],
        hi: ins[3],
        udraw: ins[4],
        mask: ins[5],
        trid: ins[6],
        qs: ins[7],
        xs: ins[8],
        ard: ins[9],
        sscale: ins[10],
        nvar: ins[11],
        ys: ins[12],
        qidx: ins[13],
        znorm: ins[14],
        mean: base[0],
        se: base[1],
        l2: base[2],
        ucb: base[3],
        ts: base[4],
        trbest: base[5],
    };
    let outs = BoOuts {
        qs: qs1,
        mean: lin[0],
        se: lin[1],
        l2: lin[2],
        ucb: lin[3],
        ts: lin[4],
        trbest: lin[5],
    };
    Ok((b, slots, outs))
}

fn alloc_scratch(mut b: PlanBuilder, v: &BoViews) -> (PlanBuilder, BoScratch) {
    let views = [v.qk, v.qk, v.q, v.qk, v.qk, v.q, v.q, v.q, v.q, v.q, v.q];
    let mut w = Vec::with_capacity(views.len());
    for vs in views {
        let (next, id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
        b = next;
        w.push(id);
    }
    let scratch = BoScratch {
        qd2: w[0],
        wraw: w[1],
        wsum: w[2],
        wnorm: w[3],
        w2nz: w[4],
        muraw: w[5],
        w2sum: w[6],
        vnoise: w[7],
        dvar: w[8],
        sqnz: w[9],
        zsum: w[10],
    };
    (b, scratch)
}

fn emit_weights(
    b: PlanBuilder,
    d: BoDims,
    cfg: BoCfg,
    s: &BoSlots,
    o: &BoOuts,
    w: &BoScratch,
) -> PlanBuilder {
    b.step(PlanStep::kernel(
        "bo_raasp",
        0,
        vec![("q", d.q), ("m", d.m), ("d", d.d)],
        vec![],
        vec![s.cen, s.rad, s.lo, s.hi, s.udraw, s.mask, s.trid],
        vec![o.qs],
        false,
    ))
    .step(PlanStep::kernel(
        "bo_qdist",
        1,
        vec![("qk", d.qk), ("q", d.q), ("d", d.d)],
        vec![cfg.epistemic, cfg.aleatoric],
        vec![s.xs, o.qs, s.ard, s.sscale, s.nvar, s.qidx],
        vec![w.qd2, w.wraw],
        true,
    ))
    .step(PlanStep::kernel(
        "bo_wsum",
        2,
        vec![("q", d.q), ("k", d.k)],
        vec![],
        vec![w.wraw],
        vec![w.wsum],
        true,
    ))
    .step(PlanStep::kernel(
        "bo_wnorm",
        3,
        vec![("qk", d.qk), ("q", d.q)],
        vec![cfg.aleatoric],
        vec![w.wraw, w.wsum, s.nvar, s.qidx],
        vec![w.wnorm, w.w2nz],
        true,
    ))
}

fn emit_moments(mut b: PlanBuilder, d: BoDims, s: &BoSlots, w: &BoScratch) -> PlanBuilder {
    let qk_dims = vec![("q", d.q), ("k", d.k)];
    let dots = [
        (w.wnorm, s.ys, w.muraw),
        (w.wnorm, w.wnorm, w.w2sum),
        (w.wnorm, s.nvar, w.vnoise),
        (w.wnorm, w.qd2, w.dvar),
    ];
    for (lhs, rhs, out) in dots {
        b = b.step(PlanStep::kernel(
            "bo_dot",
            4,
            qk_dims.clone(),
            vec![],
            vec![lhs, rhs],
            vec![out],
            true,
        ));
    }
    b.step(PlanStep::kernel(
        "bo_wsum",
        2,
        qk_dims,
        vec![],
        vec![w.w2nz],
        vec![w.sqnz],
        true,
    ))
}

fn emit_acq(
    b: PlanBuilder,
    d: BoDims,
    cfg: BoCfg,
    s: &BoSlots,
    o: &BoOuts,
    w: &BoScratch,
) -> PlanBuilder {
    let (linv, lbv, lgeo) = match cfg.law {
        UncertaintyLaw::InversePrecision => (1.0, 0.0, 0.0),
        UncertaintyLaw::BiasVariance => (0.0, 1.0, 0.0),
        UncertaintyLaw::Geometric => (0.0, 0.0, 1.0),
    };
    b.step(PlanStep::kernel(
        "bo_post",
        5,
        vec![("q", d.q)],
        vec![
            cfg.epistemic,
            cfg.aleatoric,
            linv,
            lbv,
            lgeo,
            cfg.aff_a,
            cfg.aff_b,
            cfg.aff_c,
            cfg.beta,
        ],
        vec![w.muraw, w.wsum, w.w2sum, w.vnoise, w.dvar, w.sqnz],
        vec![o.mean, o.se, o.l2, o.ucb],
        true,
    ))
    .step(PlanStep::kernel(
        "bo_thompson",
        6,
        vec![("q", d.q), ("k", d.k)],
        vec![],
        vec![w.wnorm, s.znorm, o.mean, o.se, o.l2],
        vec![w.zsum, o.ts],
        true,
    ))
    .step(PlanStep::kernel(
        "bo_trbest",
        7,
        vec![("m", d.m), ("qtr", d.qtr)],
        vec![],
        vec![o.ucb],
        vec![o.trbest],
        true,
    ))
}

fn bo_specs() -> Vec<(KernelSpec, TileSchedule)> {
    let def = TileSchedule::default();
    vec![
        (kernels::bo_raasp(), def),
        (kernels::bo_qdist(), def),
        (kernels::bo_wsum(), def),
        (kernels::bo_wnorm(), def),
        (kernels::bo_dot(), def),
        (kernels::bo_post(), def),
        (kernels::bo_thompson(), def),
        (kernels::bo_trbest(), def),
    ]
}

/// Lowers multi-trust-region RAASP candidate perturbation,
/// ARD/Conformal/Hyperbolic ENN posterior (`InversePrecision`, `BiasVariance`,
/// `Geometric`), Affine calibration, UCB + Thompson (`enn_draw`) acquisition,
/// and per-trust-region candidate reduction into one pure `#![no_std]` SSA
/// [`CompiledPlan`].
pub fn lower_bo(shape: BoShape, cfg: BoCfg) -> Result<BoPlan, String> {
    let dims = validate_bo(shape, cfg)?;
    let views = bo_views(dims)?;
    let (b, slots, outs) = alloc_slots(&views)?;
    let (b, scratch) = alloc_scratch(b, &views);
    let b = emit_weights(b, dims, cfg, &slots, &outs, &scratch);
    let b = emit_moments(b, dims, &slots, &scratch);
    let plan = emit_acq(b, dims, cfg, &slots, &outs, &scratch).compile()?;
    Ok(BoPlan {
        plan,
        specs: bo_specs(),
        slots,
        shape,
    })
}
