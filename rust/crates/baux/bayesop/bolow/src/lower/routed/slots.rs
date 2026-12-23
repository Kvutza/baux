//! Persistent SSA slot handles and allocators for dense, shared, routed MoE,
//! and blocked-scan routing tables.

use alloc::string::String;

use super::route::expert_capf;
use crate::lower::emit::make_view;
use crate::lower::opt_ops::OptMode;
use crate::lower::update::{GroupSpec, MatSlot, OptSpec, alloc_mat};
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use semantics::arena::BlockLayout;
use semantics::real::Real;

/// Persistent SSA handles for one dense linear operator (`W_qkv`, `W_out`) or
/// flattened expert stack (`W_gu`, `W_dn`), unified with [`MatSlot`].
pub type DenseSlots = MatSlot;

/// Kaczmarz dual-pullback slot allocation mode for a dense linear operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KaczFlag {
    Off,
    Plain,
    Vel,
}

impl KaczFlag {
    pub const fn from_flags(enabled: bool, vel: bool) -> Self {
        if !enabled {
            Self::Off
        } else if vel {
            Self::Vel
        } else {
            Self::Plain
        }
    }

    const fn as_flags(self) -> (bool, bool) {
        match self {
            Self::Off => (false, false),
            Self::Plain => (true, false),
            Self::Vel => (true, true),
        }
    }
}

/// Persistent SSA handles for one routed Top-K SwiGLU MoE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeSlots {
    pub experts: u32,
    pub top_k: u32,
    pub ffn: u32,
    pub cap: u32,
    pub bufs: Option<MoeBufs>,
    pub w_gu: DenseSlots,
    pub w_dn: DenseSlots,
}

/// Persistent SSA handles for one dense shared SwiGLU expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedSlots {
    pub w_sgu: DenseSlots,
    pub w_sdn: DenseSlots,
}

/// Static lookup tables shared across layers for pure-IR blocked-scan MoE
/// routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteTbl {
    pub blk_b: u32,
    pub blk_c: u32,
    pub cap: u32,
    pub ones_ec: ValId,
    pub zero_eb: ValId,
    pub ones_be: ValId,
    pub zero_e: ValId,
    pub cb_t: ValId,
    pub cb_v: ValId,
    pub tok_b: ValId,
    pub tok_c: ValId,
    pub rt_t: ValId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeBufs {
    pub off: ValId,
    pub tok: ValId,
    pub id_tok: ValId,
    pub weights: ValId,
    pub tok_slots: ValId,
    pub x_tidx: ValId,
    pub r_tidx: ValId,
    pub t_msk: ValId,
}

struct ScanBufs {
    ones_ec: ValId,
    zero_eb: ValId,
    ones_be: ValId,
    zero_e: ValId,
}

struct IdxBufs {
    cb_t: ValId,
    cb_v: ValId,
    tok_b: ValId,
    tok_c: ValId,
    rt_t: ValId,
}

pub fn alloc_dense(
    b: PlanBuilder,
    matrices: u32,
    in_dim: u32,
    out_dim: u32,
    residual: bool,
    opt: OptSpec,
    kacz: KaczFlag,
) -> Result<(PlanBuilder, DenseSlots), String> {
    let (with_kacz, kacz_vel) = kacz.as_flags();
    alloc_mat(
        b,
        matrices,
        in_dim,
        out_dim,
        opt,
        super::super::update::MatFlags {
            residual,
            mnd: opt.default_mnd(),
            kacz: with_kacz,
            kacz_vel,
        },
    )
}

fn alloc_mbuf(b: PlanBuilder, e: u32, r: u32, ec: u32) -> Result<(PlanBuilder, MoeBufs), String> {
    let v_ep1 = make_view(&[u64::from(e + 1)], "moe_off")?;
    let v_r = make_view(&[u64::from(r)], "moe_r")?;
    let v_ec = make_view(&[u64::from(ec)], "moe_ec")?;

    let (b, off) = b.persistent(BlockLayout::f32(), v_ep1, Sharding::Replicated);
    let (b, tok) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, id_tok) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, weights) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, tok_slots) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, x_tidx) = b.persistent(BlockLayout::f32(), v_ec, Sharding::Replicated);
    let (b, r_tidx) = b.persistent(BlockLayout::f32(), v_ec, Sharding::Replicated);
    let (b, t_msk) = b.persistent(BlockLayout::f32(), v_ec, Sharding::Replicated);
    Ok((
        b,
        MoeBufs {
            off,
            tok,
            id_tok,
            weights,
            tok_slots,
            x_tidx,
            r_tidx,
            t_msk,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn alloc_moe(
    b: PlanBuilder,
    seq: u32,
    d_model: u32,
    ffn: u32,
    experts: u32,
    top_k: u32,
    opt: OptSpec,
    kacz: KaczFlag,
    with_bufs: bool,
) -> Result<(PlanBuilder, MoeSlots), String> {
    alloc_moef(
        b, seq, d_model, ffn, experts, top_k, opt, kacz, with_bufs, 2.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn alloc_moef(
    b: PlanBuilder,
    seq: u32,
    d_model: u32,
    ffn: u32,
    experts: u32,
    top_k: u32,
    opt: OptSpec,
    kacz: KaczFlag,
    with_bufs: bool,
    capacity: f32,
) -> Result<(PlanBuilder, MoeSlots), String> {
    let e = experts.max(1);
    let k = top_k.max(1).min(e);
    let r = seq.saturating_mul(k);
    let cap = expert_capf(r, e, capacity);
    let ec = e.saturating_mul(cap);

    let (b, bufs) = if with_bufs {
        let (nb, mb) = alloc_mbuf(b, e, r, ec)?;
        (nb, Some(mb))
    } else {
        (b, None)
    };
    let exp_mode = GroupSpec::resolve_expert(opt.mode, opt.expert_opt)?;
    let (with_kacz, kacz_vel) = kacz.as_flags();
    let matrices = if with_kacz
        || matches!(
            exp_mode,
            OptMode::Polar
                | OptMode::EquilPolar
                | OptMode::EquilDiag
                | OptMode::SpikedPolar
                | OptMode::SecantSpiked
                | OptMode::HadamardPolar
                | OptMode::BlockPolar
        ) {
        e
    } else {
        1
    };
    let exp_opt = opt.with_mode(exp_mode);
    let moe_mnd = matches!(exp_mode, OptMode::EquilDiag | OptMode::EquilPolar);
    let (b, w_gu) = alloc_mat(
        b,
        matrices,
        e.checked_mul(d_model).ok_or("expert stack size overflow")?,
        ffn.saturating_mul(2),
        exp_opt,
        super::super::update::MatFlags {
            residual: false,
            mnd: moe_mnd,
            kacz: with_kacz,
            kacz_vel,
        },
    )?;
    let (b, w_dn) = alloc_mat(
        b,
        matrices,
        e.checked_mul(ffn).ok_or("expert stack size overflow")?,
        d_model,
        exp_opt,
        super::super::update::MatFlags {
            residual: true,
            mnd: moe_mnd,
            kacz: with_kacz,
            kacz_vel,
        },
    )?;

    Ok((
        b,
        MoeSlots {
            experts: e,
            top_k: k,
            ffn,
            cap,
            bufs,
            w_gu,
            w_dn,
        },
    ))
}

fn alloc_scan(
    b: PlanBuilder,
    e: u32,
    blk_b: u32,
    blk_c: u32,
) -> Result<(PlanBuilder, ScanBufs), String> {
    let v_oec = make_view(
        &[u64::from(e), u64::from(blk_c), u64::from(blk_b)],
        "rt_oec",
    )?;
    let v_zeb = make_view(&[u64::from(e), u64::from(blk_b)], "rt_zeb")?;
    let v_obe = make_view(&[1, u64::from(blk_b), u64::from(e)], "rt_obe")?;
    let v_ze = make_view(&[1, u64::from(e)], "rt_ze")?;

    let (b, ones_ec) = b.persistent(BlockLayout::f32(), v_oec, Sharding::Replicated);
    let (b, zero_eb) = b.persistent(BlockLayout::f32(), v_zeb, Sharding::Replicated);
    let (b, ones_be) = b.persistent(BlockLayout::f32(), v_obe, Sharding::Replicated);
    let (b, zero_e) = b.persistent(BlockLayout::f32(), v_ze, Sharding::Replicated);
    Ok((
        b,
        ScanBufs {
            ones_ec,
            zero_eb,
            ones_be,
            zero_e,
        },
    ))
}

fn alloc_idx(b: PlanBuilder, cb: u32, t: u32, r: u32) -> Result<(PlanBuilder, IdxBufs), String> {
    let v_cb = make_view(&[u64::from(cb)], "rt_cb")?;
    let v_t = make_view(&[u64::from(t)], "rt_t")?;
    let v_r = make_view(&[u64::from(r)], "rt_r")?;

    let (b, cb_t) = b.persistent(BlockLayout::f32(), v_cb, Sharding::Replicated);
    let (b, cb_v) = b.persistent(BlockLayout::f32(), v_cb, Sharding::Replicated);
    let (b, tok_b) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, tok_c) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, rt_t) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    Ok((
        b,
        IdxBufs {
            cb_t,
            cb_v,
            tok_b,
            tok_c,
            rt_t,
        },
    ))
}

pub fn alloc_rtbl(
    b: PlanBuilder,
    t: u32,
    e: u32,
    top_k: u32,
) -> Result<(PlanBuilder, RouteTbl), String> {
    alloc_rtblf(b, t, e, top_k, 1.5)
}

pub fn alloc_rtblf(
    b: PlanBuilder,
    t: u32,
    e: u32,
    top_k: u32,
    capacity: f32,
) -> Result<(PlanBuilder, RouteTbl), String> {
    let blk_c = (Real::sqrt(f64::from(t.max(1))) as u32).max(1);
    let blk_b = t.div_ceil(blk_c).max(1);
    let cap = if e == 1 {
        t
    } else {
        expert_capf(t.saturating_mul(top_k), e, capacity)
            .max(top_k)
            .min(t)
    };
    let _ = e.checked_mul(cap).ok_or("route ec overflow")?;
    let cb = blk_c.checked_mul(blk_b).ok_or("route cb overflow")?;
    let r = t.checked_mul(top_k).ok_or("route r overflow")?;

    let (b, sc) = alloc_scan(b, e, blk_b, blk_c)?;
    let (b, ix) = alloc_idx(b, cb, t, r)?;
    Ok((
        b,
        RouteTbl {
            blk_b,
            blk_c,
            cap,
            ones_ec: sc.ones_ec,
            zero_eb: sc.zero_eb,
            ones_be: sc.ones_be,
            zero_e: sc.zero_e,
            cb_t: ix.cb_t,
            cb_v: ix.cb_v,
            tok_b: ix.tok_b,
            tok_c: ix.tok_c,
            rt_t: ix.rt_t,
        },
    ))
}

pub fn alloc_shared(
    b: PlanBuilder,
    d: u32,
    ffn: u32,
    opt: OptSpec,
    kacz: KaczFlag,
) -> Result<(PlanBuilder, SharedSlots), String> {
    let (b, w_sgu) = alloc_dense(b, 1, d, ffn.saturating_mul(2), false, opt, kacz)?;
    let (b, w_sdn) = alloc_dense(b, 1, ffn, d, true, opt, kacz)?;
    Ok((b, SharedSlots { w_sgu, w_sdn }))
}
