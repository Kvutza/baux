//! Unified type-safe linear and norm pullback transport (`Backprop`, `Kacz`,
//! `Natural`) shared across `bolow` (`mhc_site`), `bodense`, `bomhc`, and
//! `bostream`.
//!
//! Under [`LinMode::Kacz`] and [`LinMode::Nat`], the weight matrix `w` is not
//! representable in the enum variant, making accidental `W^T` GEMM leaks
//! structurally impossible by construction.

use super::{emit, kacz as kacz_m, nat as nat_m, nat_chan, opt_ops, update};
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop::DType;
use alloc::string::String;
use alloc::vec;
use semantics::arena::{BlockLayout, ViewSpec};

/// Type-safe linear input-transport policy.
#[derive(Clone, Copy)]
pub enum LinMode<'a> {
    /// Exact reverse-mode transport: `dX = dY @ W^T` (`trans_w = true`) or
    /// `dX = dY @ W` (`trans_w = false`, e.g., tied embedding readout).
    Backprop { w: ValId, trans_w: bool },
    /// weight-transport-free Dual Block Kaczmarz transport via linear
    /// `KaczSlot`.
    Kacz {
        slot: update::KaczSlot,
        spec: kacz_m::KaczSpec,
        ctrl: ValId,
        gscale: ValId,
        ridx: &'a [ValId],
    },
    /// weight-transport-free and derivative-free Woodbury Stein-EKI natural
    /// transport.
    Nat {
        slots: nat_m::NatSlots,
        c_lam: f32,
        spd_steps: u32,
    },
}

/// Operands and storage metadata for [`emit_linpull`].
#[derive(Clone, Copy)]
pub struct LinArgs {
    pub batch: u32,
    pub seq: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub x_act: ValId,
    pub y_act: ValId,
    pub dy: ValId,
    pub x_dt: Option<DType>,
    pub y_dt: Option<DType>,
    pub out_dt: Option<DType>,
    pub out_view: ViewSpec,
}

/// Unified pure-functional linear input-cotangent emitter across `Backprop`,
/// `Kacz`, and `Natural` for single-matrix (`batch = 1`) and batched MoE
/// (`batch = E`) layers.
pub fn emit_linpull(
    ctx: emit::LowerCtx,
    mode: LinMode<'_>,
    args: LinArgs,
) -> Result<(emit::LowerCtx, ValId, Option<update::KaczSlot>), String> {
    let batch = args.batch.max(1);
    match mode {
        LinMode::Backprop { w, trans_w } => {
            if args.out_dt.is_some() {
                let (ctx, dx) = ctx.gemm_bfdt(
                    args.out_dt,
                    false,
                    trans_w,
                    batch,
                    args.seq,
                    args.in_dim,
                    args.out_dim,
                    args.dy,
                    w,
                    args.out_view,
                )?;
                Ok((ctx, dx, None))
            } else {
                let (ctx, dx) = ctx.scratch(BlockLayout::f32(), args.out_view);
                let ctx = ctx.gemm(
                    false,
                    trans_w,
                    1.0,
                    batch,
                    args.seq,
                    args.in_dim,
                    args.out_dim,
                    args.dy,
                    w,
                    dx,
                )?;
                Ok((ctx, dx, None))
            }
        }
        LinMode::Kacz {
            slot,
            spec,
            ctrl,
            gscale,
            ridx,
        } => {
            let (sched, dt) = (ctx.sched, ctx.gemm_dt);
            let (b, bag, mut casts) = ctx.into_parts();
            let (b, bag, dx, nxt) = kacz_m::emit_kacz(
                b,
                bag,
                &mut casts,
                sched,
                dt,
                kacz_m::KaczArgs {
                    batch,
                    seq: args.seq,
                    in_dim: args.in_dim,
                    out_dim: args.out_dim,
                    spec,
                    x_act: args.x_act,
                    y_act: args.y_act,
                    dy: args.dy,
                    x_dt: args.x_dt,
                    y_dt: args.y_dt,
                    out_dt: args.out_dt,
                    slot,
                    ctrl,
                    gscale,
                },
                ridx,
            )?;
            Ok((emit::LowerCtx::new(b, bag, casts, sched, dt), dx, Some(nxt)))
        }
        LinMode::Nat {
            slots,
            c_lam,
            spd_steps,
        } => {
            let (ctx, dx) = nat_m::emit_op(
                ctx,
                (slots, c_lam, spd_steps),
                [batch, args.seq, args.in_dim, args.out_dim],
                [args.x_act, args.y_act, args.dy],
                [args.x_dt, args.y_dt, args.out_dt],
                args.out_view,
            )?;
            Ok((ctx, dx, None))
        }
    }
}

/// Emits unified RMSNorm backward (`rms_tangent + norm_grad` under
/// `Backprop`/`Kacz`, or `nat_chan::emit_chan` + `norm_grad` under `Nat`).
#[allow(clippy::too_many_arguments)]
pub fn emit_normpull(
    ctx: emit::LowerCtx,
    pull: kacz_m::PullMode,
    t: u32,
    d: u32,
    eps: f32,
    c_lam: f32,
    x_in: ValId,
    w: ValId,
    ss: ValId,
    x_norm: ValId,
    dx_in: ValId,
    dx_dt: Option<DType>,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let inv_d = 1.0 / (d as f32);
    let (ctx, ngw) = ctx.scratch_vec(d, "ad_ngw")?;
    if matches!(pull, kacz_m::PullMode::Eki) {
        let v_td = emit::make_view(&[u64::from(t), u64::from(d)], "ad_td")?;
        let (ctx, dm) = nat_chan::emit_chan(
            ctx,
            nat_chan::ChanArgs {
                batch: 1,
                seq: t,
                width: d,
                c_lam,
                x_act: x_in,
                y_act: x_norm,
                dy: dx_in,
                b_idx: None,
                x_dt: None,
                y_dt: dx_dt,
                dy_dt: None,
                out_dt: None,
            },
            v_td,
        )?;
        let ctx = ctx.run(
            opt_ops::norm_grad(),
            vec![("d", d), ("t", t)],
            vec![inv_d, eps],
            vec![x_in, dx_in, ss],
            vec![ngw],
        );
        return Ok((ctx, dm, ngw));
    }
    let (ctx, ndot) = ctx.scratch_vec(t, "ad_seq")?;
    let (ctx, dm) = ctx.scratch_mat(t, d, "ad_td")?;
    let ctx = ctx
        .run(
            ops::rms_tangent(),
            vec![("m", t), ("n", d)],
            vec![inv_d, eps],
            vec![x_in, w, dx_in, ss],
            vec![ndot, dm],
        )
        .run(
            opt_ops::norm_grad(),
            vec![("d", d), ("t", t)],
            vec![inv_d, eps],
            vec![x_in, dx_in, ss],
            vec![ngw],
        );
    Ok((ctx, dm, ngw))
}
