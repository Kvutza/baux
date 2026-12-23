//! Forward-only lag-window Woodbury Stein-EKI attention pullback under
//! [`crate::lower::PullMode::Eki`] (`0` `sparse_bwd`, `0` `W^T`).
//!
//! All other `mHC-4` layer pullbacks (`shared`, `routed`, `router`, `qkv`,
//! `out`, `mhc_site`, `final_norm`, and `readout`) now execute through the
//! single unified static AD engine (`bwd.rs` + `pull::emit_linpull`).

use super::bwd::MhcPolicy;
use crate::lower::{emit, nat as nat_m};
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf};
use alloc::string::String;
use alloc::vec;
use semantics::arena::BlockLayout;

pub(super) type NatParam = (nat_m::NatSlots, f32, u32);

fn nat_lag(lag: u32, in_dt: DType) -> KernelSpec {
    let (t, d) = (Dim::Sym("t"), Dim::Sym("d"));
    let max_row = Expr::sub(Expr::dim(t), Expr::ConstU32(1));
    let valid = Expr::sub(
        Expr::sub(Expr::dim(t), Expr::c((lag as f32) + 0.5)),
        Expr::Row,
    );
    let src_row = Expr::sel(
        valid.clone(),
        Expr::add(Expr::Row, Expr::ConstU32(lag)),
        max_row,
    );
    let val = Expr::load(0, Expr::fma(src_row, Expr::dim(d), Expr::Col));
    let name = match (lag, in_dt) {
        (1, DType::Bf16) => "mn_l1bf",
        (1, DType::F16) => "mn_l1h16",
        (1, _) => "mn_l1f32",
        (2, DType::Bf16) => "mn_l2bf",
        (2, DType::F16) => "mn_l2h16",
        (2, _) => "mn_l2f32",
        (_, DType::Bf16) => "mn_l4bf",
        (_, DType::F16) => "mn_l4h16",
        (_, _) => "mn_l4f32",
    };
    KernelSpec {
        name,
        dims: vec!["t", "d"],
        bufs: vec![
            buf("src", in_dt, Shape::Mat(t, d), Access::Read),
            buf("dst", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(1, Expr::sel(valid, val, Expr::c(0.0)))],
        },
    }
}

/// Forward-only lag-window natural pullback for `y_qkv -> x_attn`.
pub(super) fn attn_lagpull(
    ctx: emit::LowerCtx,
    p: &MhcPolicy,
    y_qkv: ValId,
    x_attn: ValId,
    d_attn: ValId,
    nt: NatParam,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = p.dm;
    let v_qc = emit::make_view(&[u64::from(dm.t), u64::from(dm.qc)], "mn_qc")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mn_td")?;
    let (mut ctx, mut dqkv) = nat_m::emit_op(
        ctx,
        nt,
        [1, dm.t, dm.qc, dm.d],
        [y_qkv, x_attn, d_attn],
        [None, p.dt.a_bf, None],
        v_qc,
    )?;
    let x_dt = p.dt.a_bf.unwrap_or(DType::F32);
    for lag in [1u32, 2, 4] {
        if lag >= dm.t {
            break;
        }
        let (nc, [y_lag, dy_lag]) = ctx.scratch_n(BlockLayout::f32(), [v_td, v_td]);
        let nc = nc
            .run(
                nat_lag(lag, x_dt),
                vec![("t", dm.t), ("d", dm.d)],
                vec![],
                vec![x_attn],
                vec![y_lag],
            )
            .run(
                nat_lag(lag, DType::F32),
                vec![("t", dm.t), ("d", dm.d)],
                vec![],
                vec![d_attn],
                vec![dy_lag],
            );
        let (nc, part) = nat_m::emit_op(
            nc,
            nt,
            [1, dm.t, dm.qc, dm.d],
            [y_qkv, y_lag, dy_lag],
            [None, None, None],
            v_qc,
        )?;
        let (nc, sum) = nc.scratch(BlockLayout::f32(), v_qc);
        ctx = nc.run(
            ops::axpby(),
            vec![("m", dm.t), ("n", dm.qc)],
            vec![1.0, 1.0, 0.0],
            vec![dqkv, part],
            vec![sum],
        );
        dqkv = sum;
    }
    Ok((ctx, dqkv))
}
