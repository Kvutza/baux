//! Unified compile-time static AD bridge over [`emit::LowerCtx`] built on
//! [`::synth::synth::AdGraph`] and [`super::pull`].
//!
//! Shared across `bodense`, `bomhc` (`mHC4`), and `bostream` so forward
//! definitions, residual accumulation, mixed-precision casts, and pluggable
//! `Backprop` / `Kacz` / `Natural` linear and nonlinear pullbacks live in one
//! single source of truth with zero runtime tape and structurally impossible
//! `W^T` leaks under `Kacz` / `Nat`.

use super::{blocks, emit, kacz as kacz_m};
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use semantics::arena::BlockLayout;

pub use super::pull::{LinArgs, LinMode, emit_linpull, emit_normpull};
pub use ::synth::synth::{AdGraph, AdOps, AdSlot, AdVar, CreditKind, PullFn};

/// Typed two-way elementwise addition kernel for `F32` / `Bf16` / `F16`.
#[must_use]
pub fn add_dt(dt: DType) -> KernelSpec {
    if dt == DType::F32 {
        return ops::axpby();
    }
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let name = match dt {
        DType::Bf16 => "ad_addbf",
        DType::F16 => "ad_addh16",
        _ => "ad_addf32",
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("a", dt, Shape::Mat(m, n), Access::Read),
            buf("b", dt, Shape::Mat(m, n), Access::Read),
            buf("dst", dt, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, Expr::add(Expr::mat(0), Expr::mat(1)))],
        },
    }
}

/// Typed three-way elementwise addition kernel (`a + b + c`) preserving single
/// launch count for 3-way fan-in (e.g. MoE `dx_sh + dx_rt + dx_rtr`).
#[must_use]
pub fn add_tridt(dt: DType) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let name = match dt {
        DType::Bf16 => "add_tribf",
        DType::F16 => "add_trih16",
        _ => "add_tri",
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("a", dt, Shape::Mat(m, n), Access::Read),
            buf("b", dt, Shape::Mat(m, n), Access::Read),
            buf("c", dt, Shape::Mat(m, n), Access::Read),
            buf("dst", dt, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(
                3,
                Expr::add(Expr::add(Expr::mat(0), Expr::mat(1)), Expr::mat(2)),
            )],
        },
    }
}

/// Typed elementwise precision cast kernel for mixed-precision boundaries.
#[must_use]
pub fn cast_dt(from: DType, to: DType) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let name = match (from, to) {
        (DType::F32, DType::Bf16) => "cast_f32bf",
        (DType::Bf16, DType::F32) => "cast_bff32",
        (DType::F32, DType::F16) => "cast_f32h16",
        (DType::F16, DType::F32) => "cast_h16f32",
        (DType::Bf16, DType::F16) => "cast_bfh16",
        (DType::F16, DType::Bf16) => "cast_h16bf",
        _ => "cast_copy",
    };
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", from, Shape::Mat(m, n), Access::Read),
            buf("dst", to, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, Expr::mat(0))],
        },
    }
}

/// [`AdOps`] implementation over [`emit::LowerCtx`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PlanOps;

impl AdOps<emit::LowerCtx> for PlanOps {
    type Val = ValId;

    fn add(
        &self,
        ctx: emit::LowerCtx,
        a: ValId,
        b: ValId,
        shape: [u32; 2],
        dtype: DType,
    ) -> Result<(emit::LowerCtx, ValId), String> {
        let [m, n] = shape;
        let view = emit::make_view(&[u64::from(m), u64::from(n)], "ad_add")?;
        if dtype == DType::F32 {
            let (ctx, out) = ctx.scratch(BlockLayout::f32(), view);
            let ctx = ctx.run(
                ops::axpby(),
                vec![("m", m), ("n", n)],
                vec![1.0, 1.0, 0.0],
                vec![a, b],
                vec![out],
            );
            Ok((ctx, out))
        } else {
            let (ctx, out) = ctx.scratch_bf(Some(dtype), view);
            let ctx = ctx.run(
                add_dt(dtype),
                vec![("m", m), ("n", n)],
                vec![],
                vec![a, b],
                vec![out],
            );
            Ok((ctx, out))
        }
    }

    fn add_tri(
        &self,
        ctx: emit::LowerCtx,
        a: ValId,
        b: ValId,
        c: ValId,
        shape: [u32; 2],
        dtype: DType,
    ) -> Result<(emit::LowerCtx, ValId), String> {
        let [m, n] = shape;
        let view = emit::make_view(&[u64::from(m), u64::from(n)], "ad_tri")?;
        let (ctx, out) = if dtype == DType::F32 {
            ctx.scratch(BlockLayout::f32(), view)
        } else {
            ctx.scratch_bf(Some(dtype), view)
        };
        let ctx = ctx.run(
            add_tridt(dtype),
            vec![("m", m), ("n", n)],
            vec![],
            vec![a, b, c],
            vec![out],
        );
        Ok((ctx, out))
    }

    fn cast(
        &self,
        ctx: emit::LowerCtx,
        a: ValId,
        shape: [u32; 2],
        from: DType,
        to: DType,
    ) -> Result<(emit::LowerCtx, ValId), String> {
        if from == to {
            return Ok((ctx, a));
        }
        let [m, n] = shape;
        let view = emit::make_view(&[u64::from(m), u64::from(n)], "ad_cast")?;
        let (ctx, out) = if to == DType::F32 {
            ctx.scratch(BlockLayout::f32(), view)
        } else {
            ctx.scratch_bf(Some(to), view)
        };
        let ctx = ctx.run(
            cast_dt(from, to),
            vec![("m", m), ("n", n)],
            vec![],
            vec![a],
            vec![out],
        );
        Ok((ctx, out))
    }
}

/// Registers an RMSNorm forward+pullback custom primitive on [`AdGraph`].
#[allow(clippy::too_many_arguments)]
pub fn ad_rmsnorm<P: 'static>(
    ad: &mut AdGraph<emit::LowerCtx, ValId, P>,
    ctx: emit::LowerCtx,
    x: AdVar,
    w: AdVar,
    t: u32,
    d: u32,
    eps: f32,
    pull: kacz_m::PullMode,
    c_lam: f32,
) -> Result<(emit::LowerCtx, AdVar, AdVar), String> {
    let x_v = ad.val(x);
    let w_v = ad.val(w);
    let (ctx, ss) = ctx.scratch_vec(t, "seq")?;
    let (ctx, x_norm) = ctx.scratch_mat(t, d, "td")?;
    let ctx = ctx.run(
        blocks::rms_spec(DType::F32, "rms_norm"),
        vec![("m", t), ("n", d)],
        vec![1.0 / (d as f32), eps],
        vec![x_v, w_v],
        vec![ss, x_norm],
    );
    let outs = ad.custom(
        "rms_norm",
        vec![x, w],
        vec![(ss, [t, 1], DType::F32), (x_norm, [t, d], DType::F32)],
        Box::new(move |c, _p, cts| {
            let Some(dy) = cts[1] else {
                return Ok((c, vec![None, None]));
            };
            let (c, dx, dw) = if matches!(pull, kacz_m::PullMode::Eki) {
                emit_normpull(c, pull, t, d, eps, c_lam, x_v, w_v, ss, x_norm, dy, None)?
            } else {
                let inv_d = 1.0 / (d as f32);
                let (c, ndot) = c.scratch_vec(t, "ad_seq")?;
                let (c, dm) = c.scratch_mat(t, d, "ad_td")?;
                let (c, ngw) = c.scratch_vec(d, "ad_ngw")?;
                let c = c
                    .run(
                        blocks::rmstan_spec("rms_tangent"),
                        vec![("m", t), ("n", d)],
                        vec![inv_d, eps],
                        vec![x_v, w_v, dy, ss],
                        vec![ndot, dm],
                    )
                    .run(
                        crate::lower::opt_ops::norm_grad(),
                        vec![("d", d), ("t", t)],
                        vec![inv_d, eps],
                        vec![x_v, dy, ss],
                        vec![ngw],
                    );
                (c, dm, ngw)
            };
            Ok((c, vec![Some(dx), Some(dw)]))
        }),
    );
    Ok((ctx, outs[0], outs[1]))
}
