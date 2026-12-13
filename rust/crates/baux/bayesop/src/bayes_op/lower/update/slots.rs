use super::super::emit::{CastCache, LowerCtx, SpecBag, low_gemm, make_view};
use super::super::opt_ops::{axpby_bf, axpby_pol};
use super::super::opt_sub::{emit_afrob, emit_frob};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, ValId};
use baux_ir::uop::{DType, TileSchedule};
use baux_semantics::arena::{BlockLayout, ViewSpec};
use baux_semantics::muon::{MEQ_FLOOR, MUON_NS, POLAR};

#[derive(Clone, Copy)]
struct PolarDims {
    batch: u32,
    m: u32,
    n: u32,
    rows: u32,
    g_dim: u32,
    gram_rows: u32,
    tall: bool,
    v_x: ViewSpec,
    v_g: ViewSpec,
    low_dt: Option<DType>,
}

// Only X Xᵀ and (X Xᵀ)² are symmetric. Restore the caller's schedule
// before lowering any other product (in particular B X).
fn gram_product(
    mut ctx: LowerCtx,
    d: PolarDims,
    x: ValId,
    trans_b: bool,
) -> Result<(LowerCtx, ValId), String> {
    let sched = ctx.sched;
    if d.batch > 1
        && d.m == 512
        && d.n == 512
        && d.low_dt == Some(DType::Bf16)
        && sched.use_tensorops
        && !sched.relax_fp
    {
        ctx.sched = sched.with_hint(baux_ir::OpHint::Symmetric);
    }
    let k = if trans_b { d.n } else { d.g_dim };
    let (mut ctx, out) = ctx.gemm_bf(false, trans_b, d.batch, d.g_dim, d.g_dim, k, x, x, d.v_g)?;
    ctx.sched = sched;
    Ok((ctx, out))
}

fn polar_gram(ctx: LowerCtx, d: PolarDims, x: ValId) -> Result<(LowerCtx, ValId), String> {
    if d.low_dt.is_some() {
        if d.tall {
            ctx.gemm_bf(true, false, d.batch, d.n, d.n, d.m, x, x, d.v_g)
        } else {
            gram_product(ctx, d, x, true)
        }
    } else {
        let (ctx, a_mat) = ctx.scratch(BlockLayout::f32(), d.v_g);
        let ctx = if d.tall {
            ctx.gemm(true, false, 1.0, d.batch, d.n, d.n, d.m, x, x, a_mat)?
        } else {
            ctx.gemm(false, true, 1.0, d.batch, d.m, d.m, d.n, x, x, a_mat)?
        };
        Ok((ctx, a_mat))
    }
}

fn polar_single(
    ctx: LowerCtx,
    d: PolarDims,
    x: ValId,
    a_mat: ValId,
    c: [f32; 3],
    last: bool,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, a2_mat) = ctx.scratch(BlockLayout::f32(), d.v_g);
    let ctx = ctx.gemm(
        false, false, 1.0, 1, d.g_dim, d.g_dim, d.g_dim, a_mat, a_mat, a2_mat,
    )?;
    let (ctx, b_mat) = if let Some(dt) = d.low_dt {
        let (mut ctx, bm) = ctx.scratch(BlockLayout::f16(), d.v_g);
        ctx = ctx.run(
            axpby_pol(dt),
            vec![("m", d.g_dim), ("n", d.g_dim)],
            vec![c[1], c[2], c[0]],
            vec![a_mat, a2_mat],
            vec![bm],
        );
        ctx.casts.insert((bm, dt, false), bm);
        (ctx, bm)
    } else {
        let (ctx, bm) = ctx.scratch(BlockLayout::f32(), d.v_g);
        let ctx = ctx.run(
            ops::axpby(),
            vec![("m", d.g_dim), ("n", d.g_dim)],
            vec![c[1], c[2], c[0]],
            vec![a_mat, a2_mat],
            vec![bm],
        );
        (ctx, bm)
    };
    if last || d.low_dt.is_none() {
        let (ctx, x_nxt) = ctx.scratch(BlockLayout::f32(), d.v_x);
        let ctx = if d.tall {
            ctx.gemm(false, false, 1.0, 1, d.m, d.n, d.n, x, b_mat, x_nxt)?
        } else {
            ctx.gemm(false, false, 1.0, 1, d.m, d.n, d.m, b_mat, x, x_nxt)?
        };
        Ok((ctx, x_nxt))
    } else if d.tall {
        ctx.gemm_bf(false, false, 1, d.m, d.n, d.n, x, b_mat, d.v_x)
    } else {
        ctx.gemm_bf(false, false, 1, d.m, d.n, d.m, b_mat, x, d.v_x)
    }
}

fn polar_bf16(
    ctx: LowerCtx,
    d: PolarDims,
    dt: DType,
    x: ValId,
    a_mat: ValId,
    c: [f32; 3],
    last: bool,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, a2_mat) = gram_product(ctx, d, a_mat, false)?;
    let (mut ctx, b_mat) = ctx.scratch(BlockLayout::f16(), d.v_g);
    ctx = ctx.run(
        axpby_bf(dt, true),
        vec![("m", d.gram_rows), ("n", d.g_dim)],
        vec![c[1], c[2], 0.0],
        vec![a_mat, a2_mat],
        vec![b_mat],
    );
    ctx.casts.insert((b_mat, dt, false), b_mat);
    let (ctx, bx) = if d.tall {
        ctx.gemm_bf(false, false, d.batch, d.m, d.n, d.n, x, b_mat, d.v_x)?
    } else {
        ctx.gemm_bf(false, false, d.batch, d.m, d.n, d.m, b_mat, x, d.v_x)?
    };
    let x_low = ctx.casts.get(&(x, dt, false)).copied().unwrap_or(x);
    if last {
        let (ctx, x_nxt) = ctx.scratch(BlockLayout::f32(), d.v_x);
        let ctx = ctx.run(
            axpby_bf(dt, false),
            vec![("m", d.rows), ("n", d.n)],
            vec![c[0], 1.0, 0.0],
            vec![x_low, bx],
            vec![x_nxt],
        );
        Ok((ctx, x_nxt))
    } else {
        let (mut ctx, x_nxt) = ctx.scratch(BlockLayout::f16(), d.v_x);
        ctx = ctx.run(
            axpby_bf(dt, true),
            vec![("m", d.rows), ("n", d.n)],
            vec![c[0], 1.0, 0.0],
            vec![x_low, bx],
            vec![x_nxt],
        );
        ctx.casts.insert((x_nxt, dt, false), x_nxt);
        Ok((ctx, x_nxt))
    }
}

fn polar_f32(
    ctx: LowerCtx,
    d: PolarDims,
    x: ValId,
    a_mat: ValId,
    c: [f32; 3],
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, a2_mat) = ctx.scratch(BlockLayout::f32(), d.v_g);
    let (ctx, b_mat) = ctx.scratch(BlockLayout::f32(), d.v_g);
    let (ctx, bx) = ctx.scratch(BlockLayout::f32(), d.v_x);
    let (ctx, x_nxt) = ctx.scratch(BlockLayout::f32(), d.v_x);
    let ctx = ctx
        .gemm(
            false, false, 1.0, d.batch, d.g_dim, d.g_dim, d.g_dim, a_mat, a_mat, a2_mat,
        )?
        .run(
            ops::axpby(),
            vec![("m", d.gram_rows), ("n", d.g_dim)],
            vec![c[1], c[2], 0.0],
            vec![a_mat, a2_mat],
            vec![b_mat],
        );
    let ctx = if d.tall {
        ctx.gemm(false, false, 1.0, d.batch, d.m, d.n, d.n, x, b_mat, bx)?
    } else {
        ctx.gemm(false, false, 1.0, d.batch, d.m, d.n, d.m, b_mat, x, bx)?
    };
    let ctx = ctx.run(
        ops::axpby(),
        vec![("m", d.rows), ("n", d.n)],
        vec![c[0], 1.0, 0.0],
        vec![x, bx],
        vec![x_nxt],
    );
    Ok((ctx, x_nxt))
}

/// Batched rectangular Polar Express / Newton--Schulz orthogonalization over
/// `batch` independent `[m, n]` matrices. Uses the 5-step minimax [`POLAR`]
/// composition when `steps == POLAR.len()`, and stationary [`MUON_NS`] when
/// `steps < POLAR.len()` across both single-matrix and batched expert stacks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_polar(
    b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    sched: TileSchedule,
    gemm_dt: Option<DType>,
    batch: u32,
    m: u32,
    n: u32,
    src: ValId,
    steps: u32,
    ada_c: Option<(ValId, ValId)>,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let (b, bag, mut x) = if let Some((ac, ssq)) = ada_c {
        emit_afrob(b, bag, batch, m, n, MEQ_FLOOR, src, ac, Some(ssq))?
    } else {
        emit_frob(b, bag, batch, m, n, MEQ_FLOOR, src)?
    };
    let rows = batch.checked_mul(m).ok_or("polar row count overflow")?;
    let tall = m > n;
    let g_dim = if tall { n } else { m };
    let gram_rows = batch.checked_mul(g_dim).ok_or("polar Gram size overflow")?;
    let d = PolarDims {
        batch,
        m,
        n,
        rows,
        g_dim,
        gram_rows,
        tall,
        v_x: make_view(&[u64::from(rows), u64::from(n)], "pl_x")?,
        v_g: make_view(&[u64::from(gram_rows), u64::from(g_dim)], "pl_g")?,
        low_dt: low_gemm(gemm_dt, g_dim, g_dim, g_dim, 1.0)
            .filter(|_| low_gemm(gemm_dt, m, n, g_dim, 1.0).is_some()),
    };
    let n_steps = (steps as usize).clamp(1, POLAR.len());
    let polys: Vec<_> = if n_steps == POLAR.len() {
        POLAR.to_vec()
    } else {
        vec![MUON_NS; n_steps]
    };
    let mut ctx = LowerCtx::new(b, bag, core::mem::take(casts), sched, gemm_dt);
    for (pidx, poly) in polys.into_iter().enumerate() {
        let last = pidx + 1 == n_steps;
        let c = [poly.a, poly.b, poly.c];
        let (nc, a_mat) = polar_gram(ctx, d, x)?;
        (ctx, x) = if d.batch == 1 {
            polar_single(nc, d, x, a_mat, c, last)?
        } else if let Some(dt) = d.low_dt {
            polar_bf16(nc, d, dt, x, a_mat, c, last)?
        } else {
            polar_f32(nc, d, x, a_mat, c)?
        };
    }
    let (nb, nbag, next_casts) = ctx.into_parts();
    *casts = next_casts;
    Ok((nb, nbag, x))
}
