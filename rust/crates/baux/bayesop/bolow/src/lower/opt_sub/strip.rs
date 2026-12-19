use super::super::emit::{self, CastCache, LowerCtx};
use super::ctx::rmt_spd;
use super::faml::emit_frob;
use ::executor::target::{State, Target};
use ::ops::ops;
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use ::uop::uop::{DType, TileSchedule};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::muon::MEQ_FLOOR;
use semantics::real::Real;

/// Read-only static Hadamard tables for stateless `O(m n polylog D)`
/// [`OptMode::HadamardPolar`] (`StripPolar.lean`). Zero mutated optimizer
/// state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripSlots {
    pub batch: u32,
    pub strip: u32,
    pub p_one: u32,
    pub p_two: u32,
    pub big: u32,
    pub h_one: ValId,
    pub h_two: Option<ValId>,
    pub b_fwd: Option<ValId>,
    pub b_rev: Option<ValId>,
}

/// Factors `side = p_one * p_two * strip` with power-of-two `p_one, p_two <=
/// 32` and `strip <= 32`. Returns `None` when `side` has no valid split.
pub fn strip_split(side: u32, target: u32) -> Option<(u32, u32, u32)> {
    if side == 0 {
        return None;
    }
    if side <= 32 {
        return Some((side, 1, 1));
    }
    let want = target.clamp(4, 32);
    let mut p = 1u32;
    while side / p > 32 {
        if !side.is_multiple_of(p * 2) {
            return None;
        }
        p *= 2;
    }
    while side / p > want && side.is_multiple_of(p * 2) && side / (p * 2) >= want {
        p *= 2;
    }
    let strip = side / p;
    if strip == 0 || strip > 32 || p > 1024 {
        return None;
    }
    if p <= 32 {
        Some((strip, p, 1))
    } else {
        let bits = p.trailing_zeros();
        let b1 = bits / 2;
        let b2 = bits - b1;
        Some((strip, 1u32 << b1, 1u32 << b2))
    }
}

/// Builds a normalized symmetric orthogonal Walsh--Hadamard matrix `H_dim`
/// (`StripPolar.had_orth`, `kron_orth`) tiled `copies` times along rows.
fn had_mat(dim: u32, copies: u32) -> Vec<f32> {
    let d = dim.max(1) as usize;
    let scale = (1.0 / Real::sqrt(d as f64)) as f32;
    let mut one = vec![0.0f32; d * d];
    for i in 0..d {
        for j in 0..d {
            one[i * d + j] = if (i & j).count_ones().is_multiple_of(2) {
                scale
            } else {
                -scale
            };
        }
    }
    let mut out = Vec::with_capacity((copies as usize) * d * d);
    for _ in 0..copies {
        out.extend_from_slice(&one);
    }
    out
}

pub(super) fn alloc_bflip(
    b: PlanBuilder,
    tall: bool,
    batch: u32,
    side: u32,
    big: u32,
) -> Result<(PlanBuilder, Option<ValId>, Option<ValId>), String> {
    if !tall || batch <= 1 {
        return Ok((b, None, None));
    }
    let bf_len = batch
        .checked_mul(side)
        .ok_or("StripPolar b_fwd rows overflow")?;
    let br_len = batch
        .checked_mul(big)
        .ok_or("StripPolar b_rev rows overflow")?;
    let vbf = emit::make_view(&[u64::from(bf_len)], "sp_bf")?;
    let vbr = emit::make_view(&[u64::from(br_len)], "sp_br")?;
    let (b, bf) = b.persistent(BlockLayout::f32(), vbf, Sharding::Replicated);
    let (b, br) = b.persistent(BlockLayout::f32(), vbr, Sharding::Replicated);
    Ok((b, Some(bf), Some(br)))
}

/// Allocates read-only static Hadamard tables for [`OptMode::HadamardPolar`].
/// Returns `None` when the matrix shape falls back cleanly to `emit_polar`.
pub fn alloc_strip(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    target: u32,
) -> Result<(PlanBuilder, Option<StripSlots>), String> {
    let (tall, side, big) = (in_dim > out_dim, in_dim.min(out_dim), in_dim.max(out_dim));
    let Some((strip, p_one, p_two)) = strip_split(side, target) else {
        return Ok((b, None));
    };
    let h1_rows = batch
        .checked_mul(p_one)
        .ok_or("StripPolar h_one rows overflow")?;
    let vh1 = emit::make_view(&[u64::from(h1_rows), u64::from(p_one)], "sp_h1")?;
    let (b, h_one) = b.persistent(BlockLayout::f32(), vh1, Sharding::Replicated);
    let (b, h_two) = if p_two > 1 {
        let h2_rows = h1_rows
            .checked_mul(p_two)
            .ok_or("StripPolar h_two rows overflow")?;
        let vh2 = emit::make_view(&[u64::from(h2_rows), u64::from(p_two)], "sp_h2")?;
        let (b, h2) = b.persistent(BlockLayout::f32(), vh2, Sharding::Replicated);
        (b, Some(h2))
    } else {
        (b, None)
    };
    let (b, b_fwd, b_rev) = alloc_bflip(b, tall, batch, side, big)?;
    Ok((
        b,
        Some(StripSlots {
            batch,
            strip,
            p_one,
            p_two,
            big,
            h_one,
            h_two,
            b_fwd,
            b_rev,
        }),
    ))
}

/// Initializes read-only static Hadamard tables for [`OptMode::HadamardPolar`].
pub fn init_strip<T: Target>(st: &mut State<T>, sp: StripSlots) -> Result<(), T::Err> {
    st.write_f32(sp.h_one, &had_mat(sp.p_one, sp.batch))?;
    if let Some(h2) = sp.h_two {
        st.write_f32(h2, &had_mat(sp.p_two, sp.batch * sp.p_one))?;
    }
    if let Some(bf) = sp.b_fwd {
        let side = sp.p_one * sp.p_two * sp.strip;
        let idx: Vec<u32> = (0..sp.batch * side).map(|i| i / side).collect();
        st.write_u32(bf, &idx)?;
    }
    if let Some(br) = sp.b_rev {
        let idx: Vec<u32> = (0..sp.batch * sp.big).map(|i| i / sp.big).collect();
        st.write_u32(br, &idx)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct StripDims {
    batch: u32,
    big: u32,
    sb: u32,
    p1: u32,
    p2: u32,
    b_side: u32,
    b_big: u32,
    b_p: u32,
    bp_b: u32,
    tall: bool,
}

impl StripDims {
    fn new(m: u32, n: u32, sp: StripSlots) -> Result<Self, String> {
        let (batch, tall, side, big) = (sp.batch, m > n, m.min(n), m.max(n));
        let (sb, p1, p2) = (sp.strip, sp.p_one, sp.p_two);
        let p = p1 * p2;
        if p * sb != side {
            return Err(format!(
                "StripPolar dim mismatch: {p1} * {p2} * {sb} != {side}"
            ));
        }
        let b_p = batch.checked_mul(p).ok_or("StripPolar blocks overflow")?;
        Ok(Self {
            batch,
            big,
            sb,
            p1,
            p2,
            b_side: batch.checked_mul(side).ok_or("StripPolar rows overflow")?,
            b_big: batch.checked_mul(big).ok_or("StripPolar cols overflow")?,
            b_p,
            bp_b: b_p
                .checked_mul(sb)
                .ok_or("StripPolar strip rows overflow")?,
            tall,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn strip_flip(
    ctx: LowerCtx,
    batch: u32,
    src_m: u32,
    src_n: u32,
    b_out: u32,
    b_in: u32,
    bidx: Option<ValId>,
    src: ValId,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, tr) = ctx.scratch_mat(b_out, src_m, "sp_tr")?;
    if batch == 1 {
        return Ok((
            ctx.run(
                emit::mat_flip(),
                vec![("n", src_n), ("m", src_m)],
                vec![],
                vec![src],
                vec![tr],
            ),
            tr,
        ));
    }
    let idx = bidx.ok_or("StripPolar missing batched flip index")?;
    Ok((
        ctx.run(
            emit::mat_bflip(),
            vec![("bn", b_out), ("bm", b_in), ("m", src_m), ("n", src_n)],
            vec![],
            vec![src, idx],
            vec![tr],
        ),
        tr,
    ))
}

fn strip_mix(
    ctx: LowerCtx,
    d: StripDims,
    sp: StripSlots,
    inp: ValId,
    reverse: bool,
) -> Result<(LowerCtx, ValId), String> {
    if d.p1 <= 1 {
        return Ok((ctx, inp));
    }
    let (w1, w2) = (d.p2 * d.sb * d.big, d.sb * d.big);
    if !reverse {
        let (ctx, t1) = ctx.scratch_mat(d.b_side, d.big, "sp_m1")?;
        let ctx = ctx.gemm(
            false, false, 1.0, d.batch, d.p1, w1, d.p1, sp.h_one, inp, t1,
        )?;
        let Some(h2) = sp.h_two else {
            return Ok((ctx, t1));
        };
        let (ctx, t2) = ctx.scratch_mat(d.b_side, d.big, "sp_m2")?;
        let ctx = ctx.gemm(
            false,
            false,
            1.0,
            d.batch * d.p1,
            d.p2,
            w2,
            d.p2,
            h2,
            t1,
            t2,
        )?;
        Ok((ctx, t2))
    } else {
        let (ctx, mid) = if let Some(h2) = sp.h_two {
            let (ctx, t2) = ctx.scratch_mat(d.b_side, d.big, "sp_u2")?;
            let ctx = ctx.gemm(
                false,
                false,
                1.0,
                d.batch * d.p1,
                d.p2,
                w2,
                d.p2,
                h2,
                inp,
                t2,
            )?;
            (ctx, t2)
        } else {
            (ctx, inp)
        };
        let (ctx, t1) = ctx.scratch_mat(d.b_side, d.big, "sp_u1")?;
        let ctx = ctx.gemm(
            false, false, 1.0, d.batch, d.p1, w1, d.p1, sp.h_one, mid, t1,
        )?;
        Ok((ctx, t1))
    }
}

fn strip_core(ctx: LowerCtx, d: StripDims, mixed: ValId) -> Result<(LowerCtx, ValId), String> {
    let spd_sched = rmt_spd(ctx.sched, ctx.gemm_dt, d.sb);
    let (ctx, g_mat) = ctx.scratch_mat(d.bp_b, d.sb, "sp_grm")?;
    let (ctx, s_half) = ctx.scratch_mat(d.bp_b, d.sb, "sp_sh")?;
    let (ctx, s_inv) = ctx.scratch_mat(d.bp_b, d.sb, "sp_si")?;
    let (ctx, pol) = ctx.scratch_mat(d.b_side, d.big, "sp_pol")?;
    let ctx = ctx
        .gemm_f32(
            false, true, 1.0, d.b_p, d.sb, d.sb, d.big, mixed, mixed, g_mat,
        )?
        .run(
            ops::spd_tiny(spd_sched),
            vec![("batch", d.b_p), ("dim", d.sb), ("steps", 16)],
            vec![1.0e-6, 1.0e-6],
            vec![g_mat],
            vec![s_half, s_inv],
        )
        .gemm_f32(
            false, false, 1.0, d.b_p, d.sb, d.big, d.sb, s_half, mixed, pol,
        )?;
    Ok((ctx, pol))
}

/// Stateless factored Hadamard Strip-Polar (`StripPolar.lean`): per-matrix
/// Frobenius normalization, 1- or 2-stage Kronecker Walsh--Hadamard mix
/// `(H_p ⊗ I_b)` (`StripPolar.polar_left`), batched `b x b` exact strip polar
/// via `spd_tiny`, and symmetric unmix `(H_p^T ⊗ I_b)`. Scaling the output by
/// `aspect / sqrt(p)` enforces `||U||_op <= 1` unconditionally (`strip_ball`).
#[allow(clippy::too_many_arguments)]
pub fn strip_polar(
    b: PlanBuilder,
    bag: emit::SpecBag,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    sp: StripSlots,
    pre: ValId,
) -> Result<(PlanBuilder, emit::SpecBag, ValId), String> {
    let d = StripDims::new(m, n, sp)?;
    let (nb, bag, n_mat) = emit_frob(b, bag, d.batch, m, n, MEQ_FLOOR, pre)?;
    let ctx = LowerCtx::new(nb, bag, CastCache::new(), gsched, gemm_dt);
    let (ctx, work) = if d.tall {
        strip_flip(ctx, d.batch, m, n, d.b_side, d.b_big, sp.b_fwd, n_mat)?
    } else {
        (ctx, n_mat)
    };
    let (ctx, mixed) = strip_mix(ctx, d, sp, work, false)?;
    let (ctx, pol) = strip_core(ctx, d, mixed)?;
    let (ctx, unmixed) = strip_mix(ctx, d, sp, pol, true)?;
    let (ctx, u_out) = if d.tall {
        strip_flip(ctx, d.batch, n, m, d.b_big, d.b_side, sp.b_rev, unmixed)?
    } else {
        (ctx, unmixed)
    };
    let (nb, nbag, _) = ctx.into_parts();
    Ok((nb, nbag, u_out))
}
