//! Low-precision cached GEMM and Split-K SSA emission primitives.

use alloc::string::String;
use alloc::vec;

use super::sched::{adapt_gemm, f32_sched, low_gemm};
use super::spec::{CastCache, SpecBag, kstep, make_view};
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, ValId};
use baux_ir::uop::{DType, KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

/// Operands and dispatch configuration for one batched GEMM lowering step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GemmCall {
    pub(crate) sched: TileSchedule,
    pub(crate) gemm_dt: Option<DType>,
    pub(crate) ta: bool,
    pub(crate) tb: bool,
    pub(crate) alpha: f32,
    pub(crate) batch: u32,
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) a_id: ValId,
    pub(crate) b_id: ValId,
}

struct LowPrep {
    ah: ValId,
    bh: ValId,
    eff_ta: bool,
    eff_tb: bool,
    g_sched: TileSchedule,
}

fn bgemm_out(dt: DType, ta: bool, tb: bool, sched: TileSchedule) -> KernelSpec {
    let mut s = ops::bgemm_dtype(dt, ta, tb, false, sched);
    s.name = match (dt, ta, tb) {
        (DType::Bf16, false, false) if sched.hint == baux_ir::OpHint::Symmetric => "bgemm_nn_gram",
        (DType::Bf16, false, true) if sched.hint == baux_ir::OpHint::Symmetric => "bgemm_nt_gram",
        (DType::Bf16, false, false) => "bgemm_nn_bfo",
        (DType::Bf16, false, true) => "bgemm_nt_bfo",
        (DType::Bf16, true, false) => "bgemm_tn_bfo",
        (DType::Bf16, true, true) => "bgemm_tt_bfo",
        (_, false, false) => "bgemm_nn_h16o",
        (_, false, true) => "bgemm_nt_h16o",
        (_, true, false) => "bgemm_tn_h16o",
        (_, true, true) => "bgemm_tt_h16o",
    };
    s.bufs[2].dtype = dt;
    s
}

#[allow(clippy::too_many_arguments)]
fn cast_cached(
    mut b: PlanBuilder,
    mut bag: SpecBag,
    casts: &mut CastCache,
    dt: DType,
    val: ValId,
    rows: u32,
    cols: u32,
    trans: bool,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    if let Some(&hit) = casts.get(&(val, dt, trans)) {
        return Ok((b, bag, hit));
    }
    let spec = if trans {
        ops::cast_trans(dt)
    } else {
        ops::cast_dtype(dt)
    };
    let nm = spec.name;
    let (nbag, s_cast) = bag.def(spec);
    bag = nbag;
    let vh = if trans {
        make_view(&[u64::from(cols), u64::from(rows)], "cast_t")?
    } else {
        make_view(&[u64::from(rows), u64::from(cols)], "cast_m")?
    };
    let (nb, dst) = b.scratch_dt(dt, vh, ArenaLane::Compute);
    b = nb.step(kstep(
        nm,
        s_cast,
        vec![("m", rows), ("n", cols)],
        vec![],
        vec![val],
        vec![dst],
        true,
    ));
    casts.insert((val, dt, trans), dst);
    Ok((b, bag, dst))
}

fn f32_cached(
    mut b: PlanBuilder,
    mut bag: SpecBag,
    casts: &mut CastCache,
    val: ValId,
    rows: u32,
    cols: u32,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    let src_dt = match b.val_dtype(val) {
        Some(dt @ (DType::Bf16 | DType::F16)) => dt,
        _ if casts.get(&(val, DType::Bf16, false)) == Some(&val) => DType::Bf16,
        _ if casts.get(&(val, DType::F16, false)) == Some(&val) => DType::F16,
        _ => return Ok((b, bag, val)),
    };
    if let Some(&hit) = casts.get(&(val, DType::F32, false)) {
        return Ok((b, bag, hit));
    }
    let spec = ops::cast_f32(src_dt);
    let nm = spec.name;
    let (nbag, s_cast) = bag.def(spec);
    bag = nbag;
    let vh = make_view(&[u64::from(rows), u64::from(cols)], "cast_f")?;
    let (nb, dst) = b.scratch(BlockLayout::f32(), vh, ArenaLane::Compute);
    b = nb.step(kstep(
        nm,
        s_cast,
        vec![("m", rows), ("n", cols)],
        vec![],
        vec![val],
        vec![dst],
        true,
    ));
    casts.insert((val, DType::F32, false), dst);
    Ok((b, bag, dst))
}

fn low_prep(
    b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    dt: DType,
    op: GemmCall,
) -> Result<(PlanBuilder, SpecBag, LowPrep), String> {
    let a_rows = op.batch * if op.ta { op.k } else { op.m };
    let a_cols = if op.ta { op.m } else { op.k };
    let b_rows = op.batch * if op.tb { op.n } else { op.k };
    let b_cols = if op.tb { op.k } else { op.n };
    let fold_nt = op.batch == 1 && op.sched.use_tensorops;
    let a_is_low = casts.get(&(op.a_id, dt, false)) == Some(&op.a_id);
    let b_is_low = casts.get(&(op.b_id, dt, false)) == Some(&op.b_id);
    let trans_a = fold_nt && op.ta && !a_is_low;
    let trans_b = fold_nt && !op.tb && !b_is_low;
    let eff_ta = if trans_a { false } else { op.ta };
    let eff_tb = if trans_b { true } else { op.tb };
    let (nb, nbag, ah) = cast_cached(b, bag, casts, dt, op.a_id, a_rows, a_cols, trans_a)?;
    let (nb, nbag, bh) = cast_cached(nb, nbag, casts, dt, op.b_id, b_rows, b_cols, trans_b)?;
    let g_sched = adapt_gemm(op.sched, op.batch, op.m, op.n, op.k, eff_ta, eff_tb);
    Ok((
        nb,
        nbag,
        LowPrep {
            ah,
            bh,
            eff_ta,
            eff_tb,
            g_sched,
        },
    ))
}

fn emit_splitk(
    nb: PlanBuilder,
    nbag: SpecBag,
    dt: DType,
    op: GemmCall,
    prep: LowPrep,
    inner: u32,
    c_id: ValId,
) -> Result<(PlanBuilder, SpecBag), String> {
    let splits = (op.k / 3072).clamp(4, 16);
    let vp = make_view(
        &[u64::from(splits), u64::from(op.m), u64::from(op.n)],
        "sk_part",
    )?;
    let (nb, c_part) = nb.scratch(BlockLayout::f32(), vp, ArenaLane::Compute);
    let sk_spec = ops::bgemm_splitk(dt, prep.g_sched);
    let sk_nm = sk_spec.name;
    let (nbag, s_sk) = nbag.intern(sk_spec, prep.g_sched);
    let sum_spec = ops::splitk_sum();
    let sum_nm = sum_spec.name;
    let (nbag, s_sum) = nbag.def(sum_spec);
    let b = nb
        .step(kstep(
            sk_nm,
            s_sk,
            vec![("splits", splits), ("m", op.m), ("n", op.n), ("k", op.k)],
            vec![],
            vec![prep.ah, prep.bh],
            vec![c_part],
            true,
        ))
        .step(kstep(
            sum_nm,
            s_sum,
            vec![("splits", splits), ("inner", inner)],
            vec![],
            vec![c_part],
            vec![c_id],
            true,
        ));
    Ok((b, nbag))
}

/// Emits one batched GEMM into `c_id`, automatically selecting Tensor-Core
/// low-precision cast caching and Split-K when eligible.
pub(crate) fn gemm_step(
    mut b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    op: GemmCall,
    c_id: ValId,
) -> Result<(PlanBuilder, SpecBag), String> {
    if let Some(dt) = low_gemm(op.gemm_dt, op.m, op.n, op.k, op.alpha) {
        let (nb, nbag, prep) = low_prep(b, bag, casts, dt, op)?;
        if op.batch == 1
            && op.sched.use_tensorops
            && !prep.eff_ta
            && prep.eff_tb
            && op.k >= 8192
            && op.k >= 4 * op.m.max(op.n)
            && let Some(inner) = op.m.checked_mul(op.n)
        {
            return emit_splitk(nb, nbag, dt, op, prep, inner, c_id);
        }
        let spec = ops::bgemm_dtype(dt, prep.eff_ta, prep.eff_tb, false, prep.g_sched);
        let nm = spec.name;
        let (nbag, s_gemm) = nbag.intern(spec, prep.g_sched);
        b = nb.step(kstep(
            nm,
            s_gemm,
            vec![("batch", op.batch), ("m", op.m), ("n", op.n), ("k", op.k)],
            vec![],
            vec![prep.ah, prep.bh],
            vec![c_id],
            true,
        ));
        return Ok((b, nbag));
    }
    let a_rows = op.batch * if op.ta { op.k } else { op.m };
    let a_cols = if op.ta { op.m } else { op.k };
    let b_rows = op.batch * if op.tb { op.n } else { op.k };
    let b_cols = if op.tb { op.k } else { op.n };
    let (b, bag, a_id) = f32_cached(b, bag, casts, op.a_id, a_rows, a_cols)?;
    let (mut b, bag, b_id) = f32_cached(b, bag, casts, op.b_id, b_rows, b_cols)?;
    let fsched = f32_sched(op.sched, op.m, op.n, op.k);
    let (nbag, s_gemm) = bag.gemm(op.ta, op.tb, false, fsched);
    let nm = nbag.items[s_gemm].0.name;
    b = b.step(kstep(
        nm,
        s_gemm,
        vec![("batch", op.batch), ("m", op.m), ("n", op.n), ("k", op.k)],
        vec![op.alpha],
        vec![a_id, b_id],
        vec![c_id],
        true,
    ));
    Ok((b, nbag))
}

/// Emits one batched GEMM that writes directly in `dt` (`F16`/`Bf16`) when
/// eligible (caching the output handle in `casts`) or `F32` otherwise.
pub(crate) fn gemm_bf(
    b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    op: GemmCall,
    view: ViewSpec,
) -> Result<(PlanBuilder, SpecBag, ValId), String> {
    if let Some(dt) = low_gemm(op.gemm_dt, op.m, op.n, op.k, 1.0) {
        let (nb, c_id) = b.scratch_dt(dt, view, ArenaLane::Compute);
        let (nb, nbag, prep) = low_prep(nb, bag, casts, dt, op)?;
        let spec = bgemm_out(dt, prep.eff_ta, prep.eff_tb, prep.g_sched);
        let nm = spec.name;
        let (nbag, s_gemm) = nbag.intern(spec, prep.g_sched);
        let nb = nb.step(kstep(
            nm,
            s_gemm,
            vec![("batch", op.batch), ("m", op.m), ("n", op.n), ("k", op.k)],
            vec![],
            vec![prep.ah, prep.bh],
            vec![c_id],
            true,
        ));
        casts.insert((c_id, dt, false), c_id);
        return Ok((nb, nbag, c_id));
    }
    let (nb, c_id) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let (nb, nbag) = gemm_step(nb, bag, casts, GemmCall { alpha: 1.0, ..op }, c_id)?;
    Ok((nb, nbag, c_id))
}
