//! Pure-functional (`#![no_std]`) full-sample Woodbury spike-whitened Stein-EKI
//! pullback (`PolyPolar.woodnat_exact`, `covnat_pos`, `covnat_affine`):
//! `J_hat = Σ_wood^-1 (X_c^T @ Y_c)`, `dx = dy @ J_hat^T`.
//!
//! Uses ALL `T` samples in Tensor-Core GEMMs with `k = 8` 1-step power-refresh
//! spike whitening (`LogCov.wood_orth_inv`, `PolyPolar.refresh_mono`), `0-W^T`,
//! `0` analytical derivatives, `0 B` mutable dual state, and full rank
//! `min(d_in, d_out)` without `r << d` overfitting or outlier-spike blowup.

mod wood;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::emit::{LowerCtx, make_view};
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target::{State, Target};
use baux_ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf, sp,
};
use baux_semantics::arena::{BlockLayout, ViewSpec};

pub use wood::{
    nat_btr, nat_eye, nat_fit, nat_gshift, nat_jsgain, nat_probe, nat_wfuse, nat_wstat,
};

/// Read-only static batch-index table for [`PullMode::Nat`] (`0 B` mutable
/// state; `PolyPolar.woodnat_exact`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NatSlots {
    pub r_blk: u32,
    pub k_tok: u32,
    pub k_exp: u32,
    pub exp_b: ValId,
}

/// Retains nominal block metadata for callers while `woodNat` uses all `T`
/// samples (`PolyPolar.woodnat_exact`).
#[must_use]
pub(crate) fn nat_dims(t: u32, cap: u32, want_r: u32, want_k: u32) -> (u32, u32, u32) {
    let r_raw = if want_r > 0 { want_r } else { 32 };
    let r = r_raw.clamp(4, 32).min(t.max(1)).min(cap.max(1));
    let max_k = if want_k > 0 { want_k } else { 1 };
    let k_tok = max_k.min((t / r.max(1)).max(1));
    let k_exp = max_k.min((cap / r.max(1)).max(1));
    (r, k_tok, k_exp)
}

/// Allocates read-only batch lookup table `exp_b [e * cap]` for batched
/// [`PullMode::Nat`] ops (`0 B` mutable dual state).
pub(crate) fn alloc_nat(
    b: PlanBuilder,
    e: u32,
    cap: u32,
    r_blk: u32,
    k_tok: u32,
    k_exp: u32,
) -> Result<(PlanBuilder, NatSlots), String> {
    let veb = make_view(&[u64::from(e.saturating_mul(cap.max(1)))], "nt_eb")?;
    let (b, exp_b) = b.persistent(BlockLayout::f32(), veb, Sharding::Replicated);
    Ok((
        b,
        NatSlots {
            r_blk,
            k_tok,
            k_exp,
            exp_b,
        },
    ))
}

/// Initializes static `exp_b` batch index map (`i -> i / cap`).
pub(crate) fn init_nat<T: Target>(
    st: &mut State<T>,
    ns: NatSlots,
    _t: u32,
    e: u32,
    cap: u32,
) -> Result<(), T::Err> {
    let ec = e.saturating_mul(cap.max(1));
    let eb: Vec<u32> = (0..ec).map(|i| i / cap.max(1)).collect();
    st.write_u32(ns.exp_b, &eb)
}

/// No-op rotation hook: full-sample `woodNat` uses all `T` tokens every step.
pub(crate) fn rotate_nat<T: Target>(
    _st: &mut State<T>,
    _ns: NatSlots,
    _t: u32,
    _step_no: u64,
) -> Result<(), T::Err> {
    Ok(())
}

/// One-pass per-batch column sums `(sx, sxx)` over `[batch, seq, width]`.
#[must_use]
pub fn nat_xstat(x_dt: DType) -> KernelSpec {
    let (b, s, d) = (Dim::Sym("b"), Dim::Sym("s"), Dim::Sym("d"));
    let x = Expr::buf(0);
    let name = match x_dt {
        DType::Bf16 => "nt_xsbf",
        DType::F16 => "nt_xsh16",
        _ => "nt_xsf32",
    };
    KernelSpec {
        name,
        dims: vec!["b", "s", "d"],
        bufs: vec![
            buf("x", x_dt, Shape::BatchedMat(b, s, d), Access::Read),
            buf("sx", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sxx", DType::F32, Shape::Mat(b, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: b,
            reduce: s,
            inner: d,
            ops: vec![ReduceOp::Sum; 2],
            map_in: vec![x.clone(), Expr::mul(x.clone(), x)],
            out_bufs: vec![1, 2],
        },
    }
}

/// Exact centered Frobenius norm squared `x_ssq[b] = sum_j max(sxx - sx^2/s,
/// 0)`.
#[must_use]
pub fn nat_xvar() -> KernelSpec {
    let (b, d) = (Dim::Sym("b"), Dim::Sym("d"));
    let sx = Expr::mat(0);
    let sxx = Expr::mat(1);
    let term = Expr::max(
        Expr::sub(sxx, Expr::mul(Expr::mul(sx.clone(), sx), Expr::Param(0))),
        Expr::c(0.0),
    );
    KernelSpec {
        name: "nt_xvar",
        dims: vec!["b", "d"],
        bufs: vec![
            buf("sx", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sxx", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("x_ssq", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![sp("inv_s")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: b,
            cols: d,
            op: ReduceOp::Sum,
            map_in: term,
            out_buf: 2,
            post: vec![],
        },
    }
}

fn one_name(in_dt: DType, out_dt: DType) -> &'static str {
    match (in_dt, out_dt) {
        (DType::Bf16, DType::Bf16) => "nt_s1bb",
        (DType::Bf16, _) => "nt_s1bf",
        (DType::F16, DType::F16) => "nt_s1hh",
        (DType::F16, _) => "nt_s1hf",
        (_, DType::Bf16) => "nt_s1fb",
        (_, DType::F16) => "nt_s1fh",
        (_, _) => "nt_s1ff",
    }
}

fn bat_name(in_dt: DType, out_dt: DType) -> &'static str {
    match (in_dt, out_dt) {
        (DType::Bf16, DType::Bf16) => "nt_sbbb",
        (DType::Bf16, _) => "nt_sbbf",
        (DType::F16, DType::F16) => "nt_sbhh",
        (DType::F16, _) => "nt_sbhf",
        (_, DType::Bf16) => "nt_sbfb",
        (_, DType::F16) => "nt_sbfh",
        (_, _) => "nt_sbff",
    }
}

/// Unbatched row-mean centering `dst[t, c] = src[t, c] - sum[c] * inv_s`.
#[must_use]
pub fn nat_subone(in_dt: DType, out_dt: DType) -> KernelSpec {
    let (t, d) = (Dim::Sym("t"), Dim::Sym("d"));
    let mean = Expr::mul(Expr::load(1, Expr::Col), Expr::Param(0));
    KernelSpec {
        name: one_name(in_dt, out_dt),
        dims: vec!["t", "d"],
        bufs: vec![
            buf("src", in_dt, Shape::Mat(t, d), Access::Read),
            buf("sum", DType::F32, Shape::Vec(d), Access::Read),
            buf("dst", out_dt, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![sp("inv_s")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(2, Expr::sub(Expr::mat(0), mean))],
        },
    }
}

/// Batched row-mean centering `dst[r, c] = src[r, c] - sum[b_idx[r], c] *
/// inv_s`.
#[must_use]
pub fn nat_subbat(in_dt: DType, out_dt: DType) -> KernelSpec {
    let (rows, b, d) = (Dim::Sym("rows"), Dim::Sym("b"), Dim::Sym("d"));
    let s_idx = Expr::fma(Expr::load(2, Expr::Row), Expr::dim(d), Expr::Col);
    let mean = Expr::mul(Expr::load(1, s_idx), Expr::Param(0));
    KernelSpec {
        name: bat_name(in_dt, out_dt),
        dims: vec!["rows", "b", "d"],
        bufs: vec![
            buf("src", in_dt, Shape::Mat(rows, d), Access::Read),
            buf("sum", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(rows), Access::Read),
            buf("dst", out_dt, Shape::Mat(rows, d), Access::Write),
        ],
        scalars: vec![sp("inv_s")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: d,
            stores: vec![(3, Expr::sub(Expr::mat(0), mean))],
        },
    }
}

/// Arguments for one batched full-sample Woodbury Stein-EKI pullback.
#[derive(Clone, Copy)]
pub(crate) struct NatArgs {
    pub batch: u32,
    pub seq: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub c_lam: f32,
    pub spd_steps: u32,
    pub x_act: ValId,
    pub y_act: ValId,
    pub dy: ValId,
    pub x_dt: Option<DType>,
    pub y_dt: Option<DType>,
    pub out_dt: Option<DType>,
    pub exp_b: ValId,
}

#[allow(clippy::too_many_arguments)]
fn nat_sub(
    ctx: LowerCtx,
    batch: u32,
    seq: u32,
    width: u32,
    src: ValId,
    sum: ValId,
    exp_b: ValId,
    in_dt: DType,
    out_dt: Option<DType>,
) -> Result<(LowerCtx, ValId), String> {
    let rows = batch * seq;
    let inv_s = 1.0 / (seq.max(1) as f32);
    let v_out = make_view(&[u64::from(rows), u64::from(width)], "nt_c")?;
    let (ctx, dst) = ctx.scratch_bf(out_dt, v_out);
    let odt = out_dt.unwrap_or(DType::F32);
    let ctx = if batch > 1 {
        ctx.run(
            nat_subbat(in_dt, odt),
            vec![("rows", rows), ("b", batch), ("d", width)],
            vec![inv_s],
            vec![src, sum, exp_b],
            vec![dst],
        )
    } else {
        ctx.run(
            nat_subone(in_dt, odt),
            vec![("t", seq), ("d", width)],
            vec![inv_s],
            vec![src, sum],
            vec![dst],
        )
    };
    Ok((ctx, dst))
}

fn nat_center(ctx: LowerCtx, a: NatArgs) -> Result<(LowerCtx, [ValId; 4]), String> {
    let inv_s = 1.0 / (a.seq.max(1) as f32);
    let x_dt = a.x_dt.unwrap_or(DType::F32);
    let y_dt = a.y_dt.unwrap_or(DType::F32);
    let v_bi = make_view(&[u64::from(a.batch), u64::from(a.in_dim)], "nt_bi")?;
    let v_bo = make_view(&[u64::from(a.batch), u64::from(a.out_dim)], "nt_bo")?;
    let v_b = make_view(&[u64::from(a.batch)], "nt_b")?;
    let (ctx, [sx, sxx]) = ctx.scratch_n(BlockLayout::f32(), [v_bi; 2]);
    let (ctx, [sy, syy]) = ctx.scratch_n(BlockLayout::f32(), [v_bo; 2]);
    let (ctx, [x_ssq, y_ssq]) = ctx.scratch_n(BlockLayout::f32(), [v_b; 2]);
    let ctx = ctx
        .run(
            nat_xstat(x_dt),
            vec![("b", a.batch), ("s", a.seq), ("d", a.in_dim)],
            vec![],
            vec![a.x_act],
            vec![sx, sxx],
        )
        .run(
            nat_xstat(y_dt),
            vec![("b", a.batch), ("s", a.seq), ("d", a.out_dim)],
            vec![],
            vec![a.y_act],
            vec![sy, syy],
        )
        .run(
            nat_xvar(),
            vec![("b", a.batch), ("d", a.in_dim)],
            vec![inv_s],
            vec![sx, sxx],
            vec![x_ssq],
        )
        .run(
            nat_xvar(),
            vec![("b", a.batch), ("d", a.out_dim)],
            vec![inv_s],
            vec![sy, syy],
            vec![y_ssq],
        );
    let (ctx, x_c) = nat_sub(
        ctx, a.batch, a.seq, a.in_dim, a.x_act, sx, a.exp_b, x_dt, None,
    )?;
    let (ctx, y_c) = nat_sub(
        ctx, a.batch, a.seq, a.out_dim, a.y_act, sy, a.exp_b, y_dt, None,
    )?;
    Ok((ctx, [x_c, y_c, x_ssq, y_ssq]))
}

/// Lowers one batched full-sample Woodbury spike-whitened Stein-EKI pullback
/// (`PolyPolar.woodnat_exact`) into `out_view`.
pub(crate) fn emit_nat(
    ctx: LowerCtx,
    a: NatArgs,
    out_view: ViewSpec,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, [x_c, y_c, x_ssq, y_ssq]) = nat_center(ctx, a)?;
    let (ctx, j_hat) = if a.in_dim <= 24 {
        wood::emit_small(ctx, a, x_c, y_c, x_ssq, y_ssq)?
    } else {
        wood::emit_wood(ctx, a, x_c, y_c, x_ssq, y_ssq)?
    };
    if a.out_dt.is_some() {
        ctx.gemm_bfdt(
            a.out_dt, false, true, a.batch, a.seq, a.in_dim, a.out_dim, a.dy, j_hat, out_view,
        )
    } else {
        let (ctx, dx) = ctx.scratch(BlockLayout::f32(), out_view);
        let ctx = ctx.gemm(
            false, true, 1.0, a.batch, a.seq, a.in_dim, a.out_dim, a.dy, j_hat, dx,
        )?;
        Ok((ctx, dx))
    }
}

/// Lowers one universal derivative-free full-sample Woodbury Stein-EKI
/// pullback for ANY linear or nonlinear op `y = f(x)`
/// (`PolyPolar.woodnat_exact`).
pub(crate) fn emit_op(
    ctx: LowerCtx,
    nat: (NatSlots, f32, u32),
    dims: [u32; 4],
    vals: [ValId; 3],
    dts: [Option<DType>; 3],
    out_view: ViewSpec,
) -> Result<(LowerCtx, ValId), String> {
    let (ns, c_lam, spd_steps) = nat;
    let [batch, seq, in_dim, out_dim] = dims;
    let [x_act, y_act, dy] = vals;
    let [x_dt, y_dt, out_dt] = dts;
    emit_nat(
        ctx,
        NatArgs {
            batch,
            seq,
            in_dim,
            out_dim,
            c_lam,
            spd_steps,
            x_act,
            y_act,
            dy,
            x_dt,
            y_dt,
            out_dt,
            exp_b: ns.exp_b,
        },
        out_view,
    )
}

/// Returns the calibrated ridge fraction `c_lam` for [`PullMode::Nat`].
#[must_use]
pub(crate) fn nat_clam(ridge: f32) -> f32 {
    ridge.clamp(0.01, 4.0)
}

/// Dispatches either zero-state `0-W^T` [`emit_nat`] (when `nat` is `Some`) or
/// standard `dy @ W^T` pullback into `out_view`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_pull(
    ctx: LowerCtx,
    nat: Option<(NatSlots, f32, u32)>,
    dims: [u32; 4],
    vals: [ValId; 4],
    dts: [Option<DType>; 3],
    out_view: ViewSpec,
) -> Result<(LowerCtx, ValId), String> {
    let [batch, seq, in_dim, out_dim] = dims;
    let [x_act, y_act, dy, w_id] = vals;
    let [x_dt, y_dt, out_dt] = dts;
    if let Some(nt) = nat {
        return emit_op(
            ctx,
            nt,
            dims,
            [x_act, y_act, dy],
            [x_dt, y_dt, out_dt],
            out_view,
        );
    }
    if out_dt.is_some() {
        ctx.gemm_bfdt(
            out_dt, false, true, batch, seq, in_dim, out_dim, dy, w_id, out_view,
        )
    } else {
        let (ctx, dx) = ctx.scratch(BlockLayout::f32(), out_view);
        let ctx = ctx.gemm(false, true, 1.0, batch, seq, in_dim, out_dim, dy, w_id, dx)?;
        Ok((ctx, dx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::emit::{CastCache, SpecBag};
    use baux_ir::target::Cpu;
    use baux_ir::{metal, ops, tileir};

    #[test]
    fn test_natpull() {
        // Test Woodbury spike whitening (in_dim = 32 > 24) under a 100x
        // anisotropic rank-1 activation outlier spike + 60x anisotropic W +
        // huge affine bias + empty padded batch 1 (`seq = 128` = 2 x 64 Walsh
        // rows so all 32 input columns are strictly non-constant & orthogonal).
        let (batch, seq, di, do_) = (2u32, 128u32, 32u32, 8u32);
        let vx = make_view(&[u64::from(batch * seq), u64::from(di)], "x").unwrap();
        let vy = make_view(&[u64::from(batch * seq), u64::from(do_)], "y").unwrap();
        let (b, x) =
            PlanBuilder::new("nt_t").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (b, y) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, dy) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, ns) = alloc_nat(b, batch, seq, 16, 1, 1).unwrap();
        let ctx = LowerCtx::new(
            b,
            SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let (ctx, dx) = emit_op(
            ctx,
            (ns, 0.02, 12),
            [batch, seq, di, do_],
            [x, y, dy],
            [None, None, None],
            vx,
        )
        .unwrap();
        let (b, bag, _) = ctx.into_parts();
        for (sp, _) in &bag.items {
            assert!(
                !metal::emit_metal(sp)
                    .unwrap_or_else(|e| panic!("Metal emit {}: {e}", sp.name))
                    .is_empty()
            );
            assert!(
                !tileir::emit_bytecode(sp, 90, tileir::TileIrVersion::V13_3)
                    .unwrap_or_else(|e| panic!("TileIR bin {}: {e}", sp.name))
                    .is_empty()
            );
        }
        let (b, dx_out) = b.persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(super::super::emit::kstep(
                "axpby",
                s_ax,
                vec![("m", batch * seq), ("n", di)],
                vec![1.0, 0.0, 0.0],
                vec![dx, dx],
                vec![dx_out],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        init_nat(&mut st, ns, seq, batch, seq).unwrap();
        let mut wmat = vec![0.0f32; (di * do_) as usize];
        let scales = [2.0f32, 0.05, 1.5, 0.1, 3.0, 0.2, 0.5, 1.0];
        for i in 0..di as usize {
            for j in 0..do_ as usize {
                if i % (do_ as usize) == j {
                    wmat[i * (do_ as usize) + j] =
                        scales[j] * if (i / 8) % 2 == 0 { 1.0 } else { -0.5 };
                }
            }
        }
        let bias = [100.0f32, -50.0, 25.0, -12.5, 6.25, -3.125, 42.0, -17.0];
        let mut xv = vec![0.0f32; (batch * seq * di) as usize];
        let mut yv = vec![0.0f32; (batch * seq * do_) as usize];
        let mut dyv = vec![0.0f32; (batch * seq * do_) as usize];
        for t in 0..seq as usize {
            // 64-row Walsh-Hadamard bulk + 10x amplitude (100x variance!) spike along
            // all-1s vector.
            let spike_amp = if (t & 1) == 0 { 10.0f32 } else { -10.0f32 };
            for i in 0..di as usize {
                let sgn = if ((t / 2) & (i + 1)).count_ones().is_multiple_of(2) {
                    0.5f32
                } else {
                    -0.5f32
                };
                xv[t * (di as usize) + i] = sgn + spike_amp / (di as f32).sqrt() + 3.0;
            }
            for j in 0..do_ as usize {
                let mut acc = bias[j];
                for i in 0..di as usize {
                    acc += xv[t * (di as usize) + i] * wmat[i * (do_ as usize) + j];
                }
                yv[t * (do_ as usize) + j] = acc;
                dyv[t * (do_ as usize) + j] = if (t + j) % 2 == 0 { 0.3 } else { -0.2 };
            }
        }
        st.write_f32(x, &xv).unwrap();
        st.write_f32(y, &yv).unwrap();
        st.write_f32(dy, &dyv).unwrap();
        let st = st.run().unwrap();
        let out = st.read_f32(dx_out, (batch * seq * di) as usize).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        let n0 = (seq * di) as usize;
        let mut want = vec![0.0f32; n0];
        for t in 0..seq as usize {
            for i in 0..di as usize {
                let mut acc = 0.0f32;
                for j in 0..do_ as usize {
                    acc += dyv[t * (do_ as usize) + j] * wmat[i * (do_ as usize) + j];
                }
                want[t * (di as usize) + i] = acc;
            }
        }
        let dot: f32 = (0..n0).map(|i| out[i] * want[i]).sum();
        let nrm_o: f32 = out[..n0].iter().map(|v| v * v).sum::<f32>().sqrt();
        let nrm_t: f32 = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos = dot / (nrm_o * nrm_t);
        let scale = nrm_o / nrm_t;
        assert!(cos > 0.98, "WoodNat 100x-spike cosine too low: {cos}");
        assert!(
            (scale - 1.0).abs() < 0.08,
            "WoodNat 100x-spike scale drift: {scale}"
        );
        assert!(out[n0..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_natbf() {
        for (di, do_, out_dt) in [
            (24u32, 64u32, None),
            (64u32, 64u32, Some(DType::Bf16)),
            (64u32, 64u32, None),
        ] {
            let (batch, seq) = (2u32, 128u32);
            let vx = make_view(&[u64::from(batch * seq), u64::from(di)], "x").unwrap();
            let vy = make_view(&[u64::from(batch * seq), u64::from(do_)], "y").unwrap();
            let (b, x) =
                PlanBuilder::new("nt_bf").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
            let (b, y) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
            let (b, dy) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
            let (b, ns) = alloc_nat(b, batch, seq, 16, 1, 1).unwrap();
            let ctx = LowerCtx::new(
                b,
                SpecBag::new(),
                CastCache::new(),
                TileSchedule::default(),
                Some(DType::Bf16),
            );
            let (ctx, _dx) = emit_op(
                ctx,
                (ns, 0.02, 12),
                [batch, seq, di, do_],
                [x, y, dy],
                [None, None, out_dt],
                vx,
            )
            .unwrap();
            let (b, bag, _) = ctx.into_parts();
            let plan = b.compile().unwrap();
            let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
            init_nat(&mut st, ns, seq, batch, seq).unwrap();
            let xv = vec![0.25f32; (batch * seq * di) as usize];
            let yv = vec![-0.15f32; (batch * seq * do_) as usize];
            let dyv = vec![0.1f32; (batch * seq * do_) as usize];
            st.write_f32(x, &xv).unwrap();
            st.write_f32(y, &yv).unwrap();
            st.write_f32(dy, &dyv).unwrap();
            let _ = st.run().unwrap();
        }
    }
}
