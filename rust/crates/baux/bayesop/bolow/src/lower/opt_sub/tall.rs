//! Pure-functional (`#![no_std]`) zero-transpose right-sided tall `PolyPolar`
//! (`PolyPolar.polypolar_tall`) and exact `m = 1` vector `PolyPolar`
//! (`PolyPolar.polypolar_vec`) unifying `100%` of model parameters (1D vectors,
//! 2D/3D matrices, and `V x d` embeddings) under one `O(polylog D)` spectral
//! optimizer with zero AdamW state.

use super::super::{emit, opt_ops};
use super::poly::POLY_ALPHA2;
use ::plan::plan::ValId;
use alloc::{string::String, vec};
use semantics::real::Real;

/// Lowers exact `b = 1` row-wise Relativistic Polar (`PolyPolar.polypolar_row`)
/// for `V x d` embedding/readout tables (`RMS -> Max` / `l1 -> RMS` dual) with
/// unified `CTRL_LR`, `muP` gain `sqrt(n)`, scale-invariant mass `s^2 =
/// ||M||_F^2 / m`, `O(m n)` FLOPs, and `0 B` second-moment state (`-537 MB`
/// `emb_var`).
#[allow(clippy::too_many_arguments)]
pub fn emit_rowpoly(
    ctx: emit::LowerCtx,
    m: u32,
    n: u32,
    beta: f32,
    decay: f32,
    w: ValId,
    mom: ValId,
    grad: ValId,
    ctrl: ValId,
    gscale: ValId,
) -> Result<emit::LowerCtx, String> {
    let gain = Real::sqrt(f64::from(n.max(1))) as f32;
    let inv_m = POLY_ALPHA2 / (m.max(1) as f32);
    let (ctx, [w1, mom1]) = ctx.linear_n([w, mom])?;
    let (ctx, rsq) = ctx.scratch_vec(m, "pr_rq")?;
    let (ctx, tot) = ctx.scratch_vec(1, "pr_tot")?;
    Ok(ctx
        .run(
            opt_ops::poly_rmsq(),
            vec![("m", m), ("n", n)],
            vec![beta],
            vec![grad, mom, gscale],
            vec![rsq],
        )
        .run(
            opt_ops::vec_sum(),
            vec![("n", m)],
            vec![1.0],
            vec![rsq],
            vec![tot],
        )
        .run(
            opt_ops::poly_rstep(),
            vec![("m", m), ("n", n)],
            vec![decay, gain, inv_m, beta],
            vec![w, mom, grad, rsq, tot, ctrl, gscale],
            vec![w1, mom1],
        ))
}

/// Lowers exact diagonal `PolyPolar` (`PolyPolar.diag_polar`) for 1D gain/bias
/// vectors with gated momentum, scale-invariant relativistic mass `s^2 =
/// alpha^2 * ||u||_2^2 / len`, and strict `< lr` `l_inf` operator-norm bound
/// (zero `var` state).
#[allow(clippy::too_many_arguments)]
pub fn emit_pvec(
    ctx: emit::LowerCtx,
    len: u32,
    beta: f32,
    decay: f32,
    w: ValId,
    mom: ValId,
    grad: ValId,
    ctrl: ValId,
    gscale: ValId,
) -> Result<emit::LowerCtx, String> {
    let inv_d = POLY_ALPHA2 / (len.max(1) as f32);
    let (ctx, [w1, mom1]) = ctx.linear_n([w, mom])?;
    let (ctx, u0) = ctx.scratch_vec(len, "pv_u0")?;
    let (ctx, ssq) = ctx.scratch_vec(1, "pv_sq")?;
    Ok(ctx
        .run(
            opt_ops::gated_mom(),
            vec![("m", len), ("n", 1)],
            vec![beta],
            vec![grad, mom, gscale],
            vec![mom1, u0],
        )
        .run(
            opt_ops::row_ssq(),
            vec![("m", 1), ("n", len)],
            vec![],
            vec![u0],
            vec![ssq],
        )
        .run(
            opt_ops::poly_vstep(),
            vec![("d", len)],
            vec![decay, inv_d],
            vec![w, u0, ssq, ctrl, gscale],
            vec![w1],
        ))
}

#[cfg(test)]
mod tests {
    use super::emit::{CastCache, LowerCtx, make_view};
    use super::*;
    use ::executor::target::{CTRL_ELR, CTRL_LEN, CTRL_NLR, Cpu, State};
    use ::msl::metal;
    use ::plan::plan::{PlanBuilder, Sharding};
    use ::tileir::tileir;
    use ::uop::uop::TileSchedule;
    use semantics::arena::BlockLayout;

    #[test]
    fn test_polyvec() {
        let len = 8u32;
        let vd = make_view(&[u64::from(len)], "v_d").unwrap();
        let v1 = make_view(&[1], "v_1").unwrap();
        let vc = make_view(&[CTRL_LEN as u64], "v_c").unwrap();
        let (b, w) =
            PlanBuilder::new("pv").persistent(BlockLayout::f32(), vd, Sharding::Replicated);
        let (b, mom) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
        let (b, grad) = b.persistent(BlockLayout::f32(), vd, Sharding::Replicated);
        let (b, ctrl) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, gs) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            emit::SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let ctx = emit_pvec(ctx, len, 0.9, 0.0, w, mom, grad, ctrl, gs).unwrap();
        let (b, bag, _) = ctx.into_parts();
        for (sp, _) in &bag.items {
            assert!(
                !metal::emit_metal(sp)
                    .unwrap_or_else(|e| panic!("Metal emit {}: {e}", sp.name))
                    .is_empty()
            );
            let txt = tileir::emit_tileir(sp, 90, tileir::TileIrVersion::V13_3)
                .unwrap_or_else(|e| panic!("TileIR text {}: {e}", sp.name));
            assert!(!txt.is_empty());
            let bin = tileir::emit_bytecode(sp, 90, tileir::TileIrVersion::V13_3)
                .unwrap_or_else(|e| panic!("TileIR bin {}: {e}", sp.name));
            assert!(!bin.is_empty());
        }
        let plan = b.compile().unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        let gv = [3.0f32, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        st.write_f32(w, &[1.0; 8]).unwrap();
        st.write_f32(grad, &gv).unwrap();
        let mut cv = [0.0f32; CTRL_LEN];
        cv[CTRL_NLR] = 0.1;
        st.write_f32(ctrl, &cv).unwrap();
        st.write_f32(gs, &[1.0]).unwrap();
        let st = st.run().unwrap();
        let w1 = st.read_f32(w, 8).unwrap();
        let u0_0 = 1.9 * 3.0f64;
        let u0_1 = -1.9 * 4.0f64;
        let s2 = (u0_0 * u0_0 + u0_1 * u0_1) * f64::from(POLY_ALPHA2) / 8.0;
        let w0_want = (1.0 - 0.1 * u0_0 / Real::sqrt(u0_0 * u0_0 + s2)) as f32;
        let w1_want = (1.0 - 0.1 * u0_1 / Real::sqrt(u0_1 * u0_1 + s2)) as f32;
        assert!(
            (w1[0] - w0_want).abs() < 1.0e-5,
            "w1[0]={}, want {w0_want}",
            w1[0]
        );
        assert!(
            (w1[1] - w1_want).abs() < 1.0e-5,
            "w1[1]={}, want {w1_want}",
            w1[1]
        );
        assert!((w1[2] - 1.0).abs() < 1.0e-5, "w1[2]={}", w1[2]);
        assert!((w1[0] - 1.0).abs() < 0.1 && (w1[1] - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_polyrow() {
        let (m, n) = (4u32, 4u32);
        let vm = make_view(&[u64::from(m), u64::from(n)], "r_m").unwrap();
        let v1 = make_view(&[1], "r_1").unwrap();
        let vc = make_view(&[CTRL_LEN as u64], "r_c").unwrap();
        let (b, w) =
            PlanBuilder::new("pr").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, mom) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, grad) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, ctrl) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, gs) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            emit::SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let ctx = emit_rowpoly(ctx, m, n, 0.9, 0.0, w, mom, grad, ctrl, gs).unwrap();
        let (b, bag, _) = ctx.into_parts();
        for (sp, _) in &bag.items {
            assert!(
                !metal::emit_metal(sp)
                    .unwrap_or_else(|e| panic!("Metal emit {}: {e}", sp.name))
                    .is_empty()
            );
            let txt = tileir::emit_tileir(sp, 90, tileir::TileIrVersion::V13_3)
                .unwrap_or_else(|e| panic!("TileIR text {}: {e}", sp.name));
            assert!(!txt.is_empty());
            let bin = tileir::emit_bytecode(sp, 90, tileir::TileIrVersion::V13_3)
                .unwrap_or_else(|e| panic!("TileIR bin {}: {e}", sp.name));
            assert!(!bin.is_empty());
        }
        let plan = b.compile().unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        // Row 0: frequent head token (100x), Row 1: tail token (10x), Row 2: tiny drift
        // (0.01x), Row 3: exact zero row.
        let gv = [
            100.0f32, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        st.write_f32(w, &[0.0; 16]).unwrap();
        st.write_f32(grad, &gv).unwrap();
        let mut cv = [0.0f32; CTRL_LEN];
        cv[CTRL_ELR] = 0.1;
        st.write_f32(ctrl, &cv).unwrap();
        st.write_f32(gs, &[1.0]).unwrap();
        let st = st.run().unwrap();
        let w1 = st.read_f32(w, 16).unwrap();
        let tot = 100.0f64 * 100.0 + 10.0 * 10.0 + 0.01 * 0.01;
        let s2 = tot * f64::from(POLY_ALPHA2) / 4.0;
        let head_want = (-0.2 * 100.0 / Real::sqrt(100.0 * 100.0 + s2)) as f32;
        assert!((w1[0] - head_want).abs() < 1.0e-3, "head={}", w1[0]);
        assert!(w1[4] < -0.05 && w1[4] > -0.2, "tail={}", w1[4]);
        assert!(w1[8].abs() < 5.0e-4, "drift={}", w1[8]);
        assert_eq!(w1[12], 0.0);
        let mv = st.read_f32(mom, 16).unwrap();
        // mom = mu * 0 + grad for finite gated entries, 0 elsewhere.
        assert!((mv[0] - 100.0).abs() < 1.0e-6, "mom[0]={}", mv[0]);
        assert!((mv[4] - 10.0).abs() < 1.0e-6, "mom[4]={}", mv[4]);
        assert!((mv[8] - 0.01).abs() < 1.0e-6, "mom[8]={}", mv[8]);
        assert_eq!(mv[12], 0.0);
    }
}
