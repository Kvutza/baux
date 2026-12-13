//! Pure-functional (`#![no_std]`) channel-wise centered Ensemble-Kalman
//! pullback (`1 x 1` specialization of `PolyPolar.olsnat_affine` +
//! `olsnat_pos`): exact full-rank per-channel OLS (`emit_chan`), 2-regime
//! halfspace-conditioned channel EKI (`emit_chanpair`), and 2-input joint
//! `2 x 2` channel EKI with residual projection (`emit_chanjoint`) — zero
//! analytical derivatives and `O(T d)` FLOPs.

mod half;
mod joint;

use alloc::string::String;
use alloc::vec;

use super::emit::{LowerCtx, make_view};
use baux_ir::plan::ValId;
use baux_ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf, sp,
};
use baux_semantics::arena::BlockLayout;

pub(crate) use half::{emit_chanpair, emit_swstein};
pub use half::{nat_happ, nat_hbapp, nat_join, nat_mslope, nat_mstat, nat_split, sw_gsg, sw_stein};
pub(crate) use joint::{JointArgs, emit_chanjoint};
pub use joint::{nat_jone, nat_jres, nat_jsolve, nat_jtwo};

fn cs_name(x_dt: DType, y_dt: DType) -> &'static str {
    match (x_dt, y_dt) {
        (DType::Bf16, DType::Bf16) => "nat_csbb",
        (DType::Bf16, DType::F16) => "nat_csbh",
        (DType::Bf16, _) => "nat_csbf",
        (DType::F16, DType::Bf16) => "nat_cshb",
        (DType::F16, DType::F16) => "nat_cshh",
        (DType::F16, _) => "nat_cshf",
        (_, DType::Bf16) => "nat_csfb",
        (_, DType::F16) => "nat_csfh",
        _ => "nat_csff",
    }
}

/// One-pass per-channel centered moment accumulator `(sum_x, sum_y, sum_xx,
/// sum_xy)` over `[batch, seq, width]`.
#[must_use]
pub fn nat_cstat(x_dt: DType, y_dt: DType) -> KernelSpec {
    let (b, s, d) = (Dim::Sym("b"), Dim::Sym("s"), Dim::Sym("d"));
    let x = Expr::buf(0);
    let y = Expr::buf(1);
    KernelSpec {
        name: cs_name(x_dt, y_dt),
        dims: vec!["b", "s", "d"],
        bufs: vec![
            buf("x", x_dt, Shape::BatchedMat(b, s, d), Access::Read),
            buf("y", y_dt, Shape::BatchedMat(b, s, d), Access::Read),
            buf("sx", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sy", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sxx", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sxy", DType::F32, Shape::Mat(b, d), Access::Write),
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
            ops: vec![ReduceOp::Sum; 4],
            map_in: vec![
                x.clone(),
                y.clone(),
                Expr::mul(x.clone(), x.clone()),
                Expr::mul(x, y),
            ],
            out_bufs: vec![2, 3, 4, 5],
        },
    }
}

/// Computes exact centered channel-wise EKI slope
/// `s_c = Cov(x_c, y_c) / (Var(x_c) + c_lam * max(Var(x_c), 1e-4) + eps)`
/// safely zeroing constant / zero-padded channels.
#[must_use]
pub fn nat_cslope() -> KernelSpec {
    let (b, d) = (Dim::Sym("b"), Dim::Sym("d"));
    let inv_n = Expr::Param(0);
    let c_lam = Expr::Param(1);
    let eps = Expr::Param(2);
    let mx = Expr::mul(Expr::mat(0), inv_n.clone());
    let my = Expr::mul(Expr::mat(1), inv_n.clone());
    let exx = Expr::mul(Expr::mat(2), inv_n.clone());
    let exy = Expr::mul(Expr::mat(3), inv_n);
    let var_x = Expr::max(
        Expr::sub(exx, Expr::mul(mx.clone(), mx.clone())),
        Expr::c(0.0),
    );
    let cov_xy = Expr::sub(exy, Expr::mul(mx, my));
    let denom = Expr::add(
        var_x.clone(),
        Expr::fma(
            c_lam,
            Expr::max(var_x.clone(), Expr::c(1.0e-4)),
            eps.clone(),
        ),
    );
    let raw = Expr::div(cov_xy, denom);
    let slope = Expr::sel(Expr::sub(var_x, eps), raw, Expr::c(0.0));
    KernelSpec {
        name: "nat_cslope",
        dims: vec!["b", "d"],
        bufs: vec![
            buf("sx", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sy", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sxx", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sxy", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("slope", DType::F32, Shape::Mat(b, d), Access::Write),
        ],
        scalars: vec![sp("inv_n"), sp("c_lam"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: d,
            stores: vec![(4, slope)],
        },
    }
}

fn ca_one(dy_dt: DType, out_dt: DType) -> &'static str {
    match (dy_dt, out_dt) {
        (DType::Bf16, DType::Bf16) => "nat_ca1bb",
        (DType::Bf16, _) => "nat_ca1bf",
        (_, DType::Bf16) => "nat_ca1fb",
        (DType::F16, DType::F16) => "nat_ca1hh",
        (DType::F16, _) => "nat_ca1hf",
        (_, DType::F16) => "nat_ca1fh",
        (_, _) => "nat_ca1ff",
    }
}

fn ca_bat(dy_dt: DType, out_dt: DType) -> &'static str {
    match (dy_dt, out_dt) {
        (DType::Bf16, DType::Bf16) => "nat_cabbb",
        (DType::Bf16, _) => "nat_cabbf",
        (_, DType::Bf16) => "nat_cabfb",
        (DType::F16, DType::F16) => "nat_cabhh",
        (DType::F16, _) => "nat_cabhf",
        (_, DType::F16) => "nat_cabfh",
        (_, _) => "nat_cabff",
    }
}

/// Applies unbatched (`batch == 1`) channel slope `dx[t, c] = dy[t, c] * s[c]`.
#[must_use]
pub fn nat_capp(dy_dt: DType, out_dt: DType) -> KernelSpec {
    let (t, d) = (Dim::Sym("t"), Dim::Sym("d"));
    let out = Expr::mul(Expr::mat(0), Expr::load(1, Expr::Col));
    KernelSpec {
        name: ca_one(dy_dt, out_dt),
        dims: vec!["t", "d"],
        bufs: vec![
            buf("dy", dy_dt, Shape::Mat(t, d), Access::Read),
            buf("slope", DType::F32, Shape::Vec(d), Access::Read),
            buf("dx", out_dt, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(2, out)],
        },
    }
}

/// Applies batched (`batch > 1`) channel slope `dx[r, c] = dy[r, c] *
/// s[b_idx[r], c]`.
#[must_use]
pub fn nat_cbapp(dy_dt: DType, out_dt: DType) -> KernelSpec {
    let (rows, b, d) = (Dim::Sym("rows"), Dim::Sym("b"), Dim::Sym("d"));
    let s_idx = Expr::fma(Expr::load(2, Expr::Row), Expr::dim(d), Expr::Col);
    let out = Expr::mul(Expr::mat(0), Expr::load(1, s_idx));
    KernelSpec {
        name: ca_bat(dy_dt, out_dt),
        dims: vec!["rows", "b", "d"],
        bufs: vec![
            buf("dy", dy_dt, Shape::Mat(rows, d), Access::Read),
            buf("slope", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(rows), Access::Read),
            buf("dx", out_dt, Shape::Mat(rows, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: d,
            stores: vec![(3, out)],
        },
    }
}

/// Arguments for one full-rank channel-wise centered EKI pullback
/// (`emit_chan` / `emit_chanpair`).
#[derive(Clone, Copy)]
pub(crate) struct ChanArgs {
    pub batch: u32,
    pub seq: u32,
    pub width: u32,
    pub c_lam: f32,
    pub x_act: ValId,
    pub y_act: ValId,
    pub dy: ValId,
    pub b_idx: Option<ValId>,
    pub x_dt: Option<DType>,
    pub y_dt: Option<DType>,
    pub dy_dt: Option<DType>,
    pub out_dt: Option<DType>,
}

/// Lowers one full-rank channel-wise centered EKI pullback `dx = s * dy` into
/// `out_view` (`0` derivatives, `0` rank bottleneck).
pub(crate) fn emit_chan(
    ctx: LowerCtx,
    a: ChanArgs,
    out_view: baux_semantics::arena::ViewSpec,
) -> Result<(LowerCtx, ValId), String> {
    let v_bd = make_view(&[u64::from(a.batch), u64::from(a.width)], "nc_bd")?;
    let (ctx, [sx, sy, sxx, sxy, slope]) = ctx.scratch_n(BlockLayout::f32(), [v_bd; 5]);
    let (ctx, dx) = ctx.scratch_bf(a.out_dt, out_view);
    let x_dt = a.x_dt.unwrap_or(DType::F32);
    let y_dt = a.y_dt.unwrap_or(DType::F32);
    let dy_dt = a.dy_dt.unwrap_or(DType::F32);
    let out_dt = a.out_dt.unwrap_or(DType::F32);
    let ctx = ctx
        .run(
            nat_cstat(x_dt, y_dt),
            vec![("b", a.batch), ("s", a.seq), ("d", a.width)],
            vec![],
            vec![a.x_act, a.y_act],
            vec![sx, sy, sxx, sxy],
        )
        .run(
            nat_cslope(),
            vec![("b", a.batch), ("d", a.width)],
            vec![1.0 / (a.seq.max(1) as f32), a.c_lam, 1.0e-6],
            vec![sx, sy, sxx, sxy],
            vec![slope],
        );
    let ctx = if a.batch > 1 {
        let b_idx = a.b_idx.ok_or("missing b_idx for batched nat_chan")?;
        ctx.run(
            nat_cbapp(dy_dt, out_dt),
            vec![("rows", a.batch * a.seq), ("b", a.batch), ("d", a.width)],
            vec![],
            vec![a.dy, slope, b_idx],
            vec![dx],
        )
    } else {
        ctx.run(
            nat_capp(dy_dt, out_dt),
            vec![("t", a.seq), ("d", a.width)],
            vec![],
            vec![a.dy, slope],
            vec![dx],
        )
    };
    Ok((ctx, dx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::emit::{CastCache, SpecBag};
    use baux_ir::plan::{PlanBuilder, Sharding};
    use baux_ir::target::{Cpu, State};
    use baux_ir::{metal, ops, tileir};

    #[test]
    fn test_natchan() {
        let (batch, seq, d) = (2u32, 16u32, 4u32);
        let rows = batch * seq;
        let vm = make_view(&[u64::from(rows), u64::from(d)], "nc_m").unwrap();
        let vr = make_view(&[u64::from(rows)], "nc_r").unwrap();
        let (b, x) =
            PlanBuilder::new("nc_t").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, y) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, dy) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, b_idx) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let (ctx, dx) = emit_chan(
            ctx,
            ChanArgs {
                batch,
                seq,
                width: d,
                c_lam: 0.0,
                x_act: x,
                y_act: y,
                dy,
                b_idx: Some(b_idx),
                x_dt: None,
                y_dt: None,
                dy_dt: None,
                out_dt: None,
            },
            vm,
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
        let (b, out) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(super::super::emit::kstep(
                "axpby",
                s_ax,
                vec![("m", rows), ("n", d)],
                vec![1.0, 0.0, 0.0],
                vec![dx, dx],
                vec![out],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, alloc::vec::Vec::new()).unwrap();
        let slopes = [[2.0f32, -0.5, 1.5, 0.25], [-1.0, 3.0, 0.0, 0.5]];
        let bias = [100.0f32, -50.0, 17.0, -3.0];
        let mut xv = vec![0.0f32; (rows * d) as usize];
        let mut yv = vec![0.0f32; (rows * d) as usize];
        let mut dyv = vec![0.0f32; (rows * d) as usize];
        let bidx: alloc::vec::Vec<u32> = (0..rows).map(|r| r / seq).collect();
        for b_i in 0..batch as usize {
            for t in 0..seq as usize {
                for c in 0..d as usize {
                    let i = (b_i * (seq as usize) + t) * (d as usize) + c;
                    let xval = ((t as f32) - 7.5) * 0.25 + (c as f32) * 0.1;
                    xv[i] = xval;
                    yv[i] = slopes[b_i][c] * xval + bias[c];
                    dyv[i] = 0.5 * ((t + c) as f32 + 1.0);
                }
            }
        }
        st.write_f32(x, &xv).unwrap();
        st.write_f32(y, &yv).unwrap();
        st.write_f32(dy, &dyv).unwrap();
        st.write_u32(b_idx, &bidx).unwrap();
        let st = st.run().unwrap();
        let got = st.read_f32(out, (rows * d) as usize).unwrap();
        for b_i in 0..batch as usize {
            for t in 0..seq as usize {
                for c in 0..d as usize {
                    let i = (b_i * (seq as usize) + t) * (d as usize) + c;
                    let want = slopes[b_i][c] * dyv[i];
                    assert!(
                        (got[i] - want).abs() < 1.0e-3,
                        "b={b_i} t={t} c={c}: got={} want={want}",
                        got[i]
                    );
                }
            }
        }
    }
}
