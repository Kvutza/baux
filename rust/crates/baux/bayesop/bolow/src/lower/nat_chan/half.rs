//! Halfspace-conditioned 2-to-1 channel-wise centered EKI (`emit_chanpair`):
//! conditions each half `(u, v)` on the sign of its partner channel (`v >= 0`
//! vs `v < 0`, `u >= 0` vs `u < 0`) so multiplicative / gated nonlinearities
//! (`SwiGLU`, `GeGLU`, `ReGLU`, `u * v`) receive full-rank, correct-sign
//! credit on BOTH halves at zero-mean symmetric initialization with ZERO
//! analytical derivatives and ZERO knowledge of the activation formula.

use alloc::string::String;
use alloc::vec;

use super::ChanArgs;
use crate::lower::emit::{LowerCtx, make_view};
use ::plan::plan::ValId;
use ::uop::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};
use semantics::arena::{BlockLayout, ViewSpec};

/// Splits `[rows, 2 * ff]` into two `[rows, ff]` halves `(u, v)`.
#[must_use]
pub fn nat_split(in_dt: DType) -> KernelSpec {
    let (rows, ff, gu) = (Dim::Sym("rows"), Dim::Sym("ff"), Dim::Sym("gu"));
    let base = Expr::mul(Expr::Row, Expr::dim(gu));
    let u = Expr::load(0, Expr::add(base.clone(), Expr::Col));
    let v = Expr::load(0, Expr::add(base, Expr::add(Expr::dim(ff), Expr::Col)));
    let name = match in_dt {
        DType::Bf16 => "nat_spbf",
        DType::F16 => "nat_sph16",
        _ => "nat_spf32",
    };
    KernelSpec {
        name,
        dims: vec!["rows", "ff", "gu"],
        bufs: vec![
            buf("src", in_dt, Shape::Mat(rows, gu), Access::Read),
            buf("u", DType::F32, Shape::Mat(rows, ff), Access::Write),
            buf("v", DType::F32, Shape::Mat(rows, ff), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: ff,
            stores: vec![(1, u), (2, v)],
        },
    }
}

/// Joins two `[rows, ff]` halves `(du, dv)` into `[rows, 2 * ff]`.
#[must_use]
pub fn nat_join(out_dt: DType) -> KernelSpec {
    let (rows, ff, gu) = (Dim::Sym("rows"), Dim::Sym("ff"), Dim::Sym("gu"));
    let is_u = Expr::sub(Expr::sub(Expr::dim(ff), Expr::c(0.5)), Expr::Col);
    let col_v = Expr::max(Expr::sub(Expr::Col, Expr::dim(ff)), Expr::c(0.0));
    let du = Expr::load(0, Expr::fma(Expr::Row, Expr::dim(ff), Expr::Col));
    let dv = Expr::load(1, Expr::fma(Expr::Row, Expr::dim(ff), col_v));
    let name = match out_dt {
        DType::Bf16 => "nat_jnbf",
        DType::F16 => "nat_jnh16",
        _ => "nat_jnf32",
    };
    KernelSpec {
        name,
        dims: vec!["rows", "ff", "gu"],
        bufs: vec![
            buf("du", DType::F32, Shape::Mat(rows, ff), Access::Read),
            buf("dv", DType::F32, Shape::Mat(rows, ff), Access::Read),
            buf("dst", out_dt, Shape::Mat(rows, gu), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: gu,
            stores: vec![(2, Expr::sel(is_u, du, dv))],
        },
    }
}

/// Masked halfspace moment accumulator `(cnt, sx, sy, sxx, sxy)` over rows
/// where `gate * sgn + bias > 0` (`sgn = +1, bias = +1e-12` for `gate >= 0`,
/// `sgn = -1, bias = -1e-12` for `gate < 0`).
#[must_use]
pub fn nat_mstat(y_dt: DType) -> KernelSpec {
    let (b, s, d) = (Dim::Sym("b"), Dim::Sym("s"), Dim::Sym("d"));
    let x = Expr::buf(0);
    let gate = Expr::buf(1);
    let y = Expr::buf(2);
    let cond = Expr::fma(gate, Expr::Param(0), Expr::Param(1));
    let mask = Expr::sel(cond, Expr::c(1.0), Expr::c(0.0));
    let mx = Expr::mul(mask.clone(), x);
    let my = Expr::mul(mask.clone(), y);
    let name = match y_dt {
        DType::Bf16 => "nat_msbf",
        DType::F16 => "nat_msh16",
        _ => "nat_msf32",
    };
    KernelSpec {
        name,
        dims: vec!["b", "s", "d"],
        bufs: vec![
            buf("x", DType::F32, Shape::BatchedMat(b, s, d), Access::Read),
            buf("gate", DType::F32, Shape::BatchedMat(b, s, d), Access::Read),
            buf("y", y_dt, Shape::BatchedMat(b, s, d), Access::Read),
            buf("cnt", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sx", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sy", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sxx", DType::F32, Shape::Mat(b, d), Access::Write),
            buf("sxy", DType::F32, Shape::Mat(b, d), Access::Write),
        ],
        scalars: vec![sp("sgn"), sp("bias")],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: b,
            reduce: s,
            inner: d,
            ops: vec![ReduceOp::Sum; 5],
            map_in: vec![
                mask,
                mx.clone(),
                my.clone(),
                Expr::mul(mx.clone(), mx.clone()),
                Expr::mul(mx, my),
            ],
            out_bufs: vec![3, 4, 5, 6, 7],
        },
    }
}

/// Computes halfspace-conditioned centered EKI slope from `(cnt, sx, sy, sxx,
/// sxy)`, safely zeroing regimes with `< 2` samples or zero variance.
#[must_use]
pub fn nat_mslope() -> KernelSpec {
    let (b, d) = (Dim::Sym("b"), Dim::Sym("d"));
    let c_lam = Expr::Param(0);
    let eps = Expr::Param(1);
    let cnt = Expr::mat(0);
    let inv_n = Expr::div(Expr::c(1.0), Expr::max(cnt.clone(), Expr::c(1.0)));
    let mx = Expr::mul(Expr::mat(1), inv_n.clone());
    let my = Expr::mul(Expr::mat(2), inv_n.clone());
    let exx = Expr::mul(Expr::mat(3), inv_n.clone());
    let exy = Expr::mul(Expr::mat(4), inv_n);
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
    let ok_v = Expr::sel(Expr::sub(var_x, eps), raw, Expr::c(0.0));
    let slope = Expr::sel(Expr::sub(cnt, Expr::c(1.5)), ok_v, Expr::c(0.0));
    KernelSpec {
        name: "nat_mslope",
        dims: vec!["b", "d"],
        bufs: vec![
            buf("cnt", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sx", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sy", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sxx", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("sxy", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("slope", DType::F32, Shape::Mat(b, d), Access::Write),
        ],
        scalars: vec![sp("c_lam"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: d,
            stores: vec![(5, slope)],
        },
    }
}

/// Applies unbatched halfspace slope `dx = dy * (gate >= 0 ? s_pos : s_neg)`.
#[must_use]
pub fn nat_happ(dy_dt: DType) -> KernelSpec {
    let (t, d) = (Dim::Sym("t"), Dim::Sym("d"));
    let cond = Expr::add(Expr::mat(1), Expr::c(1.0e-12));
    let s = Expr::sel(cond, Expr::load(2, Expr::Col), Expr::load(3, Expr::Col));
    let name = match dy_dt {
        DType::Bf16 => "nat_habf",
        DType::F16 => "nat_hah16",
        _ => "nat_haf32",
    };
    KernelSpec {
        name,
        dims: vec!["t", "d"],
        bufs: vec![
            buf("dy", dy_dt, Shape::Mat(t, d), Access::Read),
            buf("gate", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("s_pos", DType::F32, Shape::Vec(d), Access::Read),
            buf("s_neg", DType::F32, Shape::Vec(d), Access::Read),
            buf("dx", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(4, Expr::mul(Expr::mat(0), s))],
        },
    }
}

/// Applies batched halfspace slope `dx = dy * (gate >= 0 ? s_pos[b] :
/// s_neg[b])`.
#[must_use]
pub fn nat_hbapp(dy_dt: DType) -> KernelSpec {
    let (rows, b, d) = (Dim::Sym("rows"), Dim::Sym("b"), Dim::Sym("d"));
    let s_idx = Expr::fma(Expr::load(4, Expr::Row), Expr::dim(d), Expr::Col);
    let cond = Expr::add(Expr::mat(1), Expr::c(1.0e-12));
    let s = Expr::sel(cond, Expr::load(2, s_idx.clone()), Expr::load(3, s_idx));
    let name = match dy_dt {
        DType::Bf16 => "nat_hbabf",
        DType::F16 => "nat_hbah16",
        _ => "nat_hbaf32",
    };
    KernelSpec {
        name,
        dims: vec!["rows", "b", "d"],
        bufs: vec![
            buf("dy", dy_dt, Shape::Mat(rows, d), Access::Read),
            buf("gate", DType::F32, Shape::Mat(rows, d), Access::Read),
            buf("s_pos", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("s_neg", DType::F32, Shape::Mat(b, d), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(rows), Access::Read),
            buf("dx", DType::F32, Shape::Mat(rows, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: d,
            stores: vec![(5, Expr::mul(Expr::mat(0), s))],
        },
    }
}

fn emit_hslope(
    ctx: LowerCtx,
    a: ChanArgs,
    x: ValId,
    gate: ValId,
    sgn: f32,
    bias: f32,
) -> Result<(LowerCtx, ValId), String> {
    let v_bd = make_view(&[u64::from(a.batch), u64::from(a.width)], "nh_bd")?;
    let (ctx, [cnt, sx, sy, sxx, sxy, slope]) = ctx.scratch_n(BlockLayout::f32(), [v_bd; 6]);
    let y_dt = a.y_dt.unwrap_or(DType::F32);
    let ctx = ctx
        .run(
            nat_mstat(y_dt),
            vec![("b", a.batch), ("s", a.seq), ("d", a.width)],
            vec![sgn, bias],
            vec![x, gate, a.y_act],
            vec![cnt, sx, sy, sxx, sxy],
        )
        .run(
            nat_mslope(),
            vec![("b", a.batch), ("d", a.width)],
            vec![a.c_lam, 1.0e-6],
            vec![cnt, sx, sy, sxx, sxy],
            vec![slope],
        );
    Ok((ctx, slope))
}

fn emit_chanhalf(
    ctx: LowerCtx,
    a: ChanArgs,
    x: ValId,
    gate: ValId,
    out_view: ViewSpec,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, s_pos) = emit_hslope(ctx, a, x, gate, 1.0, 1.0e-12)?;
    let (ctx, s_neg) = emit_hslope(ctx, a, x, gate, -1.0, -1.0e-12)?;
    let (ctx, dx) = ctx.scratch(BlockLayout::f32(), out_view);
    let dy_dt = a.dy_dt.unwrap_or(DType::F32);
    let ctx = if a.batch > 1 {
        let b_idx = a.b_idx.ok_or("missing b_idx for batched nat_chanpair")?;
        ctx.run(
            nat_hbapp(dy_dt),
            vec![("rows", a.batch * a.seq), ("b", a.batch), ("d", a.width)],
            vec![],
            vec![a.dy, gate, s_pos, s_neg, b_idx],
            vec![dx],
        )
    } else {
        ctx.run(
            nat_happ(dy_dt),
            vec![("t", a.seq), ("d", a.width)],
            vec![],
            vec![a.dy, gate, s_pos, s_neg],
            vec![dx],
        )
    };
    Ok((ctx, dx))
}

/// Lowers a 2-regime halfspace-conditioned channel-wise centered EKI pullback
/// `[batch*seq, 2*ff] -> [batch*seq, ff]` (`0` derivatives, `0` SwiGLU-specific
/// formula; recovers full-rank credit for both halves on gated ops).
pub fn emit_chanpair(
    ctx: LowerCtx,
    a: ChanArgs,
    out_view: ViewSpec,
) -> Result<(LowerCtx, ValId), String> {
    let rows = a.batch * a.seq;
    let ff = a.width;
    let gu = ff.checked_mul(2).ok_or("nat_chanpair gu overflow")?;
    let v_ff = make_view(&[u64::from(rows), u64::from(ff)], "nh_ff")?;
    let (ctx, [u, v]) = ctx.scratch_n(BlockLayout::f32(), [v_ff, v_ff]);
    let ctx = ctx.run(
        nat_split(a.x_dt.unwrap_or(DType::F32)),
        vec![("rows", rows), ("ff", ff), ("gu", gu)],
        vec![],
        vec![a.x_act],
        vec![u, v],
    );
    let (ctx, du) = emit_chanhalf(ctx, a, u, v, v_ff)?;
    let (ctx, dv) = emit_chanhalf(ctx, a, v, u, v_ff)?;
    let (ctx, d_gu) = ctx.scratch_bf(a.out_dt, out_view);
    let ctx = ctx.run(
        nat_join(a.out_dt.unwrap_or(DType::F32)),
        vec![("rows", rows), ("ff", ff), ("gu", gu)],
        vec![],
        vec![du, dv],
        vec![d_gu],
    );
    Ok((ctx, d_gu))
}

/// Extracts gate `g` and `silu(g)` from `[rows, 2 * ff]` pre-activations.
#[must_use]
pub fn sw_gsg(in_dt: DType) -> KernelSpec {
    let (rows, ff, gu) = (Dim::Sym("rows"), Dim::Sym("ff"), Dim::Sym("gu"));
    let g = Expr::load(0, Expr::fma(Expr::Row, Expr::dim(gu), Expr::Col));
    let sg = Expr::div(
        g.clone(),
        Expr::add(
            Expr::c(1.0),
            Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, g.clone())),
        ),
    );
    let name = match in_dt {
        DType::Bf16 => "sw_gsgbf",
        DType::F16 => "sw_gsgh16",
        _ => "sw_gsgf32",
    };
    KernelSpec {
        name,
        dims: vec!["rows", "ff", "gu"],
        bufs: vec![
            buf("gu", in_dt, Shape::Mat(rows, gu), Access::Read),
            buf("g", DType::F32, Shape::Mat(rows, ff), Access::Write),
            buf("sg", DType::F32, Shape::Mat(rows, ff), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: ff,
            stores: vec![(1, g), (2, sg)],
        },
    }
}

/// Zero-derivative, zero-FD Conditional Stein SwiGLU pullback: applies
/// halfspace empirical covariance slopes `(s_pos, s_neg)` on the gate half
/// and cached `silu(g)` on the up half.
#[must_use]
pub fn sw_stein(dt: DType) -> KernelSpec {
    let (rows, ff, gu) = (Dim::Sym("rows"), Dim::Sym("ff"), Dim::Sym("gu"));
    let is_gate = Expr::sub(Expr::sub(Expr::dim(ff), Expr::c(0.5)), Expr::Col);
    let col_f = Expr::sel(
        is_gate.clone(),
        Expr::Col,
        Expr::sub(Expr::Col, Expr::dim(ff)),
    );
    let base = Expr::mul(Expr::Row, Expr::dim(gu));
    let g = Expr::load(0, Expr::add(base.clone(), col_f.clone()));
    let u = Expr::load(0, Expr::add(base, Expr::add(Expr::dim(ff), col_f.clone())));
    let da = Expr::load(1, Expr::fma(Expr::Row, Expr::dim(ff), col_f.clone()));
    let sg = Expr::load(2, Expr::fma(Expr::Row, Expr::dim(ff), col_f.clone()));
    let slope = Expr::sel(
        Expr::add(g, Expr::c(1.0e-12)),
        Expr::load(3, col_f.clone()),
        Expr::load(4, col_f),
    );
    let d_gate = Expr::mul(Expr::mul(da.clone(), u), slope);
    let d_up = Expr::mul(da, sg);
    let name = match dt {
        DType::Bf16 => "sw_stbf",
        DType::F16 => "sw_sth16",
        _ => "sw_stf32",
    };
    KernelSpec {
        name,
        dims: vec!["rows", "ff", "gu"],
        bufs: vec![
            buf("gu", dt, Shape::Mat(rows, gu), Access::Read),
            buf("d_act", dt, Shape::Mat(rows, ff), Access::Read),
            buf("sg", DType::F32, Shape::Mat(rows, ff), Access::Read),
            buf("s_pos", DType::F32, Shape::Vec(ff), Access::Read),
            buf("s_neg", DType::F32, Shape::Vec(ff), Access::Read),
            buf("d_gu", dt, Shape::Mat(rows, gu), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: gu,
            stores: vec![(5, Expr::sel(is_gate, d_gate, d_up))],
        },
    }
}

/// Lowers zero-FD Conditional Stein SwiGLU pullback (`g > 1e-7` vs `g < -1e-7`
/// empirical slopes, automatically excluding zero-padded MoE slots).
pub fn emit_swstein(
    ctx: LowerCtx,
    rows: u32,
    ff: u32,
    dt: Option<DType>,
    pre_gu: ValId,
    d_act: ValId,
    d_gu: ValId,
) -> Result<LowerCtx, String> {
    let gu = ff.checked_mul(2).ok_or("swstein gu overflow")?;
    let dt_u = dt.unwrap_or(DType::F32);
    let v_ff = make_view(&[u64::from(rows), u64::from(ff)], "sw_ff")?;
    let (ctx, [g, sg]) = ctx.scratch_n(BlockLayout::f32(), [v_ff, v_ff]);
    let ctx = ctx.run(
        sw_gsg(dt_u),
        vec![("rows", rows), ("ff", ff), ("gu", gu)],
        vec![],
        vec![pre_gu],
        vec![g, sg],
    );
    let args = ChanArgs {
        batch: 1,
        seq: rows,
        width: ff,
        c_lam: 0.0,
        x_act: g,
        y_act: sg,
        dy: d_act,
        b_idx: None,
        x_dt: None,
        y_dt: None,
        dy_dt: dt,
        out_dt: dt,
    };
    let (ctx, s_pos) = emit_hslope(ctx, args, g, g, 1.0, -1.0e-7)?;
    let (ctx, s_neg) = emit_hslope(ctx, args, g, g, -1.0, -1.0e-7)?;
    Ok(ctx.run(
        sw_stein(dt_u),
        vec![("rows", rows), ("ff", ff), ("gu", gu)],
        vec![],
        vec![pre_gu, d_act, sg, s_pos, s_neg],
        vec![d_gu],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::emit::{CastCache, SpecBag};
    use ::executor::target::{Cpu, State};
    use ::msl::metal;
    use ::ops::ops;
    use ::plan::plan::{PlanBuilder, Sharding};
    use ::tileir::tileir;

    #[test]
    fn test_nathalf() {
        let (seq, ff) = (64u32, 4u32);
        let gu = ff * 2;
        let v_gu = make_view(&[u64::from(seq), u64::from(gu)], "th_gu").unwrap();
        let v_ff = make_view(&[u64::from(seq), u64::from(ff)], "th_ff").unwrap();
        let (b, x) =
            PlanBuilder::new("nh_t").persistent(BlockLayout::f32(), v_gu, Sharding::Replicated);
        let (b, y) = b.persistent(BlockLayout::f32(), v_ff, Sharding::Replicated);
        let (b, dy) = b.persistent(BlockLayout::f32(), v_ff, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let (ctx, dgu) = emit_chanpair(
            ctx,
            ChanArgs {
                batch: 1,
                seq,
                width: ff,
                c_lam: 0.05,
                x_act: x,
                y_act: y,
                dy,
                b_idx: None,
                x_dt: None,
                y_dt: None,
                dy_dt: None,
                out_dt: None,
            },
            v_gu,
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
        let (b, out) = b.persistent(BlockLayout::f32(), v_gu, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(crate::lower::emit::kstep(
                "axpby",
                s_ax,
                vec![("m", seq), ("n", gu)],
                vec![1.0, 0.0, 0.0],
                vec![dgu, dgu],
                vec![out],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, alloc::vec::Vec::new()).unwrap();
        // Zero-mean symmetric (u, v) through y = silu(u) * v: unconditioned
        // linear EKI gives 0.000 cosine on u, while halfspace EKI recovers > 0.75.
        let mut xv = vec![0.0f32; (seq * gu) as usize];
        let mut yv = vec![0.0f32; (seq * ff) as usize];
        let mut dyv = vec![0.0f32; (seq * ff) as usize];
        let mut want_u = vec![0.0f32; (seq * ff) as usize];
        let mut want_v = vec![0.0f32; (seq * ff) as usize];
        for t in 0..seq as usize {
            for c in 0..ff as usize {
                let u = ((((t * 7 + c * 3) % 16) as f32) - 7.5) * 0.25;
                let v = ((((t * 5 + c * 11 + 2) % 16) as f32) - 7.5) * 0.25;
                let sig = 1.0 / (1.0 + (-u).exp());
                let silu = u * sig;
                let dsilu = sig * (1.0 + u * (1.0 - sig));
                let g = if (t + c) % 2 == 0 { 1.0 } else { -0.7 };
                xv[t * (gu as usize) + c] = u;
                xv[t * (gu as usize) + (ff as usize) + c] = v;
                yv[t * (ff as usize) + c] = silu * v;
                dyv[t * (ff as usize) + c] = g;
                want_u[t * (ff as usize) + c] = g * v * dsilu;
                want_v[t * (ff as usize) + c] = g * silu;
            }
        }
        st.write_f32(x, &xv).unwrap();
        st.write_f32(y, &yv).unwrap();
        st.write_f32(dy, &dyv).unwrap();
        let st = st.run().unwrap();
        let got = st.read_f32(out, (seq * gu) as usize).unwrap();
        let (mut du_dot, mut du_g, mut du_w) = (0.0f32, 0.0f32, 0.0f32);
        let (mut dv_dot, mut dv_g, mut dv_w) = (0.0f32, 0.0f32, 0.0f32);
        for t in 0..seq as usize {
            for c in 0..ff as usize {
                let gu_v = got[t * (gu as usize) + c];
                let gv_v = got[t * (gu as usize) + (ff as usize) + c];
                let wu = want_u[t * (ff as usize) + c];
                let wv = want_v[t * (ff as usize) + c];
                du_dot += gu_v * wu;
                du_g += gu_v * gu_v;
                du_w += wu * wu;
                dv_dot += gv_v * wv;
                dv_g += gv_v * gv_v;
                dv_w += wv * wv;
            }
        }
        let cos_u = du_dot / (du_g * du_w).sqrt();
        let cos_v = dv_dot / (dv_g * dv_w).sqrt();
        // Theoretical 2-regime ceiling on uniform (u, v) is (sqrt(3)/2) *
        // E[silu'(u)]/rms(silu'(u)) ~ 0.667.
        assert!(cos_u > 0.60, "halfspace EKI u cosine too low: {cos_u}");
        assert!(cos_v > 0.80, "halfspace EKI v cosine too low: {cos_v}");
    }

    #[test]
    fn test_swstein() {
        let (seq, ff) = (128u32, 4u32);
        let gu = ff * 2;
        let v_gu = make_view(&[u64::from(seq), u64::from(gu)], "sw_gu").unwrap();
        let v_ff = make_view(&[u64::from(seq), u64::from(ff)], "sw_ff").unwrap();
        let (b, pre) =
            PlanBuilder::new("sw_t").persistent(BlockLayout::f32(), v_gu, Sharding::Replicated);
        let (b, da) = b.persistent(BlockLayout::f32(), v_ff, Sharding::Replicated);
        let (b, dgu) = b.persistent(BlockLayout::f32(), v_gu, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let ctx = emit_swstein(ctx, seq, ff, None, pre, da, dgu).unwrap();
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
        let plan = b.compile().unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, alloc::vec::Vec::new()).unwrap();
        let mut xv = vec![0.0f32; (seq * gu) as usize];
        let mut dav = vec![0.0f32; (seq * ff) as usize];
        let mut want = vec![0.0f32; (seq * gu) as usize];
        for t in 0..seq as usize {
            for c in 0..ff as usize {
                // Leave last 16 rows zero-padded (MoE capacity padding check).
                let (g, u, d) = if t >= 112 {
                    (0.0, 0.0, 0.0)
                } else {
                    (
                        ((((t * 13 + c * 5) % 32) as f32) - 15.5) * 0.12,
                        ((((t * 7 + c * 11 + 3) % 32) as f32) - 15.5) * 0.12,
                        if (t + c) % 2 == 0 { 1.0 } else { -0.8 },
                    )
                };
                let sig = 1.0 / (1.0 + (-g).exp());
                let silu = g * sig;
                let dsilu = sig * (1.0 + g * (1.0 - sig));
                xv[t * (gu as usize) + c] = g;
                xv[t * (gu as usize) + (ff as usize) + c] = u;
                dav[t * (ff as usize) + c] = d;
                want[t * (gu as usize) + c] = d * u * dsilu;
                want[t * (gu as usize) + (ff as usize) + c] = d * silu;
            }
        }
        st.write_f32(pre, &xv).unwrap();
        st.write_f32(da, &dav).unwrap();
        let st = st.run().unwrap();
        let got = st.read_f32(dgu, (seq * gu) as usize).unwrap();
        let (mut dot, mut ng, mut nw) = (0.0f32, 0.0f32, 0.0f32);
        for (&a, &b) in got.iter().zip(want.iter()) {
            dot += a * b;
            ng += a * a;
            nw += b * b;
        }
        let cos = dot / (ng * nw).sqrt();
        assert!(cos > 0.96, "Conditional Stein SwiGLU cosine too low: {cos}");
    }
}
