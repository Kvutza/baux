//! Joint 2-input per-channel centered EKI (`emit_chanjoint`): solves the exact
//! closed-form `2 x 2` OLS system `y_c ~ a_c * x1_c + b_c * x2_c + bias_c` per
//! channel (`O(T d)` FLOPs, `0` derivatives, full rank), pulls `dx1 = a * dy`
//! and `dx2 = b * dy` with zero confounding between `x1` and `x2`, and emits
//! the exact orthogonal residual `err = y - (a * x1 + b * x2 + bias)` so
//! secondary modulation pathways (`raw`, `hres`, cross-stream mixing) see zero
//! variance contamination from the dominant residual highway.

use alloc::string::String;
use alloc::vec;

use super::nat_capp;
use crate::lower::emit::{LowerCtx, make_view};
use ::plan::plan::ValId;
use ::uop::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf, sp,
};
use semantics::arena::{BlockLayout, ViewSpec};

/// Pass 1 of joint `2 x 2` channel stats: `(sum_x1, sum_x2, sum_y, sum_x1x1)`.
#[must_use]
pub fn nat_jone(st_dt: DType) -> KernelSpec {
    let (one, s, d) = (Dim::Lit(1), Dim::Sym("s"), Dim::Sym("d"));
    let (x1, x2, y) = (Expr::buf(0), Expr::buf(1), Expr::buf(2));
    let name = match st_dt {
        DType::Bf16 => "nat_j1bf",
        DType::F16 => "nat_j1h16",
        _ => "nat_j1f32",
    };
    KernelSpec {
        name,
        dims: vec!["s", "d"],
        bufs: vec![
            buf("x1", st_dt, Shape::BatchedMat(one, s, d), Access::Read),
            buf("x2", DType::F32, Shape::BatchedMat(one, s, d), Access::Read),
            buf("y", st_dt, Shape::BatchedMat(one, s, d), Access::Read),
            buf("s1", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("s2", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("sy", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("s11", DType::F32, Shape::Mat(one, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: one,
            reduce: s,
            inner: d,
            ops: vec![ReduceOp::Sum; 4],
            map_in: vec![x1.clone(), x2, y, Expr::mul(x1.clone(), x1)],
            out_bufs: vec![3, 4, 5, 6],
        },
    }
}

/// Pass 2 of joint `2 x 2` channel stats: `(sum_x2x2, sum_x1x2, sum_x1y,
/// sum_x2y)`.
#[must_use]
pub fn nat_jtwo(st_dt: DType) -> KernelSpec {
    let (one, s, d) = (Dim::Lit(1), Dim::Sym("s"), Dim::Sym("d"));
    let (x1, x2, y) = (Expr::buf(0), Expr::buf(1), Expr::buf(2));
    let name = match st_dt {
        DType::Bf16 => "nat_j2bf",
        DType::F16 => "nat_j2h16",
        _ => "nat_j2f32",
    };
    KernelSpec {
        name,
        dims: vec!["s", "d"],
        bufs: vec![
            buf("x1", st_dt, Shape::BatchedMat(one, s, d), Access::Read),
            buf("x2", DType::F32, Shape::BatchedMat(one, s, d), Access::Read),
            buf("y", st_dt, Shape::BatchedMat(one, s, d), Access::Read),
            buf("s22", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("s12", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("s1y", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("s2y", DType::F32, Shape::Mat(one, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: one,
            reduce: s,
            inner: d,
            ops: vec![ReduceOp::Sum; 4],
            map_in: vec![
                Expr::mul(x2.clone(), x2.clone()),
                Expr::mul(x1.clone(), x2.clone()),
                Expr::mul(x1, y.clone()),
                Expr::mul(x2, y),
            ],
            out_bufs: vec![3, 4, 5, 6],
        },
    }
}

fn jvar(idx: usize, inv_n: &Expr, mean: &Expr) -> Expr {
    Expr::max(
        Expr::sub(
            Expr::mul(Expr::mat(idx), inv_n.clone()),
            Expr::mul(mean.clone(), mean.clone()),
        ),
        Expr::c(0.0),
    )
}

fn jcov(idx: usize, inv_n: &Expr, ma: &Expr, mb: &Expr) -> Expr {
    Expr::sub(
        Expr::mul(Expr::mat(idx), inv_n.clone()),
        Expr::mul(ma.clone(), mb.clone()),
    )
}

fn jridge(v: &Expr, c_lam: &Expr, eps: &Expr) -> Expr {
    Expr::add(
        v.clone(),
        Expr::fma(
            c_lam.clone(),
            Expr::max(v.clone(), Expr::c(1.0e-4)),
            eps.clone(),
        ),
    )
}

fn jcramer(v: [Expr; 3], cov: [Expr; 2], m: [Expr; 3]) -> [Expr; 3] {
    let [v11, v22, v12] = v;
    let [c1y, c2y] = cov;
    let [m1, m2, my] = m;
    let (c_lam, eps) = (Expr::Param(1), Expr::Param(2));
    let a11 = jridge(&v11, &c_lam, &eps);
    let a22 = jridge(&v22, &c_lam, &eps);
    let det = Expr::max(
        Expr::sub(
            Expr::mul(a11.clone(), a22.clone()),
            Expr::mul(v12.clone(), v12.clone()),
        ),
        Expr::c(1.0e-12),
    );
    let ra = Expr::div(
        Expr::sub(
            Expr::mul(a22, c1y.clone()),
            Expr::mul(v12.clone(), c2y.clone()),
        ),
        det.clone(),
    );
    let rb = Expr::div(Expr::sub(Expr::mul(a11, c2y), Expr::mul(v12, c1y)), det);
    let sa = Expr::sel(Expr::sub(v11, eps.clone()), ra, Expr::c(0.0));
    let sb = Expr::sel(Expr::sub(v22, eps), rb, Expr::c(0.0));
    let bias = Expr::sub(
        my,
        Expr::add(Expr::mul(sa.clone(), m1), Expr::mul(sb.clone(), m2)),
    );
    [sa, sb, bias]
}

/// Exact per-channel `2 x 2` Cramér solve `(a_slope, b_slope, bias)` for
/// `y_c ~ a_c * x1_c + b_c * x2_c + bias_c` with relative ridge `c_lam`.
#[must_use]
pub fn nat_jsolve() -> KernelSpec {
    let (one, d) = (Dim::Lit(1), Dim::Sym("d"));
    let inv_n = Expr::Param(0);
    let m1 = Expr::mul(Expr::mat(0), inv_n.clone());
    let m2 = Expr::mul(Expr::mat(1), inv_n.clone());
    let my = Expr::mul(Expr::mat(2), inv_n.clone());
    let v11 = jvar(3, &inv_n, &m1);
    let v22 = jvar(4, &inv_n, &m2);
    let v12 = jcov(5, &inv_n, &m1, &m2);
    let c1y = jcov(6, &inv_n, &m1, &my);
    let c2y = jcov(7, &inv_n, &m2, &my);
    let [sa, sb, bias] = jcramer([v11, v22, v12], [c1y, c2y], [m1, m2, my]);
    KernelSpec {
        name: "nat_jsolve",
        dims: vec!["d"],
        bufs: vec![
            buf("s1", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("s2", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("sy", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("s11", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("s22", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("s12", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("s1y", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("s2y", DType::F32, Shape::Mat(one, d), Access::Read),
            buf("sa", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("sb", DType::F32, Shape::Mat(one, d), Access::Write),
            buf("bias", DType::F32, Shape::Mat(one, d), Access::Write),
        ],
        scalars: vec![sp("inv_n"), sp("c_lam"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: one,
            cols: d,
            stores: vec![(8, sa), (9, sb), (10, bias)],
        },
    }
}

/// Computes orthogonalized residual `err = y - (sa * x1 + sb * x2 + bias)`.
#[must_use]
pub fn nat_jres(st_dt: DType) -> KernelSpec {
    let (t, d) = (Dim::Sym("t"), Dim::Sym("d"));
    let fit = Expr::add(
        Expr::fma(
            Expr::load(3, Expr::Col),
            Expr::mat(0),
            Expr::mul(Expr::load(4, Expr::Col), Expr::mat(1)),
        ),
        Expr::load(5, Expr::Col),
    );
    let err = Expr::sub(Expr::mat(2), fit);
    let name = match st_dt {
        DType::Bf16 => "nat_jrbf",
        DType::F16 => "nat_jrh16",
        _ => "nat_jrf32",
    };
    KernelSpec {
        name,
        dims: vec!["t", "d"],
        bufs: vec![
            buf("x1", st_dt, Shape::Mat(t, d), Access::Read),
            buf("x2", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("y", st_dt, Shape::Mat(t, d), Access::Read),
            buf("sa", DType::F32, Shape::Vec(d), Access::Read),
            buf("sb", DType::F32, Shape::Vec(d), Access::Read),
            buf("bias", DType::F32, Shape::Vec(d), Access::Read),
            buf("err", DType::F32, Shape::Mat(t, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: d,
            stores: vec![(6, err)],
        },
    }
}

/// Arguments for [`emit_chanjoint`].
#[derive(Clone, Copy)]
pub struct JointArgs {
    pub seq: u32,
    pub width: u32,
    pub c_lam: f32,
    pub x1: ValId,
    pub x2: ValId,
    pub y: ValId,
    pub dy: ValId,
    pub st_dt: Option<DType>,
}

/// Solves joint `2 x 2` channel EKI `y ~ sa * x1 + sb * x2 + bias` and returns
/// `(dx1, dx2, err)` with zero confounding between `x1` and `x2`.
pub fn emit_chanjoint(
    ctx: LowerCtx,
    a: JointArgs,
    out_view: ViewSpec,
) -> Result<(LowerCtx, [ValId; 3]), String> {
    let st_dt = a.st_dt.unwrap_or(DType::F32);
    let v_d = make_view(&[1, u64::from(a.width)], "nj_d")?;
    let (ctx, [s1, s2, sy, s11, s22, s12, s1y, s2y]) = ctx.scratch_n(BlockLayout::f32(), [v_d; 8]);
    let (ctx, [sa, sb, bias]) = ctx.scratch_n(BlockLayout::f32(), [v_d; 3]);
    let (ctx, [dx1, dx2, err]) = ctx.scratch_n(BlockLayout::f32(), [out_view; 3]);
    let ctx = ctx
        .run(
            nat_jone(st_dt),
            vec![("s", a.seq), ("d", a.width)],
            vec![],
            vec![a.x1, a.x2, a.y],
            vec![s1, s2, sy, s11],
        )
        .run(
            nat_jtwo(st_dt),
            vec![("s", a.seq), ("d", a.width)],
            vec![],
            vec![a.x1, a.x2, a.y],
            vec![s22, s12, s1y, s2y],
        )
        .run(
            nat_jsolve(),
            vec![("d", a.width)],
            vec![1.0 / (a.seq.max(1) as f32), a.c_lam, 1.0e-6],
            vec![s1, s2, sy, s11, s22, s12, s1y, s2y],
            vec![sa, sb, bias],
        )
        .run(
            nat_jres(st_dt),
            vec![("t", a.seq), ("d", a.width)],
            vec![],
            vec![a.x1, a.x2, a.y, sa, sb, bias],
            vec![err],
        )
        .run(
            nat_capp(st_dt, DType::F32),
            vec![("t", a.seq), ("d", a.width)],
            vec![],
            vec![a.dy, sa],
            vec![dx1],
        )
        .run(
            nat_capp(st_dt, DType::F32),
            vec![("t", a.seq), ("d", a.width)],
            vec![],
            vec![a.dy, sb],
            vec![dx2],
        );
    Ok((ctx, [dx1, dx2, err]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::emit::{CastCache, SpecBag, kstep};
    use ::executor::target::{Cpu, State};
    use ::msl::metal;
    use ::ops::ops;
    use ::plan::plan::{PlanBuilder, Sharding};
    use ::tileir::tileir;

    #[test]
    fn test_natjoint() {
        let (seq, d) = (32u32, 4u32);
        let vm = make_view(&[u64::from(seq), u64::from(d)], "tj_m").unwrap();
        let (b, x1) =
            PlanBuilder::new("nj_t").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, x2) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, y) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, dy) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let ctx = LowerCtx::new(
            b,
            SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let (ctx, [dx1, dx2, err]) = emit_chanjoint(
            ctx,
            JointArgs {
                seq,
                width: d,
                c_lam: 0.0,
                x1,
                x2,
                y,
                dy,
                st_dt: None,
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
        let (b, o1) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, o2) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, oe) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(kstep(
                "ax1",
                s_ax,
                vec![("m", seq), ("n", d)],
                vec![1.0, 0.0, 0.0],
                vec![dx1, dx1],
                vec![o1],
                true,
            ))
            .step(kstep(
                "ax2",
                s_ax,
                vec![("m", seq), ("n", d)],
                vec![1.0, 0.0, 0.0],
                vec![dx2, dx2],
                vec![o2],
                true,
            ))
            .step(kstep(
                "axe",
                s_ax,
                vec![("m", seq), ("n", d)],
                vec![1.0, 0.0, 0.0],
                vec![err, err],
                vec![oe],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, alloc::vec::Vec::new()).unwrap();
        // Correlated x1 (scale 1.0) and tiny x2 (scale 0.05) plus affine bias:
        // joint 2x2 OLS must recover exact a_c and b_c with zero residual err!
        let a_true = [0.9f32, 0.75, 1.1, 0.8];
        let b_true = [0.5f32, 1.2, 0.3, 0.8];
        let mut v1 = vec![0.0f32; (seq * d) as usize];
        let mut v2 = vec![0.0f32; (seq * d) as usize];
        let mut vy = vec![0.0f32; (seq * d) as usize];
        let mut vdy = vec![0.0f32; (seq * d) as usize];
        for t in 0..seq as usize {
            for c in 0..d as usize {
                let i = t * (d as usize) + c;
                let a = ((t as f32) - 15.5) * 0.1;
                let n = if (t * 3 + c) % 4 < 2 { 0.05 } else { -0.05 };
                let x2v = 0.04 * a + n;
                v1[i] = a;
                v2[i] = x2v;
                vy[i] = a_true[c] * a + b_true[c] * x2v + 12.0;
                vdy[i] = 1.0;
            }
        }
        st.write_f32(x1, &v1).unwrap();
        st.write_f32(x2, &v2).unwrap();
        st.write_f32(y, &vy).unwrap();
        st.write_f32(dy, &vdy).unwrap();
        let st = st.run().unwrap();
        let g1 = st.read_f32(o1, (seq * d) as usize).unwrap();
        let g2 = st.read_f32(o2, (seq * d) as usize).unwrap();
        let ge = st.read_f32(oe, (seq * d) as usize).unwrap();
        for c in 0..d as usize {
            assert!((g1[c] - a_true[c]).abs() < 1.0e-3, "g1[{c}]={}", g1[c]);
            assert!((g2[c] - b_true[c]).abs() < 2.0e-3, "g2[{c}]={}", g2[c]);
        }
        assert!(ge.iter().all(|v| v.abs() < 1.0e-3), "residual not zeroed");
    }
}
