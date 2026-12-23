use alloc::vec;
use alloc::vec::Vec;

use super::*;
use crate::cpu::eval_kernel;
use crate::uop::{Access, DType, Dim, Shape, TileSchedule, UnOp, buf, sp};

#[test]
fn egraph_rewrites() {
    // (x * 1.0 + 0.0) / sqrt(y) + z -> Fma(x, rsqrt(y), z)
    let x = Expr::buf(0);
    let y = Expr::buf(1);
    let z = Expr::buf(2);
    let raw = Expr::add(
        Expr::div(
            Expr::add(
                Expr::mul(x.clone(), Expr::ConstF32(1.0)),
                Expr::ConstF32(0.0),
            ),
            Expr::un(UnOp::Sqrt, y.clone()),
        ),
        z.clone(),
    );
    let exact = opt_expr(&raw);
    assert!(
        !matches!(exact, Expr::Fma(_, _, _)),
        "exact contract must not introduce Fma, got {exact:?}"
    );
    let relaxed = PrecisionContract {
        relax_fp: true,
        split_k: false,
    };
    let opt = expr_opt(&raw, relaxed);
    assert!(
        matches!(opt, Expr::Fma(_, _, _)),
        "expected Fma, got {opt:?}"
    );

    // Verify numerical agreement on CPU evaluator
    let make_spec = |body: Expr| KernelSpec {
        name: "eg_test",
        dims: vec!["N"],
        bufs: vec![
            buf("x", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Read),
            buf("y", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Read),
            buf("z", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Read),
            buf("o", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Write),
        ],
        scalars: vec![sp("unused")],
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Sym("N"),
            stores: vec![(3, body)],
        },
        schedule: TileSchedule::default(),
    };
    let x_v = [1.5f32, -2.0, 0.25, 4.0];
    let y_v = [4.0f32, 9.0, 16.0, 0.25];
    let z_v = [0.5f32, 1.0, -3.0, 2.0];
    let mut raw_bufs = [x_v.to_vec(), y_v.to_vec(), z_v.to_vec(), vec![0.0f32; 4]];
    let mut opt_bufs = [x_v.to_vec(), y_v.to_vec(), z_v.to_vec(), vec![0.0f32; 4]];
    let s_raw = make_spec(raw);
    let s_opt = kernel_opt(&s_raw, relaxed);
    let empty_u32: [Vec<u32>; 4] = Default::default();
    eval_kernel(&s_raw, &[("N", 4)], &[0.0], &mut raw_bufs, &empty_u32).unwrap();
    eval_kernel(&s_opt, &[("N", 4)], &[0.0], &mut opt_bufs, &empty_u32).unwrap();
    for i in 0..4 {
        assert!(
            (raw_bufs[3][i] - opt_bufs[3][i]).abs() < 1e-6,
            "mismatch at {i}: {} vs {}",
            raw_bufs[3][i],
            opt_bufs[3][i]
        );
    }
}

#[test]
fn test_exactzero() {
    let x = Expr::buf(0);
    let mul0 = Expr::mul(x.clone(), Expr::ConstF32(0.0));
    let subself = Expr::sub(x.clone(), x);
    assert_eq!(opt_expr(&mul0), mul0);
    assert_eq!(opt_expr(&subself), subself);
    let relaxed = PrecisionContract {
        relax_fp: true,
        split_k: false,
    };
    assert_eq!(expr_opt(&mul0, relaxed), Expr::ConstF32(0.0));
    assert_eq!(expr_opt(&subself, relaxed), Expr::ConstF32(0.0));
}

#[test]
fn egraph_cse() {
    // Common subexpression `exp(buf0)` used 3 times must be hoisted into
    // Expr::Let.
    let e = Expr::un(UnOp::Exp, Expr::buf(0));
    let raw = Expr::div(
        e.clone(),
        Expr::add(e.clone(), Expr::mul(e, Expr::ConstF32(2.0))),
    );
    let opt = opt_expr(&raw);
    assert!(
        matches!(opt, Expr::Let(_, _, _)),
        "expected Let hoisting, got {opt:?}"
    );
}
