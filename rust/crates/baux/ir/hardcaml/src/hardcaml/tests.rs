#![allow(unused_imports)]
use super::super::uop::{BinOp, Dim, Expr, KernelSpec, Pattern, ReduceOp, UnOp};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::super::uop::{Access, BufParam, DType, ScalarParam, Shape, TileSchedule};
use super::*;
use alloc::boxed::Box;
use alloc::vec;

fn param(name: &'static str, access: Access) -> BufParam {
    BufParam {
        name,
        dtype: DType::F32,
        shape: Shape::Vec(Dim::Sym("n")),
        access,
    }
}

fn spec(pattern: Pattern) -> KernelSpec {
    KernelSpec {
        name: "k-test",
        dims: vec!["n"],
        bufs: vec![
            param("x", Access::Read),
            param("y", Access::Read),
            param("z", Access::Write),
        ],
        scalars: vec![ScalarParam {
            name: "alpha",
            dtype: DType::F32,
        }],
        schedule: TileSchedule::default(),
        pattern,
    }
}

const CFG: RtlConfig = RtlConfig {
    bits: 16,
    frac_bits: 8,
    lanes: 4,
    pipeline: true,
};

fn common(src: &str) {
    assert!(src.contains("open Hardcaml"));
    assert!(src.contains("Circuit.create_exn ~name"));
    assert!(src.contains(
            "let verilog () =\n  Rtl.create Verilog [ create () ] |> Rtl.full_hierarchy |> Rope.to_string"
        ));
}

#[test]
fn map() {
    let e = Expr::max(
        Expr::mul(Expr::buf(0), Expr::buf(1)),
        Expr::un(UnOp::Abs, Expr::sub(Expr::buf(0), Expr::c(0.5))),
    );
    let s = spec(Pattern::Map {
        rows: Dim::Lit(1),
        cols: Dim::Sym("n"),
        stores: vec![(2, e)],
    });
    let src = emit_hardcaml(&s, &[("n", 64)], CFG).unwrap();
    common(&src);
    assert!(src.contains("*+") && src.contains("~by:8") && src.contains("negate"));
    assert!(src.contains("of_signed_int ~width:16 (128)"));
    assert!(src.contains("reg spec ~enable:valid") && src.contains("out_z_3"));
    assert!(src.contains("let name = \"k_test\""));
}

#[test]
fn reduce() {
    let s = spec(Pattern::RowReduce {
        rows: Dim::Lit(1),
        cols: Dim::Sym("n"),
        op: ReduceOp::Sum,
        map_in: Expr::mul(Expr::buf(0), Expr::buf(0)),
        out_buf: 2,
        post: vec![(2, Expr::Un(UnOp::Neg, Box::new(Expr::RedVal)))],
    });
    let src = emit_hardcaml(&s, &[("n", 64)], CFG).unwrap();
    common(&src);
    assert!(src.contains("reg_fb spec ~enable:valid ~width ~f:"));
    assert!(src.contains("let width = 22 in"));
    assert!(src.contains("output \"valid_out\" (reg spec (valid &: last))"));
    assert!(src.contains("balanced ( +: )"));
    assert!(emit_hardcaml(&s, &[], CFG).is_err());
}

#[test]
fn dot() {
    let s = spec(Pattern::Gemm {
        m: Dim::Lit(2),
        n: Dim::Lit(2),
        k: Dim::Sym("n"),
        batch: Dim::Lit(1),
        trans_a: false,
        trans_b: false,
        accum: false,
        a_buf: 0,
        b_buf: 1,
        c_buf: 2,
        alpha_param: Some(0),
        epilogue: None,
    });
    let src = emit_hardcaml(&s, &[("n", 64)], CFG).unwrap();
    common(&src);
    assert!(src.contains("let width = 38 in"));
    assert!(src.contains("a3 *+ b3") && src.contains("p_alpha"));
}

#[test]
fn reject() {
    let e = Expr::un(UnOp::Exp, Expr::buf(0));
    let s = spec(Pattern::Map {
        rows: Dim::Lit(1),
        cols: Dim::Lit(1),
        stores: vec![(2, e)],
    });
    assert!(emit_hardcaml(&s, &[], CFG).is_err());
    let bad = RtlConfig { bits: 2, ..CFG };
    assert!(emit_hardcaml(&s, &[], bad).is_err());
}
