//! Multi-target kernel IR, fusion, scheduling, synthesis, plans, and backend
//! lowering.

extern crate alloc;

pub use ::implpool::implpool;
pub mod ir {
    pub use ::belief::belief;
    pub use ::bo::bo;
    pub use ::cpu::cpu;
    pub use ::decode::decode;
    pub use ::egraph::egraph;
    pub use ::fuse::fuse;
    pub use ::hardcaml::hardcaml;
    pub use ::hlo::hlo;
    pub use ::krig::krig;
    pub use ::layout::layout;
    pub use ::msl::metal;
    pub use ::ops::ops;
    pub use ::schedule::schedule;
    pub use ::synth::synth;
    pub use ::tileir::tileir;
    pub use ::tiles::tile;
    pub use ::uop::uop;

    pub use ::uop::uop::{
        Access, AttnMask, BinOp, BufParam, DType, Dim, Expr, FpMode, GemmOp, KernelSpec, MhcOp,
        OpHint, Pattern, PrecisionContract, Program, ReduceOp, ScalarParam, Shape, TileSchedule,
        UnOp, buf, sp,
    };
}
pub use ::executor::target;
pub use ::plan::plan;

pub use ::implpool::implpool::{ImplEntry, ImplPool};
pub use ir::{
    Access, AttnMask, BinOp, BufParam, DType, Dim, Expr, FpMode, GemmOp, KernelSpec, MhcOp, OpHint,
    Pattern, PrecisionContract, Program, ReduceOp, ScalarParam, Shape, TileSchedule, UnOp, belief,
    bo, buf, cpu, decode, egraph, fuse, hardcaml, hlo, krig, layout, metal, ops, schedule, sp,
    synth, tile, tileir, uop,
};

// Exercise all backends together without a reverse edge from the kernel types.
#[cfg(test)]
mod conformance {
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::cpu::{emit_rust, eval_kernel};
    use crate::hardcaml::{RtlConfig, emit_hardcaml};
    use crate::hlo::emit_hlo;
    use crate::metal::emit_metal;
    use crate::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_bytecode};
    use crate::uop::*;

    #[test]
    fn test_let() {
        let m = Dim::Sym("m");
        let n = Dim::Sym("n");
        let mat = Shape::Mat(m, n);

        // Unbound Var rejected by validate().
        let bad = KernelSpec {
            name: "bad_var",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("y", DType::F32, mat, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::add(Expr::mat(0), Expr::var(7)))],
            },
        };
        assert!(bad.validate().is_err());

        // Self-reference inside Let rhs rejected unless outer bound.
        let bad_rhs = KernelSpec {
            name: "bad_rhs",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("y", DType::F32, mat, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::let_in(0, Expr::var(0), Expr::var(0)))],
            },
        };
        assert!(bad_rhs.validate().is_err());

        // Nested Let + shadowing + multi-use shared subexpression:
        // let v0 = x + 1.5 in
        //   let v1 = v0 * v0 in
        //     (let v0 = v1 + 0.5 in v0 * v0) + v0
        let shared = Expr::let_in(
            0,
            Expr::add(Expr::mat(0), Expr::c(1.5)),
            Expr::let_in(
                1,
                Expr::mul(Expr::var(0), Expr::var(0)),
                Expr::add(
                    Expr::let_in(
                        0,
                        Expr::add(Expr::var(1), Expr::c(0.5)),
                        Expr::mul(Expr::var(0), Expr::var(0)),
                    ),
                    Expr::var(0),
                ),
            ),
        );
        let spec = KernelSpec {
            name: "let_poly",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("y", DType::F32, mat, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, shared)],
            },
        };
        spec.validate().unwrap();

        // 1. CPU reference execution.
        let env = [("m", 4u32), ("n", 4u32)];
        let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let mut bufs = vec![x.clone(), vec![0.0; 16]];
        eval_kernel(&spec, &env, &[], &mut bufs, &vec![Vec::new(); 2]).unwrap();
        for (&xi, &yi) in x.iter().zip(&bufs[1]) {
            let v0 = xi + 1.5;
            let v1 = v0 * v0;
            let inner = v1 + 0.5;
            let want = inner * inner + v0;
            assert!((yi - want).abs() < 1e-5, "xi={xi} got={yi} want={want}");
        }

        // 2. Rust emission.
        let rs = emit_rust(&spec).unwrap();
        assert!(rs.contains("let lv_0: f32 = "));
        assert!(rs.contains("let lv_1: f32 = "));

        // 3. Metal 4 MSL emission (egraph keeps multi-use _v0 and _v1, inlining
        //    single-use v0*v0).
        let msl = emit_metal(&spec).unwrap();
        assert!(msl.contains("const float _v0 = "), "msl:\n{msl}");
        assert!(
            msl.contains("const float _v1 = ((_v0 * _v0) + 0.5f);"),
            "msl:\n{msl}"
        );
        assert!(msl.contains("(_v0 + (_v1 * _v1))"), "msl:\n{msl}");

        // 4. StableHLO MLIR emission (%let_0, %let_1, %let_0_1 reused).
        let hlo = emit_hlo(&spec, &env).unwrap();
        assert!(hlo.contains("%let_0 = "), "hlo:\n{hlo}");
        assert!(hlo.contains("%let_1 = "), "hlo:\n{hlo}");
        assert!(hlo.contains("%let_0_1 = "), "hlo:\n{hlo}");
        assert!(hlo.contains("%let_0, %let_0"), "hlo:\n{hlo}");

        // 5. CUDA TileIR binary bytecode emission.
        let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
        assert_eq!(&bc[..8], &TILEIR_MAGIC);
        assert!(decode_header(&bc).is_ok());

        // 6. Hardcaml OCaml RTL emission.
        let cfg = RtlConfig {
            bits: 16,
            frac_bits: 8,
            lanes: 2,
            pipeline: false,
        };
        let ml = emit_hardcaml(&spec, &env, cfg).unwrap();
        assert!(ml.contains("let v0 = "), "ml:\n{ml}");
        assert!(ml.contains("let v1 = "), "ml:\n{ml}");
    }
}
