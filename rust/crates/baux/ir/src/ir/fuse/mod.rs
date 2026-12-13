//! Pure functional FBIP kernel fusion passes (`KernelSpec -> KernelSpec`).
//!
//! Eliminates intermediate global-memory round trips across producer-consumer
//! `Map`, `RowReduce`, `AxisReduce`, and `Gemm` chains by substituting producer
//! `Expr` DAGs directly into consumer stores (Tinygrad `PatternMatcher` / MLX
//! `compile/fuse.cpp` fusion discipline, zero mutable state).

mod bind;
mod expr;
mod fan;
mod flip;
mod motion;
mod pair;
mod plan;
mod rules;

pub(crate) use fan::fan_fuse;
pub use pair::{fuse_mapred, fuse_maps, fuse_reduce};
pub use plan::{fuse_plan, fuse_split, fuse_splits, fuse_variants};

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::cpu::eval_kernel;
    use crate::plan::{PlanOp, PlanStep};
    use crate::uop::{
        Access, BufParam, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, ScalarParam, Shape,
        TileSchedule, UnOp, buf,
    };

    #[test]
    fn map_parity() {
        let m = Dim::Sym("m");
        let n = Dim::Sym("n");
        let mat = Shape::Mat(m, n);
        let k1 = KernelSpec {
            name: "scale",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "tmp",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
            },
        };
        let k2 = KernelSpec {
            name: "bias_sq",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "tmp",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "b",
                    dtype: DType::F32,
                    shape: Shape::Vec(n),
                    access: Access::Read,
                },
                BufParam {
                    name: "y",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::add(Expr::mat(0), Expr::mat(1)),
                        Expr::add(Expr::mat(0), Expr::mat(1)),
                    ),
                )],
            },
        };
        let fused = fuse_maps(&k1, &k2, 1, 0, false, "scale_bias_sq").unwrap();
        assert_eq!(fused.bufs.len(), 3); // x, b, y — tmp eliminated!

        let env = [("m", 4u32), ("n", 6u32)];
        let x: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let b: Vec<f32> = (0..6).map(|i| (i as f32) * 0.1).collect();
        let mut b1 = vec![x.clone(), vec![0.0; 24]];
        eval_kernel(&k1, &env, &[1.5], &mut b1, &vec![Vec::new(); 2]).unwrap();
        let mut b2 = vec![b1[1].clone(), b.clone(), vec![0.0; 24]];
        eval_kernel(&k2, &env, &[], &mut b2, &vec![Vec::new(); 3]).unwrap();

        let mut bf = vec![x, b, vec![0.0; 24]];
        eval_kernel(&fused, &env, &[1.5], &mut bf, &vec![Vec::new(); 3]).unwrap();
        for (got, want) in bf[2].iter().zip(&b2[2]) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn reduce_parity() {
        let m = Dim::Sym("m");
        let n = Dim::Sym("n");
        let mat = Shape::Mat(m, n);
        let red = KernelSpec {
            name: "row_ss",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: m,
                cols: n,
                op: ReduceOp::Sum,
                map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
                out_buf: 1,
                post: vec![],
            },
        };
        let norm = KernelSpec {
            name: "norm",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Read,
                },
                BufParam {
                    name: "y",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "eps",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::mat(0),
                        Expr::un(UnOp::Rsqrt, Expr::add(Expr::mat(1), Expr::param(0))),
                    ),
                )],
            },
        };
        let fused = fuse_reduce(&red, &norm, 1, "rms_fused").unwrap();
        let env = [("m", 3u32), ("n", 8u32)];
        let x: Vec<f32> = (0..24).map(|i| (i as f32) * 0.3 - 1.0).collect();

        let mut br = vec![x.clone(), vec![0.0; 3]];
        eval_kernel(&red, &env, &[], &mut br, &vec![Vec::new(); 2]).unwrap();
        let mut bn = vec![x.clone(), br[1].clone(), vec![0.0; 24]];
        eval_kernel(&norm, &env, &[1e-5], &mut bn, &vec![Vec::new(); 3]).unwrap();

        let mut bf = vec![x, vec![0.0; 3], vec![0.0; 24]];
        eval_kernel(&fused, &env, &[1e-5], &mut bf, &vec![Vec::new(); 3]).unwrap();
        for (got, want) in bf[2].iter().zip(&bn[2]) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn plan_fusion() {
        use crate::plan::{PlanBuilder, Sharding};
        use crate::target::{Cpu, State};
        use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        let mat = Shape::Mat(m, n);
        // Step 0: tmp1 = x * alpha + beta (Map)
        let k_affine = KernelSpec {
            name: "affine",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "out",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![
                ScalarParam {
                    name: "a",
                    dtype: DType::F32,
                },
                ScalarParam {
                    name: "b",
                    dtype: DType::F32,
                },
            ],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::fma(Expr::mat(0), Expr::param(0), Expr::param(1)))],
            },
        };
        // Step 1: tmp2 = (tmp1 + bias) * (tmp1 + bias) * a (Map with colliding
        // scalar name `a`!)
        let k_sq = KernelSpec {
            name: "bias_sq",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "bias",
                    dtype: DType::F32,
                    shape: Shape::Vec(n),
                    access: Access::Read,
                },
                BufParam {
                    name: "out",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::mul(
                            Expr::add(Expr::mat(0), Expr::mat(1)),
                            Expr::add(Expr::mat(0), Expr::mat(1)),
                        ),
                        Expr::param(0),
                    ),
                )],
            },
        };
        // Step 2: row_ss = sum_j tmp2[i, j]^2 (RowReduce)
        let k_red = KernelSpec {
            name: "row_ss",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: m,
                cols: n,
                op: ReduceOp::Sum,
                map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
                out_buf: 1,
                post: vec![],
            },
        };
        // Step 3: y = tmp2 * rsqrt(row_ss + eps) (Map consuming RowReduce)
        let k_norm = KernelSpec {
            name: "row_norm",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "x",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Read,
                },
                BufParam {
                    name: "ss",
                    dtype: DType::F32,
                    shape: Shape::Vec(m),
                    access: Access::Read,
                },
                BufParam {
                    name: "y",
                    dtype: DType::F32,
                    shape: mat,
                    access: Access::Write,
                },
            ],
            scalars: vec![ScalarParam {
                name: "eps",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(
                    2,
                    Expr::mul(
                        Expr::mat(0),
                        Expr::un(UnOp::Rsqrt, Expr::add(Expr::mat(1), Expr::param(0))),
                    ),
                )],
            },
        };

        let (rows, cols) = (32u32, 32u32);
        let vm = ViewSpec::contiguous(&[u64::from(rows), u64::from(cols)], 4).unwrap();
        let vn = ViewSpec::contiguous(&[u64::from(cols)], 4).unwrap();
        let vr = ViewSpec::contiguous(&[u64::from(rows)], 4).unwrap();

        let build = || {
            let (b, x) = PlanBuilder::new("fuse_pipe").persistent(
                BlockLayout::f32(),
                vm,
                Sharding::Replicated,
            );
            let (b, bias) = b.persistent(BlockLayout::f32(), vn, Sharding::Replicated);
            let (b, y) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
            let (b, t1) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
            let (b, t2) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
            let (b, ss) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
            let b = b
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "affine",
                        spec_idx: 0,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![1.25, -0.5],
                    },
                    reads: vec![x],
                    writes: vec![t1],
                    lane: ArenaLane::Compute,
                    barrier: false,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "bias_sq",
                        spec_idx: 1,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![0.5],
                    },
                    reads: vec![t1, bias],
                    writes: vec![t2],
                    lane: ArenaLane::Compute,
                    barrier: true,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "row_ss",
                        spec_idx: 2,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![],
                    },
                    reads: vec![t2],
                    writes: vec![ss],
                    lane: ArenaLane::Compute,
                    barrier: true,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "row_norm",
                        spec_idx: 3,
                        dims: vec![("m", rows), ("n", cols)],
                        scalars: vec![1e-5],
                    },
                    reads: vec![t2, ss],
                    writes: vec![y],
                    lane: ArenaLane::Compute,
                    barrier: true,
                });
            (b, x, bias, y, t1)
        };

        let base_specs = vec![
            (k_affine, TileSchedule::default()),
            (k_sq, TileSchedule::default()),
            (k_red, TileSchedule::default()),
            (k_norm, TileSchedule::default()),
        ];

        // Unfused reference execution (4 steps).
        let (b_ref, xr, br, yr, t1_ref) = build();
        let plan_ref = b_ref.compile().unwrap();
        assert_eq!(plan_ref.steps.len(), 4);
        assert!(plan_ref.slot_of(t1_ref).is_some());

        // Automatic fusion: (affine + bias_sq) and (row_ss + row_norm) -> 2
        // steps!
        let (b_fus, xf, bf_id, yf, t1_fus) = build();
        let (fsteps, fspecs, fused_pairs) =
            fuse_plan(b_fus.steps().to_vec(), b_fus.values(), base_specs.clone()).unwrap();
        assert_eq!(fused_pairs, 2);
        assert_eq!(fsteps.len(), 2);
        let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
        assert!(plan_fus.slot_of(t1_fus).is_none());
        assert!(plan_fus.scratch_bytes() < plan_ref.scratch_bytes());

        let x_in: Vec<f32> = (0..(rows * cols) as usize)
            .map(|i| (i as f32) * 0.15 - 1.5)
            .collect();
        let b_in: Vec<f32> = (0..cols as usize).map(|i| (i as f32) * 0.05).collect();

        let mut st_ref = State::new(Cpu, plan_ref, &base_specs, Vec::new()).unwrap();
        st_ref.write_f32(xr, &x_in).unwrap();
        st_ref.write_f32(br, &b_in).unwrap();
        let st_ref = st_ref.run().unwrap();
        let want = st_ref.read_f32(yr, (rows * cols) as usize).unwrap();

        let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
        st_fus.write_f32(xf, &x_in).unwrap();
        st_fus.write_f32(bf_id, &b_in).unwrap();
        let st_fus = st_fus.run().unwrap();
        let got = st_fus.read_f32(yf, (rows * cols) as usize).unwrap();

        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "got={g} want={w}");
        }
    }

    #[test]
    fn variant_fusion() {
        use crate::plan::{PlanBuilder, PlanOp, Sharding};
        use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        let mat = Shape::Mat(m, n);
        let affine = KernelSpec {
            name: "affine",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("out", DType::F32, mat, Access::Write),
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
            },
        };
        let square = KernelSpec {
            name: "square",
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
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::mat(0)))],
            },
        };
        let vm = ViewSpec::contiguous(&[4, 4], 4).unwrap();
        let (b, x) =
            PlanBuilder::new("var_pipe").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, t1) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
        let (b, y) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let b = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "affine",
                    spec_idx: 0,
                    dims: vec![("m", 4), ("n", 4)],
                    scalars: vec![2.0],
                },
                reads: vec![x],
                writes: vec![t1],
                lane: ArenaLane::Compute,
                barrier: false,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "square",
                    spec_idx: 1,
                    dims: vec![("m", 4), ("n", 4)],
                    scalars: vec![],
                },
                reads: vec![t1],
                writes: vec![y],
                lane: ArenaLane::Compute,
                barrier: false,
            });
        let specs = vec![
            (affine, TileSchedule::default()),
            (square, TileSchedule::default()),
        ];
        let variants = fuse_variants(b.steps(), b.values(), &specs).unwrap();
        assert!(
            variants.len() >= 2,
            "expected unfused+fused, got {variants:?}"
        );
        assert!(
            variants.iter().any(|v| v.0.len() == 1 && v.2 >= 1),
            "expected a fully fused candidate: {variants:?}"
        );
        assert!(
            variants.iter().any(|v| v.0.len() == 2),
            "expected an unfused candidate: {variants:?}"
        );
    }

    fn codegen(spec: &KernelSpec) {
        use crate::metal::emit_metal;
        use crate::tileir::{TileIrVersion, emit_bytecode, emit_tileir};

        assert!(!emit_metal(spec).unwrap().is_empty());
        assert!(
            !emit_tileir(spec, 90, TileIrVersion::V13_3)
                .unwrap()
                .is_empty()
        );
        assert!(
            !emit_bytecode(spec, 90, TileIrVersion::V13_3)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn test_mapred() {
        use crate::plan::{PlanBuilder, Sharding};
        use crate::target::{Cpu, State};
        use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        let mat = Shape::Mat(m, n);
        let scale = KernelSpec {
            name: "scale",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("tmp", DType::F32, mat, Access::Write),
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
            },
        };
        let row_sq = KernelSpec {
            name: "row_sq",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("tmp", DType::F32, mat, Access::Read),
                buf("ss", DType::F32, Shape::Vec(m), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: m,
                cols: n,
                op: ReduceOp::Sum,
                map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
                out_buf: 1,
                post: vec![],
            },
        };
        let env = [("m", 4u32), ("n", 6u32)];
        let x: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let mut b1 = vec![x.clone(), vec![0.0; 24]];
        eval_kernel(&scale, &env, &[1.5], &mut b1, &vec![Vec::new(); 2]).unwrap();
        let mut b2 = vec![b1[1].clone(), vec![0.0; 4]];
        eval_kernel(&row_sq, &env, &[], &mut b2, &vec![Vec::new(); 2]).unwrap();
        let direct = fuse_mapred(&scale, &row_sq, 1, 0, "scale_sq").unwrap();
        assert_eq!(direct.bufs.len(), 2);
        let mut bf = vec![x.clone(), vec![0.0; 4]];
        eval_kernel(&direct, &env, &[1.5], &mut bf, &vec![Vec::new(); 2]).unwrap();
        for (g, w) in bf[1].iter().zip(&b2[1]) {
            assert!((g - w).abs() < 1e-6, "got={g} want={w}");
        }

        let vm = ViewSpec::contiguous(&[4, 6], 4).unwrap();
        let vr = ViewSpec::contiguous(&[4], 4).unwrap();
        let build = || {
            let (b, x) = PlanBuilder::new("mapred_pipe").persistent(
                BlockLayout::f32(),
                vm,
                Sharding::Replicated,
            );
            let (b, ss) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
            let (b, t1) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
            let b = b
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "scale",
                        spec_idx: 0,
                        dims: vec![("m", 4), ("n", 6)],
                        scalars: vec![1.5],
                    },
                    reads: vec![x],
                    writes: vec![t1],
                    lane: ArenaLane::Compute,
                    barrier: false,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "row_sq",
                        spec_idx: 1,
                        dims: vec![("m", 4), ("n", 6)],
                        scalars: vec![],
                    },
                    reads: vec![t1],
                    writes: vec![ss],
                    lane: ArenaLane::Compute,
                    barrier: true,
                });
            (b, x, ss, t1)
        };
        let base = vec![
            (scale.clone(), TileSchedule::default()),
            (row_sq.clone(), TileSchedule::default()),
        ];
        let (b_ref, xr, sr, _) = build();
        let plan_ref = b_ref.compile().unwrap();
        let (b_fus, xf, sf, t1f) = build();
        let (fsteps, fspecs, fused_pairs) =
            fuse_plan(b_fus.steps().to_vec(), b_fus.values(), base.clone()).unwrap();
        assert_eq!(fused_pairs, 1);
        assert_eq!(fsteps.len(), 1);
        let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
        assert!(plan_fus.slot_of(t1f).is_none());
        assert!(plan_fus.scratch_bytes() < plan_ref.scratch_bytes());
        codegen(&fspecs[fspecs.len() - 1].0);

        let mut st_ref = State::new(Cpu, plan_ref, &base, Vec::new()).unwrap();
        st_ref.write_f32(xr, &x).unwrap();
        let st_ref = st_ref.run().unwrap();
        let want = st_ref.read_f32(sr, 4).unwrap();
        let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
        st_fus.write_f32(xf, &x).unwrap();
        let st_fus = st_fus.run().unwrap();
        let got = st_fus.read_f32(sf, 4).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "got={g} want={w}");
        }
    }

    #[test]
    fn test_mapax() {
        use crate::plan::{PlanBuilder, Sharding};
        use crate::target::{Cpu, State};
        use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

        let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
        let mat = Shape::Mat(m, n);
        let (ob, os, og) = (Dim::Sym("b"), Dim::Sym("s"), Dim::Sym("g"));
        let scale = KernelSpec {
            name: "scale",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, mat, Access::Read),
                buf("tmp", DType::F32, mat, Access::Write),
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: m,
                cols: n,
                stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
            },
        };
        let axis = KernelSpec {
            name: "axis_sq",
            dims: vec!["b", "s", "g"],
            bufs: vec![
                buf(
                    "tmp",
                    DType::F32,
                    Shape::BatchedMat(ob, os, og),
                    Access::Read,
                ),
                buf("w", DType::F32, Shape::Vec(og), Access::Read),
                buf("out", DType::F32, Shape::Mat(ob, og), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::AxisReduce {
                outer: ob,
                reduce: os,
                inner: og,
                ops: vec![ReduceOp::Sum],
                map_in: vec![Expr::mul(
                    Expr::mul(Expr::mat(0), Expr::mat(0)),
                    Expr::mat(1),
                )],
                out_bufs: vec![2],
            },
        };
        let vx = ViewSpec::contiguous(&[8, 6], 4).unwrap();
        let vw = ViewSpec::contiguous(&[6], 4).unwrap();
        let vo = ViewSpec::contiguous(&[2, 6], 4).unwrap();
        let build = || {
            let (b, x) = PlanBuilder::new("mapax_pipe").persistent(
                BlockLayout::f32(),
                vx,
                Sharding::Replicated,
            );
            let (b, w) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
            let (b, out) = b.persistent(BlockLayout::f32(), vo, Sharding::Replicated);
            let (b, t1) = b.scratch(BlockLayout::f32(), vx, ArenaLane::Compute);
            let b = b
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "scale",
                        spec_idx: 0,
                        dims: vec![("m", 8), ("n", 6)],
                        scalars: vec![1.25],
                    },
                    reads: vec![x],
                    writes: vec![t1],
                    lane: ArenaLane::Compute,
                    barrier: false,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "axis_sq",
                        spec_idx: 1,
                        dims: vec![("b", 2), ("s", 4), ("g", 6)],
                        scalars: vec![],
                    },
                    reads: vec![t1, w],
                    writes: vec![out],
                    lane: ArenaLane::Compute,
                    barrier: true,
                });
            (b, x, w, out, t1)
        };
        let base = vec![
            (scale.clone(), TileSchedule::default()),
            (axis.clone(), TileSchedule::default()),
        ];
        let (b_ref, xr, wr, or, _) = build();
        let plan_ref = b_ref.compile().unwrap();
        let (b_fus, xf, wf, of, t1f) = build();
        let (fsteps, fspecs, fused_pairs) =
            fuse_plan(b_fus.steps().to_vec(), b_fus.values(), base.clone()).unwrap();
        assert_eq!(fused_pairs, 1);
        assert_eq!(fsteps.len(), 1);
        let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
        assert!(plan_fus.slot_of(t1f).is_none());
        codegen(&fspecs[fspecs.len() - 1].0);

        let x_in: Vec<f32> = (0..48).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let w_in: Vec<f32> = (0..6).map(|i| (i as f32) * 0.2 - 0.5).collect();
        let mut st_ref = State::new(Cpu, plan_ref, &base, Vec::new()).unwrap();
        st_ref.write_f32(xr, &x_in).unwrap();
        st_ref.write_f32(wr, &w_in).unwrap();
        let st_ref = st_ref.run().unwrap();
        let want = st_ref.read_f32(or, 12).unwrap();
        let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
        st_fus.write_f32(xf, &x_in).unwrap();
        st_fus.write_f32(wf, &w_in).unwrap();
        let st_fus = st_fus.run().unwrap();
        let got = st_fus.read_f32(of, 12).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "got={g} want={w}");
        }
    }

    #[test]
    fn test_gemmepi() {
        use crate::plan::{PlanBuilder, Sharding};
        use crate::target::{Cpu, State};
        use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

        let (b, m, n, k) = (Dim::Sym("b"), Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("k"));
        let gemm = KernelSpec {
            name: "bmm",
            dims: vec!["b", "m", "n", "k"],
            bufs: vec![
                buf("a", DType::F32, Shape::BatchedMat(b, m, k), Access::Read),
                buf("bm", DType::F32, Shape::BatchedMat(b, k, n), Access::Read),
                buf("c", DType::F32, Shape::BatchedMat(b, m, n), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Gemm {
                m,
                n,
                k,
                batch: b,
                trans_a: false,
                trans_b: false,
                accum: false,
                a_buf: 0,
                b_buf: 1,
                c_buf: 2,
                alpha_param: None,
                epilogue: None,
            },
        };
        let (rows, cols) = (Dim::Sym("rows"), Dim::Sym("cols"));
        let axpby = KernelSpec {
            name: "axpby",
            dims: vec!["rows", "cols"],
            bufs: vec![
                buf("c", DType::F32, Shape::Mat(rows, cols), Access::Read),
                buf("res", DType::F32, Shape::Mat(rows, cols), Access::Read),
                buf("y", DType::F32, Shape::Mat(rows, cols), Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows,
                cols,
                stores: vec![(
                    2,
                    Expr::sub(
                        Expr::mul(Expr::c(1.0), Expr::mat(1)),
                        Expr::mul(Expr::c(1.0), Expr::mat(0)),
                    ),
                )],
            },
        };
        let va = ViewSpec::contiguous(&[96], 4).unwrap();
        let vb = ViewSpec::contiguous(&[144], 4).unwrap();
        let vy = ViewSpec::contiguous(&[288], 4).unwrap();
        let build = || {
            let (pb, a) = PlanBuilder::new("gemmepi_pipe").persistent(
                BlockLayout::f32(),
                va,
                Sharding::Replicated,
            );
            let (pb, bm) = pb.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
            let (pb, res) = pb.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
            let (pb, y) = pb.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
            let (pb, t) = pb.scratch(BlockLayout::f32(), vy, ArenaLane::Compute);
            let pb = pb
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "bmm",
                        spec_idx: 0,
                        dims: vec![("b", 3), ("m", 8), ("n", 12), ("k", 4)],
                        scalars: vec![],
                    },
                    reads: vec![a, bm],
                    writes: vec![t],
                    lane: ArenaLane::Compute,
                    barrier: false,
                })
                .step(PlanStep {
                    op: PlanOp::Kernel {
                        name: "axpby",
                        spec_idx: 1,
                        dims: vec![("rows", 24), ("cols", 12)],
                        scalars: vec![],
                    },
                    reads: vec![t, res],
                    writes: vec![y],
                    lane: ArenaLane::Compute,
                    barrier: true,
                });
            (pb, a, bm, res, y, t)
        };
        let base = vec![
            (gemm.clone(), TileSchedule::default()),
            (axpby.clone(), TileSchedule::default()),
        ];
        let (b_ref, ar, br, rr, yr, _) = build();
        let plan_ref = b_ref.compile().unwrap();
        let (b_fus, af, bf, rf, yf, tf) = build();
        let (fsteps, fspecs, fused_pairs) =
            fuse_plan(b_fus.steps().to_vec(), b_fus.values(), base.clone()).unwrap();
        assert_eq!(fused_pairs, 1);
        assert_eq!(fsteps.len(), 1);
        let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
        assert!(plan_fus.slot_of(tf).is_none());
        codegen(&fspecs[fspecs.len() - 1].0);

        let a_in: Vec<f32> = (0..96).map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5).collect();
        let b_in: Vec<f32> = (0..144)
            .map(|i| ((i * 5) % 13) as f32 * 0.1 - 0.6)
            .collect();
        let r_in: Vec<f32> = (0..288).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let mut st_ref = State::new(Cpu, plan_ref, &base, Vec::new()).unwrap();
        st_ref.write_f32(ar, &a_in).unwrap();
        st_ref.write_f32(br, &b_in).unwrap();
        st_ref.write_f32(rr, &r_in).unwrap();
        let st_ref = st_ref.run().unwrap();
        let want = st_ref.read_f32(yr, 288).unwrap();
        let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
        st_fus.write_f32(af, &a_in).unwrap();
        st_fus.write_f32(bf, &b_in).unwrap();
        st_fus.write_f32(rf, &r_in).unwrap();
        let st_fus = st_fus.run().unwrap();
        let got = st_fus.read_f32(yf, 288).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "got={g} want={w}");
        }
    }

    #[test]
    fn test_gemmalias() {
        use crate::ops;
        use crate::plan::{PlanBuilder, Sharding};
        use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

        let vm = ViewSpec::contiguous(&[4, 4], 4).unwrap();
        let (b, x) =
            PlanBuilder::new("gemm_alias").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, y) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, tmp) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
        let (b, x_out) = b.linear(x).unwrap();
        let b = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "bgemm_nn",
                    spec_idx: 0,
                    dims: vec![("batch", 1), ("m", 4), ("n", 4), ("k", 4)],
                    scalars: vec![1.0],
                },
                reads: vec![x, y],
                writes: vec![tmp],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: "axpby",
                    spec_idx: 1,
                    dims: vec![("m", 4), ("n", 4)],
                    scalars: vec![1.0, 1.0, 0.0],
                },
                reads: vec![tmp, x],
                writes: vec![x_out],
                lane: ArenaLane::Compute,
                barrier: true,
            });
        let base = vec![
            (
                ops::bgemm(false, false, false, TileSchedule::default()),
                TileSchedule::default(),
            ),
            (ops::axpby(), TileSchedule::default()),
        ];
        let (fsteps, _, fused_pairs) = fuse_plan(b.steps().to_vec(), b.values(), base).unwrap();
        assert_eq!(fused_pairs, 0);
        assert_eq!(fsteps.len(), 2);
    }
}
