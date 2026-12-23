//! Fusion tests covering `baux-bayesop` lowering kernels (`flip_gemm`,
//! `fan_fuse`, `poly_fuse`).

use alloc::vec;
use alloc::vec::Vec;

use crate::lower::emit::{SpecBag, kstep, make_view, mat_bflip, mat_flip};
use crate::lower::opt_ops;
use crate::lower::opt_sub::{alloc_poly, init_poly, poly_polar};
use ::executor::target::{Cpu, State};
use ::fuse::fuse::fuse_plan;
use ::msl::metal::emit_metal;
use ::ops::ops;
use ::plan::plan::{PlanBuilder, PlanStep, Sharding};
use ::tileir::tileir::{TileIrVersion, emit_bytecode, emit_tileir};
use ::uop::uop::KernelSpec;
use ::uop::uop::TileSchedule;
use semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

fn codegen(spec: &KernelSpec) {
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
fn test_flipgemm() {
    for batch in [1u32, 3u32] {
        let (m, n, k) = (6u32, 8u32, 4u32);
        let va = ViewSpec::contiguous(&[u64::from(batch * k), u64::from(m)], 4).unwrap();
        let vat = ViewSpec::contiguous(&[u64::from(batch * m), u64::from(k)], 4).unwrap();
        let vb = ViewSpec::contiguous(&[u64::from(batch * k), u64::from(n)], 4).unwrap();
        let vc = ViewSpec::contiguous(&[u64::from(batch * m), u64::from(n)], 4).unwrap();
        let vi = ViewSpec::contiguous(&[u64::from(batch * m)], 4).unwrap();
        let build = || {
            let (b, a) = PlanBuilder::new("flip_gemm").persistent(
                BlockLayout::f32(),
                va,
                Sharding::Replicated,
            );
            let (b, bm) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
            let (b, bidx) = b.persistent(BlockLayout::f32(), vi, Sharding::Replicated);
            let (b, c) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
            let (b, tr) = b.scratch(BlockLayout::f32(), vat, ArenaLane::Compute);
            let b = if batch == 1 {
                b.step(PlanStep::kernel(
                    "mat_flip",
                    0,
                    vec![("n", m), ("m", k)],
                    vec![],
                    vec![a],
                    vec![tr],
                    true,
                ))
            } else {
                b.step(PlanStep::kernel(
                    "mat_bflip",
                    1,
                    vec![("bn", batch * m), ("bm", batch * k), ("m", k), ("n", m)],
                    vec![],
                    vec![a, bidx],
                    vec![tr],
                    true,
                ))
            };
            let b = b.step(PlanStep::kernel(
                "bgemm_nn",
                2,
                vec![("batch", batch), ("m", m), ("n", n), ("k", k)],
                vec![1.5],
                vec![tr, bm],
                vec![c],
                true,
            ));
            (b, a, bm, bidx, c, tr)
        };
        let base = vec![
            (mat_flip(), TileSchedule::default()),
            (mat_bflip(), TileSchedule::default()),
            (
                ops::bgemm(false, false, false, TileSchedule::default()),
                TileSchedule::default(),
            ),
        ];
        let (b_ref, ar, br, ir, cr, _) = build();
        let plan_ref = b_ref.compile().unwrap();
        let (b_fus, af, bf, if_id, cf, trf) = build();
        let (fsteps, fspecs, fused_pairs) =
            fuse_plan(b_fus.steps().to_vec(), b_fus.values(), base.clone()).unwrap();
        assert_eq!(fused_pairs, 1);
        assert_eq!(fsteps.len(), 1);
        let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
        assert!(plan_fus.slot_of(trf).is_none());
        for (sp, _) in &fspecs {
            codegen(sp);
        }
        let a_in: Vec<f32> = (0..(batch * k * m) as usize)
            .map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.5)
            .collect();
        let b_in: Vec<f32> = (0..(batch * k * n) as usize)
            .map(|i| ((i * 5) % 11) as f32 * 0.1 - 0.4)
            .collect();
        let idx_in: Vec<u32> = (0..batch * m).map(|r| r / m).collect();
        let mut st_ref = State::new(Cpu, plan_ref, &base, Vec::new()).unwrap();
        st_ref.write_f32(ar, &a_in).unwrap();
        st_ref.write_f32(br, &b_in).unwrap();
        st_ref.write_u32(ir, &idx_in).unwrap();
        let want = st_ref
            .run()
            .unwrap()
            .read_f32(cr, (batch * m * n) as usize)
            .unwrap();
        let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
        st_fus.write_f32(af, &a_in).unwrap();
        st_fus.write_f32(bf, &b_in).unwrap();
        st_fus.write_u32(if_id, &idx_in).unwrap();
        let got = st_fus
            .run()
            .unwrap()
            .read_f32(cf, (batch * m * n) as usize)
            .unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "batch={batch} got={g} want={w}");
        }
    }
}

#[test]
fn test_fanfuse() {
    let (batch, side, big) = (1u32, 4u32, 6u32);
    let b_side = batch * side;
    let b_big = batch * big;
    let vm = ViewSpec::contiguous(&[u64::from(b_side), u64::from(big)], 4).unwrap();
    let vr = ViewSpec::contiguous(&[u64::from(b_side)], 4).unwrap();
    let vc = ViewSpec::contiguous(&[u64::from(b_big)], 4).unwrap();
    let vb = ViewSpec::contiguous(&[u64::from(batch)], 4).unwrap();
    let build = || {
        let (b, n_mat) =
            PlanBuilder::new("fan_pipe").persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, dr) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, dc) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, b_row) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, c_sq) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, n_w) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
        let (b, n_r) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
        let (b, n_w0) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
        let (b, n_w1) = b.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
        let (b, r_ssq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
        let (b, ssq) = b.scratch(BlockLayout::f32(), vb, ArenaLane::Compute);
        let b = b
            .step(PlanStep::kernel(
                "poly_grow",
                0,
                vec![("m", b_side), ("n", big)],
                vec![],
                vec![n_mat, dr],
                vec![n_r],
                true,
            ))
            .step(PlanStep::kernel(
                "poly_cssq",
                1,
                vec![("batch", batch), ("side", side), ("big", big)],
                vec![],
                vec![n_r],
                vec![c_sq],
                true,
            ))
            .step(PlanStep::kernel(
                "poly_gcol",
                2,
                vec![("m", b_side), ("n", big), ("batch", batch)],
                vec![],
                vec![n_r, dc, b_row],
                vec![n_w0],
                true,
            ))
            .step(PlanStep::kernel(
                "poly_grow",
                0,
                vec![("m", b_side), ("n", big)],
                vec![],
                vec![n_mat, dr],
                vec![n_w1],
                true,
            ))
            .step(PlanStep::kernel(
                "row_ssq",
                3,
                vec![("m", b_side), ("n", big)],
                vec![],
                vec![n_w1],
                vec![r_ssq],
                true,
            ))
            .step(PlanStep::kernel(
                "vec_sum",
                4,
                vec![("n", side)],
                vec![1.0],
                vec![r_ssq],
                vec![ssq],
                true,
            ))
            .step(PlanStep::kernel(
                "mat_rnorm",
                5,
                vec![("m", side), ("n", big)],
                vec![1e-6],
                vec![n_w1, ssq],
                vec![n_w],
                true,
            ));
        (b, n_mat, dr, dc, b_row, c_sq, n_w, n_r, n_w0, n_w1)
    };
    let base = vec![
        (opt_ops::poly_grow(), TileSchedule::wide_map()),
        (opt_ops::poly_cssq(), opt_ops::poly_cssq().schedule),
        (opt_ops::poly_gcol(), TileSchedule::wide_map()),
        (opt_ops::row_ssq(), TileSchedule::default()),
        (opt_ops::vec_sum(), TileSchedule::default()),
        (opt_ops::mat_rnorm(), TileSchedule::default()),
    ];
    let (b_ref, nm_r, dr_r, dc_r, br_r, cs_r, nw_r, _, _, _) = build();
    let plan_ref = b_ref.compile().unwrap();
    let (b_fus, nm_f, dr_f, dc_f, br_f, cs_f, nw_f, nr_f, _, nw1_f) = build();
    let (fsteps, fspecs, fused_pairs) =
        fuse_plan(b_fus.steps().to_vec(), b_fus.values(), base.clone()).unwrap();
    assert_eq!(fused_pairs, 2);
    assert_eq!(fsteps.len(), 5);
    let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
    assert!(plan_fus.slot_of(nr_f).is_none());
    assert!(plan_fus.slot_of(nw1_f).is_none());
    for (sp, _) in &fspecs {
        codegen(sp);
    }
    let nm_in: Vec<f32> = (0..(b_side * big) as usize)
        .map(|i| (i as f32) * 0.07 - 1.2)
        .collect();
    let dr_in: Vec<f32> = (0..b_side as usize)
        .map(|i| 0.5 + (i as f32) * 0.1)
        .collect();
    let dc_in: Vec<f32> = (0..b_big as usize)
        .map(|i| 0.8 + (i as f32) * 0.05)
        .collect();
    let br_in: Vec<u32> = (0..b_side).map(|r| r / side).collect();
    let mut st_ref = State::new(Cpu, plan_ref, &base, Vec::new()).unwrap();
    st_ref.write_f32(nm_r, &nm_in).unwrap();
    st_ref.write_f32(dr_r, &dr_in).unwrap();
    st_ref.write_f32(dc_r, &dc_in).unwrap();
    st_ref.write_u32(br_r, &br_in).unwrap();
    let st_ref = st_ref.run().unwrap();
    let want_cs = st_ref.read_f32(cs_r, b_big as usize).unwrap();
    let want_nw = st_ref.read_f32(nw_r, (b_side * big) as usize).unwrap();
    let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
    st_fus.write_f32(nm_f, &nm_in).unwrap();
    st_fus.write_f32(dr_f, &dr_in).unwrap();
    st_fus.write_f32(dc_f, &dc_in).unwrap();
    st_fus.write_u32(br_f, &br_in).unwrap();
    let st_fus = st_fus.run().unwrap();
    let got_cs = st_fus.read_f32(cs_f, b_big as usize).unwrap();
    let got_nw = st_fus.read_f32(nw_f, (b_side * big) as usize).unwrap();
    for (g, w) in got_cs
        .iter()
        .zip(&want_cs)
        .chain(got_nw.iter().zip(&want_nw))
    {
        assert!((g - w).abs() < 1e-6, "got={g} want={w}");
    }
}

#[test]
fn test_polyfuse() {
    let batch = 3u32;
    for (m, n) in [(16u32, 24u32), (24u32, 16u32)] {
        let rows = batch * m;
        let vm = make_view(&[u64::from(rows), u64::from(n)], "pf_m").unwrap();
        let v1 = make_view(&[1], "pf_1").unwrap();
        let build = || {
            let (b, pre) = PlanBuilder::new("poly_fuse").persistent(
                BlockLayout::f32(),
                vm,
                Sharding::Replicated,
            );
            let (b, gs) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
            let (b, dst) = b.persistent(BlockLayout::f32(), vm, Sharding::Replicated);
            let (b, pl) = alloc_poly(b, batch, m, n, 4, 4).unwrap();
            let (b, bag, out) = poly_polar(
                b,
                SpecBag::new(),
                TileSchedule::default(),
                None,
                m,
                n,
                pl,
                pre,
                gs,
            )
            .unwrap();
            let (bag, s_ax) = bag.def(ops::axpby());
            let b = b.step(kstep(
                "axpby",
                s_ax,
                vec![("m", rows), ("n", n)],
                vec![1.0, 0.0, 0.0],
                vec![out, out],
                vec![dst],
                true,
            ));
            (b, bag, pl, pre, gs, dst)
        };
        let (b_ref, bag_ref, pl_r, pre_r, gs_r, dst_r) = build();
        let plan_ref = b_ref.compile().unwrap();
        let (b_fus, bag_fus, pl_f, pre_f, gs_f, dst_f) = build();
        let (fsteps, fspecs, fused_pairs) =
            fuse_plan(b_fus.steps().to_vec(), b_fus.values(), bag_fus.items).unwrap();
        let plan_fus = b_fus.with_steps(fsteps).compile().unwrap();
        assert!(fused_pairs >= 4, "({m},{n}) fused_pairs={fused_pairs} < 4");
        assert!(plan_fus.steps.len() < plan_ref.steps.len());
        assert!(plan_fus.scratch_bytes() < plan_ref.scratch_bytes());
        for (sp, _) in &fspecs {
            codegen(sp);
        }
        let len = (rows * n) as usize;
        let inp: Vec<f32> = (0..len)
            .map(|i| ((i * 13 + 7) as f32 * 0.23).sin() + 0.1)
            .collect();
        let mut st_ref = State::new(Cpu, plan_ref, &bag_ref.items, Vec::new()).unwrap();
        init_poly(&mut st_ref, pl_r).unwrap();
        st_ref.write_f32(pre_r, &inp).unwrap();
        st_ref.write_f32(gs_r, &[1.0]).unwrap();
        let want = st_ref.run().unwrap().read_f32(dst_r, len).unwrap();

        let mut st_fus = State::new(Cpu, plan_fus, &fspecs, Vec::new()).unwrap();
        init_poly(&mut st_fus, pl_f).unwrap();
        st_fus.write_f32(pre_f, &inp).unwrap();
        st_fus.write_f32(gs_f, &[1.0]).unwrap();
        let got = st_fus.run().unwrap().read_f32(dst_f, len).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-5, "({m},{n}) got={g} want={w}");
        }
    }
}
