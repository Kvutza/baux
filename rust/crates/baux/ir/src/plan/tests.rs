#![allow(unused_imports)]
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_semantics::arena::{
    ARENA_ALIGN, ArenaLane, ArenaPlan, ArenaSlot, BlockLayout, LiveSpan, SpecBits, ViewSpec,
    anchor_size,
};
use baux_semantics::hazard::{Access as HazardAccess, flush as hazard_flush};

use super::*;
use baux_semantics::memory::overlaps;

fn kernel_step(
    name: &'static str,
    spec_idx: usize,
    reads: Vec<ValId>,
    writes: Vec<ValId>,
    barrier: bool,
) -> PlanStep {
    PlanStep {
        op: PlanOp::Kernel {
            name,
            spec_idx,
            dims: vec![("m", 4096)],
            scalars: vec![1.0],
        },
        reads,
        writes,
        lane: ArenaLane::Compute,
        barrier,
    }
}

#[test]
fn plan_linearity() {
    let view = ViewSpec::contiguous(&[1024, 512], 2).unwrap();
    let bytes = BlockLayout::f16().total_bytes(1024 * 512).unwrap();

    // 1. Valid single-use linear chain across barrier epochs.
    let (b, p0) =
        PlanBuilder::new("linear_ok").persistent(BlockLayout::f16(), view, Sharding::Replicated);
    let (b, p1) = b.linear(p0).unwrap();
    let (b, p2) = b.linear(p1).unwrap();
    let b = b
        .step(kernel_step("update_a", 0, vec![p0], vec![p1], false))
        .step(kernel_step("update_b", 1, vec![p1], vec![p2], true));
    let plan = b.compile().unwrap();
    assert_eq!(plan.persistent_bytes, bytes);
    assert_eq!(plan.values[p1.0 as usize].epoch, 0);
    assert_eq!(plan.values[p2.0 as usize].epoch, 1);
    assert_eq!(plan.slot_of(p0), None);
    assert_eq!(plan.slot_of(p1), None);

    // 2. Double-consume of p0 rejected.
    let (b, p0) = PlanBuilder::new("double_linear").persistent(
        BlockLayout::f16(),
        view,
        Sharding::Replicated,
    );
    let (b, p1) = b.linear(p0).unwrap();
    let (b, p2) = b.linear(p0).unwrap();
    let b = b
        .step(kernel_step("first", 0, vec![p0], vec![p1], false))
        .step(kernel_step("second", 1, vec![p0], vec![p2], true));
    assert!(b.compile().is_err());

    // 3. Post-update read of consumed p0 rejected even after a barrier.
    let (b, p0) =
        PlanBuilder::new("use_after").persistent(BlockLayout::f16(), view, Sharding::Replicated);
    let (b, p1) = b.linear(p0).unwrap();
    let (b, s0) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
    let b = b
        .step(kernel_step("update", 0, vec![p0], vec![p1], false))
        .step(kernel_step("stale_read", 1, vec![p0], vec![s0], true));
    assert!(b.compile().is_err());

    // 4. Same-epoch hazard on persistent root without barrier rejected.
    let (b, p0) =
        PlanBuilder::new("no_barrier").persistent(BlockLayout::f16(), view, Sharding::Replicated);
    let (b, p1) = b.linear(p0).unwrap();
    let (b, s0) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
    let b = b
        .step(kernel_step("write_p1", 0, vec![p0], vec![p1], false))
        .step(kernel_step("read_p1", 1, vec![p1], vec![s0], false));
    assert!(b.compile().is_err());

    // 5. Linear successor of scratch and unwritten scratch reads rejected.
    let (b, s0) =
        PlanBuilder::new("bad_scratch").scratch(BlockLayout::f16(), view, ArenaLane::Compute);
    assert!(b.clone().linear(s0).is_err());
    let (b, out) = b.persistent(BlockLayout::f16(), view, Sharding::Replicated);
    let b = b.step(kernel_step("read_uninit", 0, vec![s0], vec![out], false));
    assert!(b.compile().is_err());
}

#[test]
fn plan_tlsf() {
    let mib = 1024u64 * 1024;
    let v_small = ViewSpec::contiguous(&[4096, 1024], 2).unwrap(); // 8 MiB
    let v_wide = ViewSpec::contiguous(&[4096, 2048], 2).unwrap(); // 16 MiB

    let (b, x) = PlanBuilder::new("transformer_6").persistent(
        BlockLayout::f16(),
        v_small,
        Sharding::Replicated,
    );
    let (b, out) = b.persistent(BlockLayout::f16(), v_small, Sharding::Replicated);
    let (b, s_rms) = b.scratch(BlockLayout::f16(), v_small, ArenaLane::Compute);
    let (b, s_gemm) = b.scratch(BlockLayout::f16(), v_wide, ArenaLane::Compute);
    let (b, s_res) = b.scratch(BlockLayout::f16(), v_small, ArenaLane::Compute);
    let (b, s_attn) = b.scratch(BlockLayout::f16(), v_wide, ArenaLane::Compute);
    let (b, s_moe) = b.scratch(BlockLayout::f16(), v_small, ArenaLane::Compute);

    let b = b
        .step(kernel_step("rms", 0, vec![x], vec![s_rms], false))
        .step(kernel_step("gemm", 1, vec![s_rms], vec![s_gemm], true))
        .step(kernel_step(
            "residual",
            2,
            vec![x, s_gemm],
            vec![s_res],
            true,
        ))
        .step(kernel_step("attn", 3, vec![s_res], vec![s_attn], true))
        .step(kernel_step("moe", 4, vec![s_attn], vec![s_moe], true))
        .step(kernel_step("head", 5, vec![s_moe], vec![out], true));

    let plan = b.compile().unwrap();
    assert_eq!(plan.steps.len(), 6);
    assert_eq!(plan.step_keys.len(), 6);
    assert_eq!(plan.persistent_bytes, 16 * mib);
    assert_eq!(plan.arena.raw_bytes, 56 * mib);
    assert_eq!(plan.scratch_bytes(), 24 * mib);
    assert!(
        plan.arena.reuse_ratio() > 1.5,
        "reuse_ratio={}",
        plan.arena.reuse_ratio()
    );

    for sid in [s_rms, s_gemm, s_res, s_attn, s_moe] {
        let slot = plan.slot_of(sid).expect("scratch value has arena slot");
        assert_eq!(slot.lane, ArenaLane::Compute);
        assert_eq!(slot.offset % ARENA_ALIGN, 0);
        assert_eq!(slot.bytes, plan.values[sid.0 as usize].bytes);
    }
    assert_eq!(plan.slot_of(x), None);
    assert_eq!(plan.slot_of(out), None);
}

#[test]
fn plan_lanes() {
    let mib = 1024u64 * 1024;
    let view = ViewSpec::contiguous(&[1024, 512], 2).unwrap(); // 1 MiB

    let (b, x) =
        PlanBuilder::new("three_lanes").persistent(BlockLayout::f16(), view, Sharding::Shard(0));
    let (b, out) = b.persistent(BlockLayout::f16(), view, Sharding::Shard(0));
    let (b, c_stage) = b.scratch(BlockLayout::f16(), view, ArenaLane::Copy);
    let (b, comp_buf) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
    let (b, ring_a) = b.scratch(BlockLayout::f16(), view, ArenaLane::Collective);
    let (b, ring_b) = b.scratch(BlockLayout::f16(), view, ArenaLane::Collective);

    let b = b
        .step(PlanStep {
            op: PlanOp::Opaque {
                name: "prefetch",
                symbol: "dma_copy",
            },
            reads: vec![x],
            writes: vec![c_stage],
            lane: ArenaLane::Copy,
            barrier: false,
        })
        .step(kernel_step(
            "attn_local",
            0,
            vec![c_stage],
            vec![comp_buf],
            true,
        ))
        .step(PlanStep {
            op: PlanOp::Collective {
                kind: CollectiveOp::RingSwap,
                axis: 0,
            },
            reads: vec![comp_buf],
            writes: vec![ring_a],
            lane: ArenaLane::Collective,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Collective {
                kind: CollectiveOp::RingSwap,
                axis: 0,
            },
            reads: vec![ring_a],
            writes: vec![ring_b],
            lane: ArenaLane::Collective,
            barrier: true,
        })
        .step(kernel_step("merge_ring", 1, vec![ring_b], vec![out], true));

    let plan = b.compile().unwrap();
    assert_eq!(plan.arena.compute_peak, mib);
    assert_eq!(plan.arena.copy_peak, mib);
    assert_eq!(plan.arena.collective_peak, 2 * mib);
    assert_eq!(plan.scratch_bytes(), 4 * mib);

    let sc = plan.slot_of(comp_buf).unwrap();
    let sp = plan.slot_of(c_stage).unwrap();
    let sa = plan.slot_of(ring_a).unwrap();
    let sb = plan.slot_of(ring_b).unwrap();
    assert_eq!(sc.lane, ArenaLane::Compute);
    assert_eq!(sp.lane, ArenaLane::Copy);
    assert_eq!(sa.lane, ArenaLane::Collective);
    assert_eq!(sb.lane, ArenaLane::Collective);
    assert!(!overlaps(
        sa.offset,
        sa.offset + sa.bytes,
        sb.offset,
        sb.offset + sb.bytes,
    ));

    // Concurrent same-epoch writes across all three isolated lanes succeed.
    let (b, x) = PlanBuilder::new("concurrent_lanes").persistent(
        BlockLayout::f16(),
        view,
        Sharding::Shard(0),
    );
    let (b, s_comp) = b.scratch(BlockLayout::f16(), view, ArenaLane::Compute);
    let (b, s_copy) = b.scratch(BlockLayout::f16(), view, ArenaLane::Copy);
    let (b, s_coll) = b.scratch(BlockLayout::f16(), view, ArenaLane::Collective);
    let b = b
        .step(kernel_step("comp", 0, vec![x], vec![s_comp], false))
        .step(PlanStep {
            op: PlanOp::Opaque {
                name: "copy",
                symbol: "dma",
            },
            reads: vec![x],
            writes: vec![s_copy],
            lane: ArenaLane::Copy,
            barrier: false,
        })
        .step(PlanStep {
            op: PlanOp::Collective {
                kind: CollectiveOp::RingSwap,
                axis: 0,
            },
            reads: vec![x],
            writes: vec![s_coll],
            lane: ArenaLane::Collective,
            barrier: false,
        });
    let conc = b.compile().unwrap();
    assert_eq!(conc.arena.compute_peak, mib);
    assert_eq!(conc.arena.copy_peak, mib);
    assert_eq!(conc.arena.collective_peak, mib);
}

#[test]
fn plan_stream() {
    let mib = 1024u64 * 1024;
    // 1M-context MXFP4 KV cache: 256 chunks x 4096 tokens = 1_048_576.
    let kv_view = ViewSpec::contiguous(&[3, 1_048_576, 64, 2], 1).unwrap();
    let chunk_tok = ViewSpec::contiguous(&[4096, 1024], 2).unwrap(); // 8 MiB
    let qkv_view = ViewSpec::contiguous(&[4096, 1536], 2).unwrap(); // 12 MiB
    let kv_chunk = ViewSpec::contiguous(&[3, 4096, 64, 2], 1).unwrap(); // 816 KiB MXFP4
    let ffn_view = ViewSpec::contiguous(&[4096, 2048], 2).unwrap(); // 16 MiB
    let grid_view = ViewSpec::contiguous(&[3], 4).unwrap(); // 12 B indirect grid

    let (b, kv0) = PlanBuilder::new("stream_kv").persistent(
        BlockLayout::mx_fp4(),
        kv_view,
        Sharding::Shard(0),
    );
    let (b, kv1) = b.linear(kv0).unwrap();
    let (b, chunk_in) = b.scratch(BlockLayout::f16(), chunk_tok, ArenaLane::Copy);
    let (b, qkv_buf) = b.scratch(BlockLayout::f16(), qkv_view, ArenaLane::Compute);
    let (b, kv_tile) = b.scratch(BlockLayout::mx_fp4(), kv_chunk, ArenaLane::Compute);
    let (b, grid_buf) = b.scratch(BlockLayout::f32(), grid_view, ArenaLane::Compute);
    let (b, attn_out) = b.scratch(BlockLayout::f16(), chunk_tok, ArenaLane::Compute);
    let (b, ffn_buf) = b.scratch(BlockLayout::f16(), ffn_view, ArenaLane::Compute);
    let (b, chunk_out) = b.scratch(BlockLayout::f16(), chunk_tok, ArenaLane::Compute);

    let b = b
        .step(PlanStep {
            op: PlanOp::Opaque {
                name: "load_chunk",
                symbol: "dma_chunk",
            },
            reads: vec![],
            writes: vec![chunk_in],
            lane: ArenaLane::Copy,
            barrier: false,
        })
        .step(kernel_step(
            "qkv_proj",
            0,
            vec![chunk_in],
            vec![qkv_buf],
            true,
        ))
        .step(kernel_step(
            "quant_kv",
            1,
            vec![qkv_buf],
            vec![kv_tile, grid_buf],
            true,
        ))
        .step(kernel_step(
            "kv_append",
            2,
            vec![kv0, kv_tile],
            vec![kv1],
            true,
        ))
        .step(PlanStep {
            op: PlanOp::Indirect {
                name: "chunk_attn",
                grid_val: grid_buf,
                spec_idx: 3,
            },
            reads: vec![qkv_buf, kv1],
            writes: vec![attn_out],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(kernel_step(
            "chunk_ffn",
            4,
            vec![attn_out],
            vec![ffn_buf],
            true,
        ))
        .step(kernel_step(
            "chunk_out",
            5,
            vec![ffn_buf],
            vec![chunk_out],
            true,
        ));

    let plan = b.compile().unwrap();
    let (pers_1, scratch_1) = plan.chunk_budget(1);
    let (pers_256, scratch_256) = plan.chunk_budget(256);

    assert_eq!(pers_1, 204 * mib);
    assert_eq!(pers_256, 204 * mib);
    assert_eq!(scratch_1, scratch_256);
    assert!(
        scratch_256 < 64 * mib,
        "chunk scratch={} MiB",
        scratch_256 / mib
    );

    // Extent-free specialization invariance across chunk sizes (4096 vs
    // 16384).
    let big_tok = ViewSpec::contiguous(&[16_384, 1024], 2).unwrap();
    assert_eq!(
        plan.step_keys[0].spec_bits,
        SpecBits::from_view(&big_tok, 4)
    );
}

#[test]
fn min_barriers() {
    let view = ViewSpec::contiguous(&[256, 64], 4).unwrap();
    let (b, x) =
        PlanBuilder::new("min_bar").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, y) = b.persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, z) = b.persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, s0) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let (b, s1) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let (b, s2) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let (b, c0) = b.scratch(BlockLayout::f32(), view, ArenaLane::Copy);

    let b = b
        // Step 0: leading barrier is redundant.
        .step(kernel_step("par_0", 0, vec![x], vec![s0], true))
        // Step 1: independent parallel write to s1 (no hazard with s0 or x) -> barrier dropped!
        .step(kernel_step("par_1", 0, vec![x], vec![s1], true))
        // Step 2: independent parallel write to s2 -> barrier dropped!
        .step(kernel_step("par_2", 0, vec![x], vec![s2], true))
        // Step 3: RAW hazard on s0 -> barrier MUST stay true!
        .step(kernel_step("raw_s0", 1, vec![s0], vec![y], true))
        // Step 4: WAR hazard on x (step 0..2 read x; Wait: step 3 flushed epoch, so read y then
        // write y). Step 4 reads s1, writes z (disjoint from step 3's s0/y -> barrier
        // dropped!).
        .step(kernel_step("par_z", 1, vec![s1], vec![z], true))
        // Step 5: WAR hazard on s1? No, step 4 read s1; write s1 -> WAR hazard! Barrier MUST
        // stay true!
        .step(kernel_step("war_s1", 2, vec![s2], vec![s1], true))
        // Step 6: WAW hazard on s1 -> barrier MUST stay true!
        .step(kernel_step("waw_s1", 2, vec![x], vec![s1], true))
        // Step 7: Cross-lane transition to Copy -> barrier MUST stay true!
        .step(PlanStep {
            op: PlanOp::Opaque {
                name: "dma",
                symbol: "copy",
            },
            reads: vec![x],
            writes: vec![c0],
            lane: ArenaLane::Copy,
            barrier: true,
        });

    assert_eq!(b.barrier_count(), 8);
    let mut plan = b.compile().unwrap();
    // Steps 0, 1, 2, 4 dropped (4 eliminated); steps 3 (RAW), 5 (WAR),
    // 6 (WAW), 7 (cross-lane) strictly preserved!
    assert!(!plan.steps[0].barrier);
    assert!(!plan.steps[1].barrier);
    assert!(!plan.steps[2].barrier);
    assert!(plan.steps[3].barrier);
    assert!(!plan.steps[4].barrier);
    assert!(plan.steps[5].barrier);
    assert!(plan.steps[6].barrier);
    assert!(plan.steps[7].barrier);
    assert_eq!(plan.barrier_count(), 4);
    // Idempotent second pass removes 0 barriers.
    assert_eq!(plan.minimize_barriers().unwrap(), 0);
}

#[test]
fn plan_repeat() {
    use crate::target::{Cpu, State};
    use crate::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf, sp};

    let n = 16u32;
    let view = ViewSpec::contiguous(&[u64::from(n)], 4).unwrap();
    let d_n = Dim::Sym("n");
    let spec_a = KernelSpec {
        name: "step_a",
        dims: vec!["n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Vec(d_n), Access::Read),
            buf("tmp", DType::F32, Shape::Vec(d_n), Access::Write),
        ],
        scalars: vec![sp("a"), sp("b")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: d_n,
            stores: vec![(1, Expr::fma(Expr::mat(0), Expr::param(0), Expr::param(1)))],
        },
    };
    let spec_b = KernelSpec {
        name: "step_b",
        dims: vec!["n"],
        bufs: vec![
            buf("tmp", DType::F32, Shape::Vec(d_n), Access::Read),
            buf("x", DType::F32, Shape::Vec(d_n), Access::Write),
        ],
        scalars: vec![sp("c")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: d_n,
            stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
        },
    };

    let mk_a = |x: ValId, tmp: ValId, barrier: bool| PlanStep {
        op: PlanOp::Kernel {
            name: "step_a",
            spec_idx: 0,
            dims: vec![("n", n)],
            scalars: vec![0.99, 0.05],
        },
        reads: vec![x],
        writes: vec![tmp],
        lane: ArenaLane::Compute,
        barrier,
    };
    let mk_b = |tmp: ValId, x: ValId, barrier: bool| PlanStep {
        op: PlanOp::Kernel {
            name: "step_b",
            spec_idx: 1,
            dims: vec![("n", n)],
            scalars: vec![1.005],
        },
        reads: vec![tmp],
        writes: vec![x],
        lane: ArenaLane::Compute,
        barrier,
    };

    // 1. Missing wrap-around barrier rejected.
    let (b, x) =
        PlanBuilder::new("bad_wrap").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, tmp) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let bad_wrap = b.step(PlanStep {
        op: PlanOp::Repeat {
            name: "iter",
            trips: 64,
            body: vec![mk_a(x, tmp, false), mk_b(tmp, x, true)],
        },
        reads: vec![],
        writes: vec![],
        lane: ArenaLane::Compute,
        barrier: false,
    });
    assert!(bad_wrap.compile().is_err());

    // 2. Missing intra-trip barrier rejected.
    let (b, x) =
        PlanBuilder::new("bad_intra").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, tmp) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let bad_intra = b.step(PlanStep {
        op: PlanOp::Repeat {
            name: "iter",
            trips: 64,
            body: vec![mk_a(x, tmp, true), mk_b(tmp, x, false)],
        },
        reads: vec![],
        writes: vec![],
        lane: ArenaLane::Compute,
        barrier: false,
    });
    assert!(bad_intra.compile().is_err());

    // 3. Valid O(1)-step Repeat { trips: 64 } vs 64x unrolled plan (bit-exact!).
    let (b, x_rep) =
        PlanBuilder::new("rep64").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, tmp_rep) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let plan_rep = b
        .step(PlanStep {
            op: PlanOp::Repeat {
                name: "iter64",
                trips: 64,
                body: vec![mk_a(x_rep, tmp_rep, true), mk_b(tmp_rep, x_rep, true)],
            },
            reads: vec![],
            writes: vec![],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    assert_eq!(plan_rep.steps.len(), 1);
    assert!(plan_rep.slot_of(tmp_rep).is_some());

    let (bu, x_unr) =
        PlanBuilder::new("unr64").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (mut bu, tmp_unr) = bu.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    for _ in 0..64 {
        bu = bu
            .step(mk_a(x_unr, tmp_unr, true))
            .step(mk_b(tmp_unr, x_unr, true));
    }
    let plan_unr = bu.compile().unwrap();
    assert_eq!(plan_unr.steps.len(), 128);

    let specs = [
        (spec_a, TileSchedule::default()),
        (spec_b, TileSchedule::default()),
    ];
    let init: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 0.5).collect();

    let mut st_rep = State::new(Cpu, plan_rep, &specs, Vec::new()).unwrap();
    st_rep.write_f32(x_rep, &init).unwrap();
    let st_rep = st_rep.run().unwrap();
    let got_rep = st_rep.read_f32(x_rep, n as usize).unwrap();

    let mut st_unr = State::new(Cpu, plan_unr, &specs, Vec::new()).unwrap();
    st_unr.write_f32(x_unr, &init).unwrap();
    let st_unr = st_unr.run().unwrap();
    let got_unr = st_unr.read_f32(x_unr, n as usize).unwrap();

    for (a, b) in got_rep.iter().zip(&got_unr) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn test_waveopt() {
    let view = ViewSpec::contiguous(&[64], 4).unwrap();
    let mut b = PlanBuilder::new("wave_test");
    let mut pers = Vec::new();
    for _ in 0..8 {
        let (nb, p) = b.persistent(BlockLayout::f32(), view, Sharding::Replicated);
        b = nb;
        pers.push(p);
    }
    for &p in &pers {
        let (nb, s1) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let (nb, s2) = nb.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
        let (nb, p1) = nb.linear(p).unwrap();
        b = nb
            .step(kernel_step("a", 0, vec![p], vec![s1], true))
            .step(kernel_step("b", 1, vec![s1], vec![s2], true))
            .step(kernel_step("c", 2, vec![p, s2], vec![p1], true));
    }
    let plan = b.opt_delay(0, 64, 1024 * 1024).compile().unwrap();
    assert_eq!(plan.steps.len(), 24);
    // 8 independent 3-step chains collapse from 23 barriers down to 2 wave
    // barriers!
    assert_eq!(plan.barrier_count(), 2);
}
