#![allow(unused_imports)]
use super::super::ab::{BenchConfig, BenchSample, compare_abba, measure_steady};
use super::super::cache::TuneCache;
use super::super::engine::{AuditStats, ContextTuner, RejectReason, Tunable};
use super::super::ir_metal::{IrMetalHandle, IrMetalTarget};
use super::super::manifest::{
    ManifestEntry, ScheduleManifest, code_digest, load_manifest, save_manifest, seed_key,
};
use super::super::metal::{compile_audited, compile_safe};
use ::executor::target::{
    BoundStep, PersistentMap, StorageRef, Target as PlanTarget, resolve_plan,
};
use ::implpool::implpool::ImplPool;
use ::metal::{
    Buffer, BufferRef, ComputePipelineState, MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};
use ::msl::metal::{Launch, arg_words, emit_metal, launch};
use ::plan::plan::{CompiledPlan, PlanOp};
use ::schedule::schedule::op_family;
use ::uop::uop::Access;
use ::uop::uop::DType;
use ::uop::uop::Dim;
use ::uop::uop::KernelSpec;
use ::uop::uop::Pattern;
use ::uop::uop::Shape;
use ::uop::uop::TileSchedule;
use baux::apple_gpu::{
    PipeSpec, Runtime, Target, barrier_buffers, bind_buffers, buffer_slice, concurrent_encoder,
    gpu_seconds, slice_mut,
};
use baux::config::{InitStrategy, turbo_enn};
use baux::morbo::{MorboTRSettings, Rescalarize};
use baux::optimizer::BayesOptimizer;
use baux::optimizer_config::CandidateSampler;
use baux::semantics::arena::{ARENA_ALIGN, ArenaLane, ArenaPlan, SpecBits, ViewSpec, anchor_size};
use baux::semantics::autotune::{self as sa, ShapeContext};
use baux::sense::Minimize;
use baux::strategy::Strategy;
use baux::trust_region::{TRLengthConfig, TrustRegionConfig};
use engine::typestate::TypedOptimizer;
use ndarray::Array2;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::*;
use ::cpu::cpu::eval_kernel;
use ::ops::ops;
use baux::semantics::arena::LiveSpan;

struct TempGuard(PathBuf);

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn test_vec(n: usize, seed: u64, positive: bool) -> Vec<f32> {
    fill_f32(n, seed, positive)
}

#[test]
fn spec_bucket() {
    let g = ops::bgemm(false, true, false, TileSchedule::default());
    let k96 = spec_key(&g, &[("batch", 1), ("m", 96), ("n", 96), ("k", 96)]);
    let k112 = spec_key(&g, &[("batch", 1), ("m", 112), ("n", 112), ("k", 112)]);
    let k113 = spec_key(&g, &[("batch", 1), ("m", 113), ("n", 113), ("k", 113)]);
    let k64 = spec_key(&g, &[("batch", 1), ("m", 64), ("n", 64), ("k", 64)]);
    assert_eq!(k96, k112);
    assert_ne!(k112, k113);
    assert_ne!(k64, k112);
}

#[test]
fn sched_roundtrip() {
    let sched = TileSchedule::metal4_tops(64, 64, 8, true).with_hint(::uop::uop::OpHint::SplitK);
    let raw = encode_sched(sched);
    assert_eq!(parse_sched(&raw).unwrap(), sched);
}

#[test]
fn arena_chain() {
    let Ok(rt) = Runtime::shared() else { return };
    let (m, k, n) = (64usize, 64usize, 64usize);
    let ss_bytes = (m * 4) as u64;
    let mat_bytes = (m * n * 4) as u64;

    // 3-step pipeline: rms_norm -> bgemm_nn (Metal 4 matmul2d) ->
    // pinball_loss. Slot 0 (ss, step 0..0) and Slot 1 (norm_y, step 0..1)
    // close before step 2, so Slot 3 (loss, step 2..2) reuses their exact
    // bytes inside ONE MetalArena.
    let spans = [
        LiveSpan::new(0, ss_bytes, 0, 0),
        LiveSpan::new(1, mat_bytes, 0, 1),
        LiveSpan::new(2, mat_bytes, 1, 2),
        LiveSpan::new(3, mat_bytes, 2, 2),
    ];
    let plan = ArenaPlan::solve(&spans, ARENA_ALIGN);
    assert!(plan.verify(&spans));
    assert!(
        plan.total_peak() < plan.raw_bytes,
        "expected arena reuse: peak={} raw={}",
        plan.total_peak(),
        plan.raw_bytes
    );

    let arena = MetalArena::allocate(Arc::clone(&rt), plan);
    assert_eq!(arena.slot(0).unwrap().1, arena.slot(3).unwrap().1);
    let probe = [1.25f32, -2.5, 3.75, 4.0];
    arena.write_f32(0, &probe).unwrap();
    assert_eq!(arena.read_f32(0, probe.len()).unwrap(), probe);
    arena.zero().unwrap();
    assert_eq!(arena.read_f32(0, probe.len()).unwrap(), [0.0f32; 4]);

    let k_rms = build_kernel(&rt, ops::rms_norm()).unwrap();
    let k_gemm = build_kernel(
        &rt,
        ops::bgemm(
            false,
            false,
            false,
            TileSchedule::metal4_tops(32, 32, 4, false),
        ),
    )
    .unwrap();
    let k_pin = build_kernel(&rt, ops::pinball_loss()).unwrap();
    assert_eq!(k_gemm.stats.smem, 0);
    assert_eq!(k_rms.stats.spill_bytes, 0);
    assert_eq!(k_gemm.stats.spill_bytes, 0);
    assert_eq!(k_pin.stats.spill_bytes, 0);

    let x = test_vec(m * k, 101, false);
    let w = test_vec(k, 102, true);
    let rhs = test_vec(k * n, 103, false);
    let target = test_vec(m * n, 104, false);
    let quantile: Vec<f32> = (0..n).map(|i| (i as f32 + 0.5) / n as f32).collect();

    let bx = rt.buffer_with(&x);
    let bw = rt.buffer_with(&w);
    let brhs = rt.buffer_with(&rhs);
    let btgt = rt.buffer_with(&target);
    let bq = rt.buffer_with(&quantile);

    let rms_env = [("m", m as u32), ("n", k as u32)];
    let gemm_env = [
        ("batch", 1),
        ("m", m as u32),
        ("n", n as u32),
        ("k", k as u32),
    ];
    let pin_env = [("m", m as u32), ("n", n as u32)];
    let rms_scalars = [1.0f32 / (k as f32), 1.0e-5f32];
    let gemm_scalars = [1.0f32];

    let rms_bind = [
        SlotRef::Ext(&bx, 0),
        SlotRef::Ext(&bw, 0),
        SlotRef::Arena(0),
        SlotRef::Arena(1),
    ];
    let gemm_bind = [SlotRef::Arena(1), SlotRef::Ext(&brhs, 0), SlotRef::Arena(2)];
    let pin_bind = [
        SlotRef::Arena(2),
        SlotRef::Ext(&btgt, 0),
        SlotRef::Ext(&bq, 0),
        SlotRef::Arena(3),
    ];

    let no_scalars: [f32; 0] = [];
    run_chain(
        &rt,
        &arena,
        &[
            (&k_rms, &rms_env[..], &rms_scalars[..], &rms_bind[..]),
            (&k_gemm, &gemm_env[..], &gemm_scalars[..], &gemm_bind[..]),
            (&k_pin, &pin_env[..], &no_scalars[..], &pin_bind[..]),
        ],
    )
    .unwrap();

    let got = arena.read_f32(3, m * n).unwrap();

    // Sequential CPU reference via `ir::cpu::eval_kernel`.
    let empty3: [Vec<u32>; 3] = Default::default();
    let empty4: [Vec<u32>; 4] = Default::default();
    let mut cpu_rms = vec![x, w, vec![0.0; m], vec![0.0; m * k]];
    eval_kernel(&k_rms.spec, &rms_env, &rms_scalars, &mut cpu_rms, &empty4).unwrap();
    let mut cpu_gemm = vec![cpu_rms[3].clone(), rhs, vec![0.0; m * n]];
    eval_kernel(
        &k_gemm.spec,
        &gemm_env,
        &gemm_scalars,
        &mut cpu_gemm,
        &empty3,
    )
    .unwrap();
    let mut cpu_pin = vec![cpu_gemm[2].clone(), target, quantile, vec![0.0; m * n]];
    eval_kernel(&k_pin.spec, &pin_env, &[], &mut cpu_pin, &empty4).unwrap();

    let mut worst = 0.0f64;
    for (&g, &want) in got.iter().zip(&cpu_pin[3]) {
        let err = (f64::from(g) - f64::from(want)).abs() / (1.0 + f64::from(want).abs());
        assert!(err.is_finite(), "non-finite output g={g} want={want}");
        worst = worst.max(err);
    }
    assert!(worst < 1.0e-4, "arena_chain parity error {worst:.3e}");
}

#[test]
fn manifest_lock() {
    let Ok(rt) = Runtime::shared() else { return };
    let spec = ops::bgemm(false, true, false, TileSchedule::default());
    let env = vec![("batch", 1), ("m", 64), ("n", 64), ("k", 64)];
    let path =
        std::env::temp_dir().join(format!("baux_plan_metal_lock_{}.json", std::process::id()));
    let _guard = TempGuard(path.clone());
    let _ = std::fs::remove_file(&path);

    let first = tune_spec(
        Arc::clone(&rt),
        spec.clone(),
        env.clone(),
        vec![1.0],
        8,
        Some(&path),
    )
    .unwrap();
    assert!(first.p50_ns.is_finite() && first.p50_ns > 0.0);
    assert!(first.p99_ns >= first.p50_ns);
    let saved = load_manifest(&path).unwrap();
    assert!(
        saved
            .entries
            .iter()
            .all(|e| e.spill_bytes == 0 && e.fp_atomics == 0)
    );

    let mut locked_spec = spec.clone();
    locked_spec.schedule = first.schedule;
    let built = build_kernel(&rt, locked_spec).unwrap();
    assert_eq!(built.stats.spill_bytes, 0);
    assert_eq!(built.stats.fp_atomics, 0);

    let t0 = std::time::Instant::now();
    let second = tune_spec(Arc::clone(&rt), spec, env, vec![1.0], 8, Some(&path)).unwrap();
    let hit_elapsed = t0.elapsed();
    assert_eq!(second.schedule, first.schedule);
    assert_eq!(second.key, first.key);
    assert!(
        hit_elapsed < std::time::Duration::from_millis(1),
        "locked manifest hit took {:?} (>= 1ms)",
        hit_elapsed
    );
}

#[test]
fn metal_parity() {
    use ::executor::target::{Cpu, State};
    use ::plan::plan::{PlanBuilder, PlanStep, Sharding};

    let Ok(metal) = Metal::shared() else { return };
    let (m, k, n) = (64u32, 64u32, 64u32);
    let vx = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
    let vw = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 4).unwrap();
    let vg = ViewSpec::contiguous(&[u64::from(k)], 4).unwrap();
    let vy = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
    let vs = ViewSpec::contiguous(&[u64::from(m)], 4).unwrap();

    let (b, x_id) = PlanBuilder::new("parity_chain").persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vx,
        Sharding::Replicated,
    );
    let (b, g_id) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vg,
        Sharding::Replicated,
    );
    let (b, w_id) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vw,
        Sharding::Replicated,
    );
    let (b, t_id) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vy,
        Sharding::Replicated,
    );
    let (b, out0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vy,
        Sharding::Replicated,
    );
    let (b, out1) = b.linear(out0).unwrap();
    let (b, ss_id) = b.scratch(
        baux::semantics::arena::BlockLayout::f32(),
        vs,
        ArenaLane::Compute,
    );
    let (b, xn_id) = b.scratch(
        baux::semantics::arena::BlockLayout::f32(),
        vx,
        ArenaLane::Compute,
    );
    let (b, pred_id) = b.scratch(
        baux::semantics::arena::BlockLayout::f32(),
        vy,
        ArenaLane::Compute,
    );

    let plan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "rms_norm",
                spec_idx: 0,
                dims: vec![("m", m), ("n", k)],
                scalars: vec![1.0 / (k as f32), 1.0e-5],
            },
            reads: vec![x_id, g_id],
            writes: vec![ss_id, xn_id],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "bgemm_nn",
                spec_idx: 1,
                dims: vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
                scalars: vec![1.0],
            },
            reads: vec![xn_id, w_id],
            writes: vec![pred_id],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "huber_loss",
                spec_idx: 2,
                dims: vec![("m", m), ("n", n)],
                scalars: vec![1.0],
            },
            reads: vec![pred_id, t_id],
            writes: vec![out1],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .compile()
        .unwrap();

    let def = TileSchedule::default();
    let gemm_sched = TileSchedule::metal4_tops(32, 32, 4, false);
    let specs = vec![
        (ops::rms_norm(), def),
        (ops::bgemm(false, false, false, gemm_sched), gemm_sched),
        (ops::huber_loss(), def),
    ];

    let mut cpu_state = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
    let mut metal_state = State::new(metal, plan, &specs, Vec::new()).unwrap();

    let pack = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let x_bytes = pack(&test_vec((m * k) as usize, 11, false));
    let g_bytes = pack(&test_vec(k as usize, 22, true));
    let w_bytes = pack(&test_vec((k * n) as usize, 33, false));
    let t_bytes = pack(&test_vec((m * n) as usize, 44, false));

    for (id, bytes) in [
        (x_id, &x_bytes),
        (g_id, &g_bytes),
        (w_id, &w_bytes),
        (t_id, &t_bytes),
    ] {
        cpu_state.write_val(id, bytes).unwrap();
        metal_state.write_val(id, bytes).unwrap();
    }

    let cpu_state = cpu_state.run().unwrap();
    let metal_state = metal_state.run().unwrap();
    assert_eq!(cpu_state.step(), 1);
    assert_eq!(metal_state.step(), 1);

    let nbytes = (m * n * 4) as usize;
    let mut cpu_raw = vec![0u8; nbytes];
    let mut metal_raw = vec![0u8; nbytes];
    cpu_state.read_val(out0, &mut cpu_raw).unwrap();
    metal_state.read_val(out0, &mut metal_raw).unwrap();

    let unpack = |raw: &[u8]| -> Vec<f32> {
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let mut worst = 0.0f64;
    for (a, b) in unpack(&cpu_raw).into_iter().zip(unpack(&metal_raw)) {
        let err = (f64::from(a) - f64::from(b)).abs() / (1.0 + f64::from(a).abs());
        assert!(
            err.is_finite(),
            "non-finite Metal/CPU parity: cpu={a} metal={b}"
        );
        worst = worst.max(err);
    }
    assert!(
        worst < 1.0e-4,
        "State<Metal> vs State<Cpu> parity error {worst:.3e}"
    );
}

#[test]
fn boep_parity() {
    use ::executor::target::{Cpu, State};
    use ::plan::plan::{PlanBuilder, PlanStep, Sharding};
    use baux::semantics::arena::BlockLayout;

    let Ok(metal) = Metal::shared() else { return };
    let (rows, dim, cells) = (16u32, 32u32, 4u32);
    let v_rm = ViewSpec::contiguous(&[u64::from(rows), u64::from(dim)], 4).unwrap();
    let v_w = ViewSpec::contiguous(&[u64::from(dim)], 4).unwrap();
    let v_r = ViewSpec::contiguous(&[u64::from(rows)], 4).unwrap();
    let v_dd = ViewSpec::contiguous(&[u64::from(dim), u64::from(dim)], 4).unwrap();
    let v_cm = ViewSpec::contiguous(&[u64::from(cells), u64::from(dim)], 4).unwrap();

    let (b, psi_id) =
        PlanBuilder::new("boep_ops").persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, pg0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, pg1) = b.linear(pg0).unwrap();

    let (b, x_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, w_id) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
    let (b, dx_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, dm0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, dm1) = b.linear(dm0).unwrap();
    let (b, ss_id) = b.scratch(BlockLayout::f32(), v_r, ArenaLane::Compute);
    let (b, xn_id) = b.scratch(BlockLayout::f32(), v_rm, ArenaLane::Compute);
    let (b, dot_id) = b.scratch(BlockLayout::f32(), v_r, ArenaLane::Compute);

    let (b, s_id) = b.persistent(BlockLayout::f32(), v_dd, Sharding::Replicated);
    let (b, rl0) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
    let (b, rl1) = b.linear(rl0).unwrap();
    let (b, mc0) = b.persistent(BlockLayout::f32(), v_dd, Sharding::Replicated);
    let (b, mc1) = b.linear(mc0).unwrap();

    let (b, cnt_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, sa_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, sb_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, sz_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, saa_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, sab_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, sbb_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, saz_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, sbz_id) = b.persistent(BlockLayout::f32(), v_cm, Sharding::Replicated);
    let (b, ia_id) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
    let (b, ib_id) = b.persistent(BlockLayout::f32(), v_w, Sharding::Replicated);
    let (b, rz_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, cid_id) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, ba_id) = b.scratch(BlockLayout::f32(), v_cm, ArenaLane::Compute);
    let (b, bb_id) = b.scratch(BlockLayout::f32(), v_cm, ArenaLane::Compute);
    let (b, da0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, da1) = b.linear(da0).unwrap();
    let (b, db0) = b.persistent(BlockLayout::f32(), v_rm, Sharding::Replicated);
    let (b, db1) = b.linear(db0).unwrap();

    let plan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "polya_prec",
                spec_idx: 0,
                dims: vec![("m", rows), ("n", dim)],
                scalars: Vec::new(),
            },
            reads: vec![psi_id],
            writes: vec![pg1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "rms_norm",
                spec_idx: 1,
                dims: vec![("m", rows), ("n", dim)],
                scalars: vec![1.0 / (dim as f32), 1.0e-5],
            },
            reads: vec![x_id, w_id],
            writes: vec![ss_id, xn_id],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "rms_tangent",
                spec_idx: 2,
                dims: vec![("m", rows), ("n", dim)],
                scalars: vec![1.0 / (dim as f32), 1.0e-5],
            },
            reads: vec![x_id, w_id, dx_id, ss_id],
            writes: vec![dot_id, dm1],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "spd_rownorm",
                spec_idx: 3,
                dims: vec![("n", dim)],
                scalars: Vec::new(),
            },
            reads: vec![s_id],
            writes: vec![rl1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "spd_congruence",
                spec_idx: 4,
                dims: vec![("n", dim)],
                scalars: vec![0.125],
            },
            reads: vec![s_id],
            writes: vec![mc1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "quantile_solve",
                spec_idx: 5,
                dims: vec![("m", cells), ("n", dim)],
                scalars: vec![1.0e-5],
            },
            reads: vec![
                cnt_id, sa_id, sb_id, sz_id, saa_id, sab_id, sbb_id, saz_id, sbz_id, ia_id, ib_id,
            ],
            writes: vec![ba_id, bb_id],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "quantile_pull",
                spec_idx: 6,
                dims: vec![("m", rows), ("n", dim), ("cells", cells)],
                scalars: Vec::new(),
            },
            reads: vec![rz_id, cid_id, ba_id, bb_id],
            writes: vec![da1, db1],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .compile()
        .unwrap();

    let def = TileSchedule::default();
    let specs = vec![
        (ops::polya_prec(), def),
        (ops::rms_norm(), def),
        (ops::rms_tangent(), def),
        (ops::spd_rownorm(), def),
        (ops::spd_congruence(), def),
        (ops::quantile_solve(), def),
        (ops::quantile_pull(), def),
    ];

    let mut cpu_s = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
    let mut met_s = State::new(metal, plan, &specs, Vec::new()).unwrap();

    let pack_f = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let pack_u = |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut psi = test_vec((rows * dim) as usize, 101, false);
    psi[0] = 0.0;
    psi[1] = 1.0e-4;
    let x = test_vec((rows * dim) as usize, 102, false);
    let w = test_vec(dim as usize, 103, true);
    let dx = test_vec((rows * dim) as usize, 104, false);
    let s_mat = test_vec((dim * dim) as usize, 105, false);

    // Exact bilinear moments for z = 2.0 * a - 3.0 * b in every (cell, ch).
    let n_cm = (cells * dim) as usize;
    let cnt = vec![10.0f32; n_cm];
    let zero_cm = vec![0.0f32; n_cm];
    let saa = vec![10.0f32; n_cm];
    let sbb = vec![10.0f32; n_cm];
    let saz = vec![20.0f32; n_cm];
    let sbz = vec![-30.0f32; n_cm];
    let ones_w = vec![1.0f32; dim as usize];
    let rz = test_vec((rows * dim) as usize, 106, false);
    let cids: Vec<u32> = (0..(rows * dim)).map(|i| i % cells).collect();

    for (id, bytes) in [
        (psi_id, pack_f(&psi)),
        (x_id, pack_f(&x)),
        (w_id, pack_f(&w)),
        (dx_id, pack_f(&dx)),
        (s_id, pack_f(&s_mat)),
        (cnt_id, pack_f(&cnt)),
        (sa_id, pack_f(&zero_cm)),
        (sb_id, pack_f(&zero_cm)),
        (sz_id, pack_f(&zero_cm)),
        (saa_id, pack_f(&saa)),
        (sab_id, pack_f(&zero_cm)),
        (sbb_id, pack_f(&sbb)),
        (saz_id, pack_f(&saz)),
        (sbz_id, pack_f(&sbz)),
        (ia_id, pack_f(&ones_w)),
        (ib_id, pack_f(&ones_w)),
        (rz_id, pack_f(&rz)),
        (cid_id, pack_u(&cids)),
    ] {
        cpu_s.write_val(id, &bytes).unwrap();
        met_s.write_val(id, &bytes).unwrap();
    }

    let cpu_s = cpu_s.run().unwrap();
    let met_s = met_s.run().unwrap();

    let check = |label: &str, id: ::plan::plan::ValId, len: usize| -> Vec<f32> {
        let mut cr = vec![0u8; len * 4];
        let mut mr = vec![0u8; len * 4];
        cpu_s.read_val(id, &mut cr).unwrap();
        met_s.read_val(id, &mut mr).unwrap();
        let cv: Vec<f32> = cr
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mv: Vec<f32> = mr
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut worst = 0.0f64;
        for (&a, &b) in cv.iter().zip(&mv) {
            let err = (f64::from(a) - f64::from(b)).abs() / (1.0 + f64::from(a).abs());
            assert!(err.is_finite(), "{label}: non-finite cpu={a} metal={b}");
            worst = worst.max(err);
        }
        assert!(worst < 1.0e-4, "{label} parity error {worst:.3e}");
        mv
    };

    let pg = check("polya_prec", pg0, (rows * dim) as usize);
    assert!(pg.iter().all(|&v| v > 0.0 && v <= 0.25 + 1.0e-6));
    assert!((pg[0] - 0.25).abs() < 1.0e-6);

    let _ = check("rms_tangent", dm0, (rows * dim) as usize);
    let _ = check("spd_rownorm", rl0, dim as usize);
    let mc = check("spd_congruence", mc0, (dim * dim) as usize);
    for r in 0..dim as usize {
        for c in 0..dim as usize {
            assert!(
                (mc[r * dim as usize + c] - mc[c * dim as usize + r]).abs() < 1.0e-5,
                "spd_congruence must preserve symmetry"
            );
        }
    }
    let da = check("quantile_pull.da", da0, (rows * dim) as usize);
    let db = check("quantile_pull.db", db0, (rows * dim) as usize);
    for i in 0..rz.len() {
        assert!((da[i] - 2.0 * rz[i]).abs() < 1.0e-3);
        assert!((db[i] - (-3.0) * rz[i]).abs() < 1.0e-3);
    }
}

#[test]
fn boep_train() {
    use ::executor::target::{Cpu, State};
    use bayesop::{StepShape, lower_boep};

    let Ok(metal) = Metal::shared() else { return };
    let shape = StepShape {
        seq: 64,
        dim: 32,
        hidden: 32,
        vocab: 32,
    };
    let sp = lower_boep(
        shape,
        0.05,
        0.1,
        0.5,
        0.0,
        0.05,
        TileSchedule::metal4_tops(32, 32, 4, false),
    )
    .unwrap();
    assert!(
        sp.plan.scratch_bytes() < sp.plan.arena.raw_bytes,
        "expected TLSF scratch reuse in BO-EP plan: peak={} raw={}",
        sp.plan.scratch_bytes(),
        sp.plan.arena.raw_bytes
    );

    let mut cpu_s = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
    let mut met_s = State::new(metal, sp.plan, &sp.specs, Vec::new()).unwrap();

    let pack_f = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let pack_u = |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let x = test_vec((shape.seq * shape.dim) as usize, 201, false);
    let labels: Vec<u32> = (0..shape.seq).map(|i| (i * 7 + 3) % shape.vocab).collect();
    let norm_w = vec![1.0f32; shape.dim as usize];
    let w1: Vec<f32> = test_vec((shape.dim * shape.hidden) as usize, 202, false)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let w2: Vec<f32> = test_vec((shape.hidden * shape.vocab) as usize, 203, false)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let mut eye = vec![0.0f32; (shape.vocab * shape.vocab) as usize];
    for i in 0..shape.vocab as usize {
        eye[i * shape.vocab as usize + i] = 1.0;
    }

    for (id, bytes) in [
        (sp.slots.x, pack_f(&x)),
        (sp.slots.labels, pack_u(&labels)),
        (sp.slots.norm_w, pack_f(&norm_w)),
        (sp.slots.w_in, pack_f(&w1)),
        (sp.slots.w_out, pack_f(&w2)),
        (sp.slots.whitener.unwrap(), pack_f(&eye)),
    ] {
        cpu_s.write_val(id, &bytes).unwrap();
        met_s.write_val(id, &bytes).unwrap();
    }

    let read_mean = |raw: &[u8]| -> f64 {
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        vals.iter().map(|&v| f64::from(v)).sum::<f64>() / (vals.len() as f64)
    };
    let mut cpu_losses = Vec::new();
    let mut met_losses = Vec::new();
    for _ in 0..10 {
        cpu_s = cpu_s.run().unwrap();
        met_s = met_s.run().unwrap();
        let mut cr = vec![0u8; (shape.seq * 4) as usize];
        let mut mr = vec![0u8; (shape.seq * 4) as usize];
        cpu_s.read_val(sp.slots.nll, &mut cr).unwrap();
        met_s.read_val(sp.slots.nll, &mut mr).unwrap();
        let cl = read_mean(&cr);
        let ml = read_mean(&mr);
        assert!(cl.is_finite() && ml.is_finite());
        assert!(
            (cl - ml).abs() / (1.0 + cl.abs()) < 1.0e-3,
            "BO-EP step {} parity mismatch: cpu={cl:.6} metal={ml:.6}",
            cpu_s.step()
        );
        cpu_losses.push(cl);
        met_losses.push(ml);
    }
    assert!(
        met_losses[9] < met_losses[0] - 0.1,
        "expected strict BO-EP loss descent: start={:.4} end={:.4}",
        met_losses[0],
        met_losses[9]
    );
}

#[test]
fn muon_train() {
    use ::executor::target::{Cpu, State};
    use bayesop::{StepShape, lower_muon};

    let Ok(metal) = Metal::shared() else { return };
    let shape = StepShape {
        seq: 64,
        dim: 32,
        hidden: 32,
        vocab: 32,
    };
    let sp = lower_muon(
        shape,
        0.05,
        0.9,
        0.0,
        TileSchedule::metal4_tops(32, 32, 4, false),
    )
    .unwrap();
    assert!(
        sp.plan.scratch_bytes() < sp.plan.arena.raw_bytes,
        "expected TLSF scratch reuse in Muon plan: peak={} raw={}",
        sp.plan.scratch_bytes(),
        sp.plan.arena.raw_bytes
    );

    let mut cpu_s = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
    let mut met_s = State::new(metal, sp.plan, &sp.specs, Vec::new()).unwrap();

    let pack_f = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let pack_u = |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let x = test_vec((shape.seq * shape.dim) as usize, 301, false);
    let labels: Vec<u32> = (0..shape.seq).map(|i| (i * 5 + 1) % shape.vocab).collect();
    let norm_w = vec![1.0f32; shape.dim as usize];
    let w1: Vec<f32> = test_vec((shape.dim * shape.hidden) as usize, 302, false)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let w2: Vec<f32> = test_vec((shape.hidden * shape.vocab) as usize, 303, false)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();

    for (id, bytes) in [
        (sp.slots.x, pack_f(&x)),
        (sp.slots.labels, pack_u(&labels)),
        (sp.slots.norm_w, pack_f(&norm_w)),
        (sp.slots.w_in, pack_f(&w1)),
        (sp.slots.w_out, pack_f(&w2)),
    ] {
        cpu_s.write_val(id, &bytes).unwrap();
        met_s.write_val(id, &bytes).unwrap();
    }

    let read_mean = |raw: &[u8]| -> f64 {
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        vals.iter().map(|&v| f64::from(v)).sum::<f64>() / (vals.len() as f64)
    };
    let mut met_losses = Vec::new();
    for _ in 0..10 {
        cpu_s = cpu_s.run().unwrap();
        met_s = met_s.run().unwrap();
        let mut cr = vec![0u8; (shape.seq * 4) as usize];
        let mut mr = vec![0u8; (shape.seq * 4) as usize];
        cpu_s.read_val(sp.slots.nll, &mut cr).unwrap();
        met_s.read_val(sp.slots.nll, &mut mr).unwrap();
        let cl = read_mean(&cr);
        let ml = read_mean(&mr);
        let rel = (cl - ml).abs() / (1.0 + cl.abs());
        assert!(cl.is_finite() && ml.is_finite());
        assert!(
            rel < 1.0e-4,
            "Muon step {} parity mismatch: cpu={cl:.6} metal={ml:.6} rel={rel:.3e}",
            cpu_s.step()
        );
        met_losses.push(ml);
    }
    assert!(
        met_losses[9] < met_losses[0] - 0.1,
        "expected strict Muon loss descent: start={:.4} end={:.4}",
        met_losses[0],
        met_losses[9]
    );
}

#[test]
fn train_metal() {
    use ::executor::target::{Cpu, State};
    use bayesop::{GraphSpec, OptMode, PullMode, TrainCfg, lower_eval, lower_train};

    let Ok(metal) = Metal::shared() else { return };
    let g = GraphSpec::dense_transformer(32, 2, 4, 2, 64, 48);
    let seq = 32u32;
    let tokens: Vec<u32> = (0..seq).map(|i| (i * 5 + 1) % 48).collect();
    let labels: Vec<u32> = (0..seq).map(|i| (i * 5 + 2) % 48).collect();
    let gsched = TileSchedule::metal4_tops(32, 32, 4, false);
    for (mode, pull, mona, lr, tied_cap, ada_ns) in [
        (
            OptMode::EquilPolar,
            PullMode::Backprop,
            Some(0.8),
            0.04,
            0.0,
            false,
        ),
        (
            OptMode::EquilDiag,
            PullMode::Backprop,
            None,
            0.025,
            0.0,
            false,
        ),
        (OptMode::Polar, PullMode::Kacz, None, 0.04, 0.0, false),
        (
            OptMode::NystromPolar,
            PullMode::Backprop,
            None,
            0.04,
            0.0,
            false,
        ),
        (
            OptMode::NystromDiag,
            PullMode::Backprop,
            None,
            0.025,
            0.0,
            false,
        ),
        (
            OptMode::NystromLeft,
            PullMode::Backprop,
            None,
            0.04,
            3.0,
            true,
        ),
    ] {
        let mut cfg = TrainCfg::for_seq(seq, mode);
        cfg.pull = pull;
        cfg.mona_beta = mona;
        cfg.kacz_rows = 16;
        cfg.kacz_iters = 2;
        cfg.kron_rank = 16;
        cfg.tied_cap = tied_cap;
        cfg.ada_ns = ada_ns;
        let tp = lower_train(&g, cfg, gsched).expect("lower_train");
        let mut cs = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).expect("cpu");
        let mut ms =
            State::new(metal.clone(), tp.plan.clone(), &tp.specs, Vec::new()).expect("metal");
        tp.init_state(&mut cs, 42, 0.0, 0.0).expect("cinit");
        tp.init_state(&mut ms, 42, 0.0, 0.0).expect("minit");
        tp.write_batch(&mut cs, &tokens, &labels).unwrap();
        tp.write_batch(&mut ms, &tokens, &labels).unwrap();
        // 2 cold-start Kaczmarz steps with lr=0.
        for w in 0..2u64 {
            tp.rotate_kacz(&mut cs, w).unwrap();
            tp.rotate_kacz(&mut ms, w).unwrap();
            cs = cs.run().unwrap();
            ms = ms.run().unwrap();
        }
        let c0: f32 = cs
            .read_f32(tp.slots.nll, seq as usize)
            .unwrap()
            .iter()
            .sum::<f32>()
            / (seq as f32);
        let m0: f32 = ms
            .read_f32(tp.slots.nll, seq as usize)
            .unwrap()
            .iter()
            .sum::<f32>()
            / (seq as f32);
        assert!(
            (c0 - m0).abs() < 5.0e-3,
            "init {mode:?}: cpu={c0} metal={m0}"
        );
        tp.set_lr(&mut cs, lr, 0.12, 1.0).unwrap();
        tp.set_lr(&mut ms, lr, 0.12, 1.0).unwrap();
        let mut m_end = m0;
        for s in 0..6u64 {
            tp.rotate_kacz(&mut cs, s + 2).unwrap();
            tp.rotate_kacz(&mut ms, s + 2).unwrap();
            cs = cs.run().unwrap();
            ms = ms.run().unwrap();
            let cl: f32 = cs
                .read_f32(tp.slots.nll, seq as usize)
                .unwrap()
                .iter()
                .sum::<f32>()
                / (seq as f32);
            let ml: f32 = ms
                .read_f32(tp.slots.nll, seq as usize)
                .unwrap()
                .iter()
                .sum::<f32>()
                / (seq as f32);
            let rel = (cl - ml).abs() / (1.0 + cl.abs());
            assert!(cl.is_finite() && ml.is_finite());
            assert!(
                rel < 5.0e-2,
                "mode={mode:?} step={s} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
            );
            m_end = ml;
        }
        assert!(
            m_end < m0 - 0.1,
            "mode={mode:?} metal expected drop: m0={m0:.4} m_end={m_end:.4}"
        );
        eprintln!(
            "train_metal {mode:?} pull={pull:?} mona={mona:?}: {m0:.4} -> {m_end:.4} steps={} fused={} barriers={} cut={} scratch={}B",
            tp.plan.steps.len(),
            tp.fused_pairs,
            tp.plan.barrier_count(),
            tp.barriers_cut,
            tp.plan.scratch_bytes()
        );
    }
    // Verify pre-commit ctrl_guard spike skip leaves weights AND all
    // persistent optimizer/dual states bit-identical, and `eval_loss`
    // mutates zero persistent state.
    let mut gcfg = TrainCfg::for_seq(seq, OptMode::EquilDiag);
    gcfg.pull = PullMode::Kacz;
    gcfg.mona_beta = Some(0.8);
    gcfg.kacz_rows = 16;
    gcfg.kacz_iters = 1;
    gcfg.guard_spike = 1.05;
    let tp = lower_train(&g, gcfg, gsched).unwrap();
    let mut ms = State::new(metal.clone(), tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut ms, 99, 0.05, 0.1).unwrap();
    tp.write_batch(&mut ms, &tokens, &labels).unwrap();
    // Pretend EMA is artificially tiny (0.5) and already warmed (acc=1.0).
    ms.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
    ms.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
    let w_slot = tp.slots.linears[0];
    let w_len = (w_slot.in_dim * w_slot.out_dim) as usize;
    let w_kz = w_slot.kacz.unwrap().op;
    let w_mnd = w_slot.cond.mnd().unwrap();
    let w_before = ms.read_f32(w_slot.w, w_len).unwrap();
    let mom_before = ms.read_f32(w_slot.mom, w_len).unwrap();
    let kz_before = ms.read_f32(w_kz, w_len).unwrap();
    let rv_before = ms.read_f32(w_mnd.row_v, w_slot.in_dim as usize).unwrap();
    let cv_before = ms.read_f32(w_mnd.col_v, w_slot.out_dim as usize).unwrap();
    let mona_before = ms.read_f32(w_slot.mona.unwrap(), w_len).unwrap();
    let ep_before = ms.read_f32(tp.slots.emb_prec, tp.width as usize).unwrap();
    ms = ms.run().unwrap();
    let gs = ms.read_f32(tp.slots.g_scale, 1).unwrap()[0];
    let bk = ms.read_f32(tp.slots.g_bk, 1).unwrap()[0];
    assert_eq!(gs, 0.0, "expected ctrl_guard spike zero scale");
    assert_eq!(bk, 1.0, "expected ctrl_guard backoff count 1");
    assert_eq!(w_before, ms.read_f32(w_slot.w, w_len).unwrap());
    assert_eq!(mom_before, ms.read_f32(w_slot.mom, w_len).unwrap());
    assert_eq!(kz_before, ms.read_f32(w_kz, w_len).unwrap());
    assert_eq!(
        rv_before,
        ms.read_f32(w_mnd.row_v, w_slot.in_dim as usize).unwrap()
    );
    assert_eq!(
        cv_before,
        ms.read_f32(w_mnd.col_v, w_slot.out_dim as usize).unwrap()
    );
    assert_eq!(
        mona_before,
        ms.read_f32(w_slot.mona.unwrap(), w_len).unwrap()
    );
    assert_eq!(
        ep_before,
        ms.read_f32(tp.slots.emb_prec, tp.width as usize).unwrap()
    );
    // Verify forward-only eval_loss mutates zero persistent state on Metal
    // 4.
    let ema_b = ms.read_f32(tp.slots.g_ema, 1).unwrap();
    let (ms_e, ev) = tp.eval_loss(ms, &tokens, &labels).unwrap();
    assert!(ev.is_finite() && ev > 0.0);
    assert_eq!(ema_b, ms_e.read_f32(tp.slots.g_ema, 1).unwrap());
    assert_eq!(bk, ms_e.read_f32(tp.slots.g_bk, 1).unwrap()[0]);
    assert_eq!(mom_before, ms_e.read_f32(w_slot.mom, w_len).unwrap());
    assert_eq!(kz_before, ms_e.read_f32(w_kz, w_len).unwrap());
    for dt in [None, gcfg.gemm_dtype] {
        let ep = lower_eval(&g, seq, gsched, dt).expect("lower_eval");
        let mut me = State::new(metal.clone(), ep.plan.clone(), &ep.specs, Vec::new()).unwrap();
        ep.sync_train(&mut me, &tp, &ms_e).unwrap();
        let (_, ev_flash) = ep.eval_loss(me, &tokens, &labels).unwrap();
        assert!(
            (ev - ev_flash).abs() < 5.0e-3,
            "FlashAttn lower_eval dt={dt:?}: train={ev:.6} flash={ev_flash:.6}"
        );
    }
}

#[test]
fn prox_metal() {
    use ::belief::belief::ProxKind;
    use ::executor::target::{Cpu, State};
    use bayesop::{OptMode, ProxCfg, ProxShape, PullMode, lower_prox};

    let Ok(metal) = Metal::shared() else { return };
    let shape = ProxShape {
        seq: 32,
        dim: 16,
        hidden: 32,
        layers: 2,
        vocab: 4,
    };
    let cfg = ProxCfg {
        kind: ProxKind::Sign,
        mode: OptMode::EquilPolar,
        pull: PullMode::Kacz,
        gamma: 1.0,
        gamma_p: 4.0,
        tgt_step: 2.5,
        kacz_rows: 16,
        kacz_iters: 2,
        ..ProxCfg::default()
    };
    let pp = lower_prox(shape, cfg, TileSchedule::metal4_tops(32, 32, 4, false)).unwrap();
    let mut cs = State::new(Cpu, pp.plan.clone(), &pp.specs, Vec::new()).unwrap();
    let mut ms = State::new(metal, pp.plan.clone(), &pp.specs, Vec::new()).unwrap();
    pp.init_state(&mut cs, 7, 0.015).unwrap();
    pp.init_state(&mut ms, 7, 0.015).unwrap();
    let mut x = vec![0.0f32; 32 * 16];
    let mut labels = vec![0u32; 32];
    for i in 0..32 {
        let cls = (i % 4) as u32;
        labels[i] = cls;
        for c_i in 0..16 {
            let sig = if c_i / 4 == cls as usize { 1.0 } else { -0.5 };
            x[i * 16 + c_i] = sig + 0.1 * ((i * 11 + c_i * 3) as f32).sin();
        }
    }
    cs.write_f32(pp.slots.x, &x).unwrap();
    ms.write_f32(pp.slots.x, &x).unwrap();
    cs.write_u32(pp.slots.labels, &labels).unwrap();
    ms.write_u32(pp.slots.labels, &labels).unwrap();
    let w0_pre = ms.read_f32(pp.slots.hidden[0].w, 16 * 32).unwrap();
    cs = cs.run().unwrap();
    ms = ms.run().unwrap();
    let c0: f32 = cs.read_f32(pp.slots.nll, 32).unwrap().iter().sum::<f32>() / 32.0;
    let m0: f32 = ms.read_f32(pp.slots.nll, 32).unwrap().iter().sum::<f32>() / 32.0;
    assert!((c0 - m0).abs() < 1.0e-2, "prox step0 cpu={c0} metal={m0}");
    for _ in 0..20 {
        ms = ms.run().unwrap();
    }
    let m1: f32 = ms.read_f32(pp.slots.nll, 32).unwrap().iter().sum::<f32>() / 32.0;
    let w0_post = ms.read_f32(pp.slots.hidden[0].w, 16 * 32).unwrap();
    let max_dw = w0_pre
        .iter()
        .zip(w0_post.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_dw > 1.0e-2,
        "Sign hidden layer stagnant: max_dw={max_dw}"
    );
    assert!(
        m1 < m0 - 0.15,
        "prox_metal Sign drop: m0={m0:.4} m1={m1:.4}"
    );
    eprintln!(
        "prox_metal Sign (0-BP, weight-transport-free, 0-STE): {m0:.4} -> {m1:.4} max_dw={max_dw:.4}"
    );
}

#[test]
fn mhc_metal() {
    use ::belief::belief::ProxKind;
    use ::executor::target::{Cpu, State};
    use bayesop::lower::{MhcCfg, lower_mhc, lower_readout, lower_stream};
    use bayesop::model::{HeadKind, ModelConfig, YarnConfig};

    let Ok(metal) = Metal::shared() else { return };
    let gsched = TileSchedule::metal4_tops(32, 32, 4, false);

    // 1. UniformNegs K=8 shortlist readout on Metal 4 vs Cpu.
    let (rows, dim, vocab, k_top) = (16u32, 16u32, 256u32, 8u32);
    let rp = lower_readout(
        rows,
        dim,
        HeadKind::UniformNegs { vocab, negs: k_top },
        MhcCfg::default(),
        gsched,
    )
    .expect("lower_readout");
    let mut r_cpu = State::new(Cpu, rp.plan.clone(), &rp.specs, Vec::new()).unwrap();
    let mut r_met = State::new(metal.clone(), rp.plan.clone(), &rp.specs, Vec::new()).unwrap();
    rp.init_readout(&mut r_cpu, 17, 0.25).unwrap();
    rp.init_readout(&mut r_met, 17, 0.25).unwrap();
    let mut x_in = vec![0.0f32; (rows * dim) as usize];
    let mut r_lbl = vec![0u32; rows as usize];
    for r in 0..rows as usize {
        r_lbl[r] = ((r * 13 + 5) % vocab as usize) as u32;
        for c_i in 0..dim as usize {
            x_in[r * dim as usize + c_i] = (((r + 1) * (c_i + 3)) as f32 * 0.37).sin();
        }
    }
    let mut r_first = 0.0f64;
    let mut r_last = 0.0f64;
    for step in 0..6u64 {
        let (nc, cl) = rp.step_readout(r_cpu, &x_in, &r_lbl, 100 + step).unwrap();
        let (nm, ml) = rp.step_readout(r_met, &x_in, &r_lbl, 100 + step).unwrap();
        r_cpu = nc;
        r_met = nm;
        let rel = (cl - ml).abs() / (1.0 + cl.abs());
        assert!(
            cl.is_finite() && ml.is_finite() && rel < 5.0e-2,
            "gumbel metal step={step} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
        );
        if step == 0 {
            r_first = ml;
        }
        r_last = ml;
    }
    assert!(
        r_last < r_first - 0.3,
        "gumbel metal loss drop: {r_first:.4} -> {r_last:.4}"
    );

    // 2. Full mHC4 (PISA + routed SwiGLU MoE + Moreau + Gumbel K=8) on Metal 4 vs
    //    Cpu.
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::UniformNegs {
            vocab: 256,
            negs: 8,
        },
        arch: Default::default(),
    };
    let cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
    let mp = lower_mhc(&model, cfg, gsched).expect("lower_mhc");
    let mut m_cpu = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
    let mut m_met = State::new(metal.clone(), mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
    mp.init_mhc(&mut m_cpu, 42, 0.08, 0.22).unwrap();
    mp.init_mhc(&mut m_met, 42, 0.08, 0.22).unwrap();
    let tokens: Vec<u32> = (0..16).map(|i| (i * 11 + 3) % 256).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 11 + 7) % 256).collect();
    let mut m_first = 0.0f64;
    let mut m_last = 0.0f64;
    for step in 0..6u64 {
        let (nc, cl) = mp.step_mhc(m_cpu, &tokens, &labels, 500 + step).unwrap();
        let (nm, ml) = mp.step_mhc(m_met, &tokens, &labels, 500 + step).unwrap();
        m_cpu = nc;
        m_met = nm;
        let rel = (cl - ml).abs() / (1.0 + cl.abs());
        assert!(
            cl.is_finite() && ml.is_finite() && rel < 5.0e-2,
            "mhc metal step={step} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
        );
        if step == 0 {
            m_first = ml;
        }
        m_last = ml;
    }
    assert!(
        m_last < m_first - 0.15,
        "mhc metal loss drop: {m_first:.4} -> {m_last:.4}"
    );

    // Compare the expert weights after a Muon step. Forward loss alone
    // cannot detect an optimizer mismatch on the first step.
    let muon = lower_mhc(
        &model,
        MhcCfg {
            mode: bayesop::lower::OptMode::Polar,
            ..cfg
        },
        gsched,
    )
    .unwrap();
    let mut cpu = State::new(Cpu, muon.plan.clone(), &muon.specs, Vec::new()).unwrap();
    let mut gpu = State::new(metal.clone(), muon.plan.clone(), &muon.specs, Vec::new()).unwrap();
    muon.init_mhc(&mut cpu, 42, 0.08, 0.22).unwrap();
    muon.init_mhc(&mut gpu, 42, 0.08, 0.22).unwrap();
    let (cpu, _) = muon.step_mhc(cpu, &tokens, &labels, 500).unwrap();
    let (gpu, _) = muon.step_mhc(gpu, &tokens, &labels, 500).unwrap();
    for layer in &muon.slots.layers {
        for slot in [layer.moe.w_gu, layer.moe.w_dn] {
            let len = (slot.in_dim * slot.out_dim) as usize;
            let expected = cpu.read_f32(slot.w, len).unwrap();
            let actual = gpu.read_f32(slot.w, len).unwrap();
            for (a, b) in actual.iter().zip(expected) {
                assert!(
                    (a - b).abs() < 1e-3,
                    "expert Muon weight: CPU={b}, Metal={a}"
                );
            }
        }
    }

    // 3. 4-chunk cross-chunk streaming mHC4 on Metal 4 vs Cpu.
    let smodel = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 4,
        top_k: 2,
        context: 32,
        chunk_rows: 8,
        yarn: YarnConfig::for_context(8, 32, 10_000.0),
        head: HeadKind::UniformNegs {
            vocab: 128,
            negs: 8,
        },
        arch: Default::default(),
    };
    let sp = lower_stream(&smodel, cfg, gsched).expect("lower_stream");
    let mut s_cpu = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
    let mut s_met = State::new(metal, sp.plan.clone(), &sp.specs, Vec::new()).unwrap();
    sp.init_stream(&mut s_cpu, 77, 0.08, 0.22).unwrap();
    sp.init_stream(&mut s_met, 77, 0.08, 0.22).unwrap();
    let s_toks: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % 128).collect();
    let s_lbls: Vec<u32> = (0..32).map(|i| (i * 7 + 11) % 128).collect();
    let mut s_first = 0.0f64;
    let mut s_last = 0.0f64;
    for step in 0..6u64 {
        let (nc, cl) = sp
            .step_stream(s_cpu, &s_toks, &s_lbls, 900 + step * 17)
            .unwrap();
        let (nm, ml) = sp
            .step_stream(s_met, &s_toks, &s_lbls, 900 + step * 17)
            .unwrap();
        s_cpu = nc;
        s_met = nm;
        let rel = (cl - ml).abs() / (1.0 + cl.abs());
        assert!(
            cl.is_finite() && ml.is_finite() && rel < 5.0e-2,
            "stream metal step={step} cpu={cl:.5} metal={ml:.5} rel={rel:.3e}"
        );
        if step == 0 {
            s_first = ml;
        }
        s_last = ml;
    }
    assert!(
        s_last < s_first - 0.1,
        "stream metal loss drop: {s_first:.4} -> {s_last:.4}"
    );
    let kw = (smodel.kv_heads * smodel.head_dim) as usize;
    for lyr in &sp.slots.layers {
        let dk = s_met.read_f32(lyr.dk_cache, kw * 32).unwrap();
        let dv = s_met.read_f32(lyr.dv_cache, kw * 32).unwrap();
        assert!(
            dk.iter().all(|&v| v == 0.0) && dv.iter().all(|&v| v == 0.0),
            "stream metal dkv cache not zeroed after chunk 0"
        );
    }
    eprintln!(
        "mhc_metal PASS: gumbel {r_first:.4}->{r_last:.4} | mhc {m_first:.4}->{m_last:.4} | stream {s_first:.4}->{s_last:.4}"
    );
}

#[test]
fn krig_metal() {
    use ::executor::target::{Cpu, State};
    use ::krig::krig::{KrigCfg, KrigShape, krig_indices, lower_krig};
    use baux::semantics::optimizer::krig::{KrigKernel, LocalKrig};
    use std::time::Instant;

    let Ok(metal) = Metal::shared() else { return };
    let shape = KrigShape {
        queries: 16,
        k: 16,
        dim: 32,
    };
    let cfg = KrigCfg {
        kernel: KrigKernel::Matern52,
        lengthscale: 2.0,
        nugget: 1.0e-3,
        lip: 1.5,
        spd_steps: 64,
        spd_tol: 1.0e-5,
    };
    let kp = lower_krig(shape, cfg, TileSchedule::default()).unwrap();
    let (qidx, pi, pj) = krig_indices(shape.queries, shape.k);
    let (qn, kn, dn) = (shape.queries as usize, shape.k as usize, shape.dim as usize);
    let mut xs = vec![0.0f32; qn * kn * dn];
    let mut qs = vec![0.0f32; qn * dn];
    let mut ys = vec![0.0f32; qn * kn];
    for q in 0..qn {
        for c_i in 0..dn {
            qs[q * dn + c_i] = ((q * 11 + c_i * 3) as f32 * 0.23).sin();
        }
        for i in 0..kn {
            let si = if q == 1 && i == 1 { 0 } else { i };
            for c_i in 0..dn {
                xs[(q * kn + i) * dn + c_i] =
                    ((q * 17 + si * 7 + c_i * 5) as f32 * 0.37).cos() * 0.6;
            }
            ys[q * kn + i] = ((q * 13 + si * 5) as f32 * 0.41).sin() * 2.0;
        }
    }
    let mut cs = State::new(Cpu, kp.plan.clone(), &kp.specs, Vec::new()).unwrap();
    let mut ms = State::new(metal.clone(), kp.plan.clone(), &kp.specs, Vec::new()).unwrap();
    for st in [&mut cs] {
        st.write_f32(kp.slots.xs, &xs).unwrap();
        st.write_f32(kp.slots.qs, &qs).unwrap();
        st.write_f32(kp.slots.ys, &ys).unwrap();
        st.write_u32(kp.slots.qidx, &qidx).unwrap();
        st.write_u32(kp.slots.pi, &pi).unwrap();
        st.write_u32(kp.slots.pj, &pj).unwrap();
    }
    ms.write_f32(kp.slots.xs, &xs).unwrap();
    ms.write_f32(kp.slots.qs, &qs).unwrap();
    ms.write_f32(kp.slots.ys, &ys).unwrap();
    ms.write_u32(kp.slots.qidx, &qidx).unwrap();
    ms.write_u32(kp.slots.pi, &pi).unwrap();
    ms.write_u32(kp.slots.pj, &pj).unwrap();
    cs = cs.run().unwrap();
    ms = ms.run().unwrap();
    let cm = cs.read_f32(kp.slots.mean, qn).unwrap();
    let mm = ms.read_f32(kp.slots.mean, qn).unwrap();
    let cv = cs.read_f32(kp.slots.var, qn).unwrap();
    let mv = ms.read_f32(kp.slots.var, qn).unwrap();
    let cc = cs.read_f32(kp.slots.cone, qn).unwrap();
    let mc = ms.read_f32(kp.slots.cone, qn).unwrap();
    let mut max_em = 0.0f32;
    let mut max_ev = 0.0f32;
    let mut max_ec = 0.0f32;
    let mut max_rv = 0.0f32;
    for q in 0..qn {
        max_em = max_em.max((cm[q] - mm[q]).abs());
        let dv = (cv[q] - mv[q]).abs();
        max_ev = max_ev.max(dv);
        max_rv = max_rv.max(dv / (1.0 + cv[q].abs()));
        max_ec = max_ec.max((cc[q] - mc[q]).abs());
    }
    assert!(max_em < 5.0e-3, "krig mean cpu vs metal: {max_em}");
    assert!(
        max_rv < 1.0e-2,
        "krig var rel cpu vs metal: abs={max_ev} rel={max_rv}"
    );
    assert!(max_ec < 1.0e-4, "krig cone cpu vs metal: {max_ec}");
    // Pre-warmed latency benchmark at Q=256, k=16, dim=64.
    let bshape = KrigShape {
        queries: 256,
        k: 16,
        dim: 64,
    };
    let bkp = lower_krig(bshape, cfg, TileSchedule::default()).unwrap();
    let (bq, bpi, bpj) = krig_indices(256, 16);
    let bxs = vec![0.1f32; 256 * 16 * 64];
    let bqs = vec![0.2f32; 256 * 64];
    let bys = vec![0.3f32; 256 * 16];
    let mut bms = State::new(metal, bkp.plan, &bkp.specs, Vec::new()).unwrap();
    bms.write_f32(bkp.slots.xs, &bxs).unwrap();
    bms.write_f32(bkp.slots.qs, &bqs).unwrap();
    bms.write_f32(bkp.slots.ys, &bys).unwrap();
    bms.write_u32(bkp.slots.qidx, &bq).unwrap();
    bms.write_u32(bkp.slots.pi, &bpi).unwrap();
    bms.write_u32(bkp.slots.pj, &bpj).unwrap();
    bms = bms.run().unwrap(); // warmup
    let t0 = Instant::now();
    for _ in 0..5 {
        bms = bms.run().unwrap();
    }
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
    let x64 = vec![0.1f64; 16 * 64];
    let q64 = vec![0.2f64; 64];
    let y64 = vec![0.3f64; 16];
    let t1 = Instant::now();
    for _ in 0..256 {
        let lk = LocalKrig::fit_flat(&x64, 64, 16, &y64, cfg.kernel, 2.0, 1.0e-3).unwrap();
        std::hint::black_box(lk.predict_point(&x64, 64, &q64));
    }
    let cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "krig_metal parity: mean={max_em:.2e} var={max_ev:.2e} cone={max_ec:.2e} | Q=256 k=16 d=64 gpu={gpu_ms:.2}ms cpu={cpu_ms:.2}ms"
    );
}

#[test]
fn bo_metal() {
    use ::bo::bo::{BoCfg, BoShape, bo_indices, lower_bo};
    use ::executor::target::{Cpu, State};
    use baux::semantics::neighbor::UncertaintyLaw;

    let Ok(metal) = Metal::shared() else { return };
    let shape = BoShape {
        regions: 4,
        qtr: 8,
        k: 8,
        dim: 16,
    };
    for law in [
        UncertaintyLaw::InversePrecision,
        UncertaintyLaw::BiasVariance,
        UncertaintyLaw::Geometric,
    ] {
        let cfg = BoCfg {
            epistemic: 0.75,
            aleatoric: 0.04,
            law,
            aff_a: -0.15,
            aff_b: 1.25,
            aff_c: 0.85,
            beta: 1.96,
        };
        let bp = lower_bo(shape, cfg).unwrap();
        let (trid, qidx) = bo_indices(shape);
        let m = shape.regions as usize;
        let q = shape.queries() as usize;
        let k = shape.k as usize;
        let d = shape.dim as usize;
        let qk = q * k;

        let cen: Vec<f32> = (0..m * d)
            .map(|i| ((i * 7 + 3) % 19) as f32 / 19.0)
            .collect();
        let rad: Vec<f32> = vec![0.25; m * d];
        let lo: Vec<f32> = vec![0.0; d];
        let hi: Vec<f32> = vec![1.0; d];
        let udraw: Vec<f32> = (0..q * d)
            .map(|i| ((i * 11 + 5) % 23) as f32 / 23.0)
            .collect();
        let mask: Vec<f32> = (0..q * d)
            .map(|i| if (i + 1) % 3 != 0 { 1.0 } else { 0.0 })
            .collect();
        let xs: Vec<f32> = (0..qk * d)
            .map(|i| ((i * 13 + 7) % 29) as f32 / 29.0)
            .collect();
        let ard: Vec<f32> = (0..d).map(|c_i| 0.5 + 0.1 * (c_i as f32)).collect();
        let sscale: Vec<f32> = (0..qk).map(|i| 0.8 + 0.1 * ((i % 5) as f32)).collect();
        let nvar: Vec<f32> = (0..qk).map(|i| 0.01 * ((i % 4) as f32 + 1.0)).collect();
        let ys: Vec<f32> = (0..qk)
            .map(|i| (((i * 17 + 2) % 31) as f32 / 15.5) - 1.0)
            .collect();
        let znorm: Vec<f32> = (0..qk)
            .map(|i| (((i * 19 + 1) % 37) as f32 / 18.5) - 1.0)
            .collect();

        let mut cs = State::new(Cpu, bp.plan.clone(), &bp.specs, Vec::new()).unwrap();
        let mut ms = State::new(metal.clone(), bp.plan, &bp.specs, Vec::new()).unwrap();
        for st_f32 in [
            (bp.slots.cen, &cen),
            (bp.slots.rad, &rad),
            (bp.slots.lo, &lo),
            (bp.slots.hi, &hi),
            (bp.slots.udraw, &udraw),
            (bp.slots.mask, &mask),
            (bp.slots.xs, &xs),
            (bp.slots.ard, &ard),
            (bp.slots.sscale, &sscale),
            (bp.slots.nvar, &nvar),
            (bp.slots.ys, &ys),
            (bp.slots.znorm, &znorm),
        ] {
            cs.write_f32(st_f32.0, st_f32.1).unwrap();
            ms.write_f32(st_f32.0, st_f32.1).unwrap();
        }
        for st_u32 in [(bp.slots.trid, &trid), (bp.slots.qidx, &qidx)] {
            cs.write_u32(st_u32.0, st_u32.1).unwrap();
            ms.write_u32(st_u32.0, st_u32.1).unwrap();
        }
        cs = cs.run().unwrap();
        ms = ms.run().unwrap();

        for (slot, n, label) in [
            (bp.slots.qs, q * d, "qs"),
            (bp.slots.mean, q, "mean"),
            (bp.slots.se, q, "se"),
            (bp.slots.l2, q, "l2"),
            (bp.slots.ucb, q, "ucb"),
            (bp.slots.ts, q, "ts"),
            (bp.slots.trbest, m, "trbest"),
        ] {
            let cv = cs.read_f32(slot, n).unwrap();
            let mv = ms.read_f32(slot, n).unwrap();
            for i in 0..n {
                let err = (cv[i] - mv[i]).abs();
                assert!(
                    err < 2.0e-4,
                    "bo_metal {law:?} {label}[{i}] cpu={} metal={} err={err}",
                    cv[i],
                    mv[i]
                );
            }
        }
    }
}

#[test]
fn nan_metal() {
    use ::belief::belief::ctrl_guard;
    use ::executor::target::{CTRL_LEN, Cpu, State};
    use ::plan::plan::{PlanBuilder, PlanStep, Sharding};
    use bayesop::lower::dense::{gated_norm, gated_polya, gated_step};

    let Ok(metal) = Metal::shared() else { return };

    // 1. ctrl_guard on NaN, +Inf, -Inf, 0.0, negative loss.
    let gspec = ctrl_guard("m_guard");
    let v1 = ViewSpec::contiguous(&[1], 4).unwrap();
    let (b, lsum) = PlanBuilder::new("nan_guard").persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, ema0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, bk0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, sc0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, acc0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, ema1) = b.linear(ema0).unwrap();
    let (b, bk1) = b.linear(bk0).unwrap();
    let (b, sc1) = b.linear(sc0).unwrap();
    let (b, acc1) = b.linear(acc0).unwrap();
    let plan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "m_guard",
                spec_idx: 0,
                dims: vec![],
                scalars: vec![0.5, 0.9, 1.5, 1.0],
            },
            reads: vec![lsum, ema0, bk0, acc0],
            writes: vec![ema1, bk1, sc1, acc1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    let specs = vec![(gspec, TileSchedule::default())];
    for (label, bad_loss) in [
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
        ("neg_inf", f32::NEG_INFINITY),
    ] {
        let mut cs = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
        let mut ms = State::new(metal.clone(), plan.clone(), &specs, Vec::new()).unwrap();
        for st_acc in [0.0f32, 1.0f32] {
            cs.write_f32(lsum, &[bad_loss]).unwrap();
            cs.write_f32(ema0, &[3.0]).unwrap();
            cs.write_f32(bk0, &[0.0]).unwrap();
            cs.write_f32(acc0, &[st_acc]).unwrap();
            ms.write_f32(lsum, &[bad_loss]).unwrap();
            ms.write_f32(ema0, &[3.0]).unwrap();
            ms.write_f32(bk0, &[0.0]).unwrap();
            ms.write_f32(acc0, &[st_acc]).unwrap();
            cs = cs.run().unwrap();
            ms = ms.run().unwrap();
            let c_sc = cs.read_f32(sc0, 1).unwrap()[0];
            let m_sc = ms.read_f32(sc0, 1).unwrap()[0];
            let m_bk = ms.read_f32(bk0, 1).unwrap()[0];
            let m_ema = ms.read_f32(ema0, 1).unwrap()[0];
            let m_acc = ms.read_f32(acc0, 1).unwrap()[0];
            assert_eq!(c_sc, 0.0, "cpu ctrl_guard failed on {label} acc={st_acc}");
            assert_eq!(
                m_sc, 0.0,
                "metal ctrl_guard failed on {label} acc={st_acc}: scale={m_sc} bk={m_bk} ema={m_ema} acc={m_acc}"
            );
            assert_eq!(m_bk, 1.0, "metal ctrl_guard bk on {label} acc={st_acc}");
            assert_eq!(m_ema, 3.0, "metal ctrl_guard ema on {label} acc={st_acc}");
            assert_eq!(
                m_acc, st_acc,
                "metal ctrl_guard acc on {label} acc={st_acc}"
            );
        }
    }

    // 2. gated_step on NaN / +Inf / -Inf updates with gscale=1.0.
    let v4 = ViewSpec::contiguous(&[2, 2], 4).unwrap();
    let vc = ViewSpec::contiguous(&[CTRL_LEN as u64], 4).unwrap();
    let (b, w0) = PlanBuilder::new("nan_step").persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v4,
        Sharding::Replicated,
    );
    let (b, u0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v4,
        Sharding::Replicated,
    );
    let (b, ctrl) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vc,
        Sharding::Replicated,
    );
    let (b, gs) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, w1) = b.linear(w0).unwrap();
    let splan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "gated_step",
                spec_idx: 0,
                dims: vec![("m", 2), ("n", 2)],
                scalars: vec![0.0, 0.01, 1.0],
            },
            reads: vec![w0, u0, ctrl, gs],
            writes: vec![w1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    let sspecs = vec![(gated_step(), TileSchedule::default())];
    let mut ms = State::new(metal.clone(), splan, &sspecs, Vec::new()).unwrap();
    let w_init = [1.0f32, -2.0, 3.0, -4.0];
    let u_bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e-40];
    let mut cv = [0.0f32; CTRL_LEN];
    cv[0] = 0.1;
    ms.write_f32(w0, &w_init).unwrap();
    ms.write_f32(u0, &u_bad).unwrap();
    ms.write_f32(ctrl, &cv).unwrap();
    ms.write_f32(gs, &[1.0]).unwrap();
    ms = ms.run().unwrap();
    let w_out = ms.read_f32(w0, 4).unwrap();
    for i in 0..3 {
        assert_eq!(
            w_out[i], w_init[i],
            "metal gated_step corrupted lane {i} on non-finite upd: got {}",
            w_out[i]
        );
    }
    assert!(w_out[3].is_finite(), "subnormal lane 3 non-finite");

    // 3. spd_tiny with NaN / Inf entry on Metal 4.
    let v_spd = ViewSpec::contiguous(&[1, 4, 4], 4).unwrap();
    let (b, g0) = PlanBuilder::new("nan_spd").persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v_spd,
        Sharding::Replicated,
    );
    let (b, q0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v_spd,
        Sharding::Replicated,
    );
    let (b, i0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v_spd,
        Sharding::Replicated,
    );
    let (b, q1) = b.linear(q0).unwrap();
    let (b, i1) = b.linear(i0).unwrap();
    let spd_plan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "spd_tiny",
                spec_idx: 0,
                dims: vec![("batch", 1), ("dim", 4), ("steps", 20)],
                scalars: vec![1.0e-2, 1.0e-4],
            },
            reads: vec![g0],
            writes: vec![q1, i1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    let sp = ops::spd_tiny(TileSchedule::default());
    let sc = sp.schedule;
    let spd_specs = vec![(sp, sc)];
    let mut ms = State::new(metal.clone(), spd_plan.clone(), &spd_specs, Vec::new()).unwrap();
    let mut g_bad = vec![0.0f32; 16];
    for i in 0..4 {
        g_bad[i * 4 + i] = 2.0;
    }
    g_bad[0] = f32::NAN;
    g_bad[5] = f32::INFINITY;
    ms.write_f32(g0, &g_bad).unwrap();
    ms = ms.run().unwrap();
    let q_out = ms.read_f32(q0, 16).unwrap();
    let inv_out = ms.read_f32(i0, 16).unwrap();
    assert!(
        q_out.iter().all(|v| v.is_finite()) && inv_out.iter().all(|v| v.is_finite()),
        "metal spd_tiny failed to sanitize NaN/Inf: q={q_out:?} inv={inv_out:?}"
    );

    // 3b. Scale-invariant spd_tiny at 1e-11 (right-side dy covariance
    // regime).
    let mut g_tiny = vec![0.0f32; 16];
    g_tiny[0] = 1.0e-11;
    g_tiny[5] = 1.0e-13;
    g_tiny[10] = 1.0e-13;
    g_tiny[15] = 1.0e-13;
    let mut cs = State::new(Cpu, spd_plan, &spd_specs, Vec::new()).unwrap();
    cs.write_f32(g0, &g_tiny).unwrap();
    ms.write_f32(g0, &g_tiny).unwrap();
    cs = cs.run().unwrap();
    ms = ms.run().unwrap();
    let cq = cs.read_f32(q0, 16).unwrap();
    let mq = ms.read_f32(q0, 16).unwrap();
    let ci = cs.read_f32(i0, 16).unwrap();
    let mi = ms.read_f32(i0, 16).unwrap();
    assert!(
        mi[0] / mi[5] < 0.05,
        "metal spd_tiny collapsed 1e-11 spike: inv_diag=[{}, {}]",
        mi[0],
        mi[5]
    );
    for k in 0..16 {
        let rel_q = (cq[k] - mq[k]).abs() / cq[k].abs().max(1.0);
        let rel_i = (ci[k] - mi[k]).abs() / ci[k].abs().max(1.0);
        assert!(
            rel_q < 1.0e-3 && rel_i < 1.0e-3,
            "spd_tiny 1e-11 CPU/Metal drift at {k}: q=({},{}) inv=({},{})",
            cq[k],
            mq[k],
            ci[k],
            mi[k]
        );
    }

    // 4. gated_polya on NaN, +Inf, -Inf, and huge finite (1e20) gradients.
    let v2 = ViewSpec::contiguous(&[2], 4).unwrap();
    let (b, pw0) = PlanBuilder::new("nan_polya").persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v4,
        Sharding::Replicated,
    );
    let (b, pm0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v4,
        Sharding::Replicated,
    );
    let (b, pg0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v4,
        Sharding::Replicated,
    );
    let (b, pp0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v2,
        Sharding::Replicated,
    );
    let (b, pc0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vc,
        Sharding::Replicated,
    );
    let (b, pgs) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, pw1) = b.linear(pw0).unwrap();
    let (b, pm1) = b.linear(pm0).unwrap();
    let pplan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "gated_polya",
                spec_idx: 0,
                dims: vec![("m", 2), ("n", 2)],
                scalars: vec![0.9, 1.0e-3, 0.0, 0.0],
            },
            reads: vec![pw0, pm0, pg0, pp0, pc0, pgs],
            writes: vec![pw1, pm1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    let pspecs = vec![(gated_polya(), TileSchedule::default())];
    let mut pms = State::new(metal.clone(), pplan, &pspecs, Vec::new()).unwrap();
    let pw_init = [1.0f32, -2.0, 3.0, -4.0];
    let pm_init = [0.0f32, 0.0, 0.0, 0.0];
    let pg_bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e20];
    pms.write_f32(pw0, &pw_init).unwrap();
    pms.write_f32(pm0, &pm_init).unwrap();
    pms.write_f32(pg0, &pg_bad).unwrap();
    pms.write_f32(pp0, &[1.0, 1.0]).unwrap();
    pms.write_f32(pc0, &cv).unwrap();
    pms.write_f32(pgs, &[1.0]).unwrap();
    pms = pms.run().unwrap();
    let pw_out = pms.read_f32(pw0, 4).unwrap();
    let pm_out = pms.read_f32(pm0, 4).unwrap();
    for i in 0..3 {
        assert_eq!(
            pw_out[i], pw_init[i],
            "metal gated_polya corrupted w lane {i}: {}",
            pw_out[i]
        );
        assert_eq!(
            pm_out[i], pm_init[i],
            "metal gated_polya corrupted msg lane {i}: {}",
            pm_out[i]
        );
    }
    assert!(
        pw_out[3].is_finite() && (pw_out[3] - (-4.4)).abs() < 1.0e-3,
        "metal gated_polya 1e20 lane expected ~-4.4, got {}",
        pw_out[3]
    );

    // 5. gated_norm on NaN, +Inf, -Inf, and 1e20 gradients.
    let v4_1d = ViewSpec::contiguous(&[4], 4).unwrap();
    let (b, nw0) = PlanBuilder::new("nan_norm").persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v4_1d,
        Sharding::Replicated,
    );
    let (b, ng0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v4_1d,
        Sharding::Replicated,
    );
    let (b, nc0) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        vc,
        Sharding::Replicated,
    );
    let (b, ngs) = b.persistent(
        baux::semantics::arena::BlockLayout::f32(),
        v1,
        Sharding::Replicated,
    );
    let (b, nw1) = b.linear(nw0).unwrap();
    let nplan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "gated_norm",
                spec_idx: 0,
                dims: vec![("d", 4)],
                scalars: vec![],
            },
            reads: vec![nw0, ng0, nc0, ngs],
            writes: vec![nw1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    let nspecs = vec![(gated_norm(), TileSchedule::default())];
    let mut nms = State::new(metal, nplan, &nspecs, Vec::new()).unwrap();
    let nw_init = [1.0f32, 1.5, 2.0, 1.0];
    let mut ncv = [0.0f32; CTRL_LEN];
    ncv[::executor::target::CTRL_NLR] = 0.1;
    nms.write_f32(nw0, &nw_init).unwrap();
    nms.write_f32(ng0, &pg_bad).unwrap();
    nms.write_f32(nc0, &ncv).unwrap();
    nms.write_f32(ngs, &[1.0]).unwrap();
    nms = nms.run().unwrap();
    let nw_out = nms.read_f32(nw0, 4).unwrap();
    for i in 0..3 {
        assert_eq!(
            nw_out[i], nw_init[i],
            "metal gated_norm corrupted lane {i}: {}",
            nw_out[i]
        );
    }
    assert!(
        nw_out[3].is_finite() && (nw_out[3] - 0.9).abs() < 1.0e-3,
        "metal gated_norm 1e20 lane expected ~0.9, got {}",
        nw_out[3]
    );
}

#[test]
fn lowprec_metal() {
    use ::executor::target::{Cpu, State};
    use ::ops::ops;
    use ::plan::plan::{PlanBuilder, PlanOp, PlanStep, Sharding};
    use ::uop::uop::DType;
    use baux::semantics::arena::{ArenaLane, BlockLayout};

    let Ok(metal) = Metal::shared() else { return };
    let (m, n, k) = (32u32, 32u32, 32u32);
    let a_dat: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 13 + 3) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let b_dat: Vec<f32> = (0..(k * n))
        .map(|i| (((i * 7 + 5) % 89) as f32 - 44.0) * 0.01)
        .collect();
    let gsched = TileSchedule::metal4_tops(32, 32, 4, false);
    for (dt, name) in [(DType::F16, "f16"), (DType::Bf16, "bf16")] {
        let v_a = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
        let v_b = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 4).unwrap();
        let v_ah = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 2).unwrap();
        let v_bh = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 2).unwrap();
        let v_c = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
        let (b, src_a) =
            PlanBuilder::new("low_prec").persistent(BlockLayout::f32(), v_a, Sharding::Replicated);
        let (b, src_b) = b.persistent(BlockLayout::f32(), v_b, Sharding::Replicated);
        let (b, dst_c) = b.persistent(BlockLayout::f32(), v_c, Sharding::Replicated);
        let (b, dst_c1) = b.linear(dst_c).unwrap();
        let (b, tmp_a) = b.scratch(BlockLayout::f16(), v_ah, ArenaLane::Compute);
        let (b, tmp_b) = b.scratch(BlockLayout::f16(), v_bh, ArenaLane::Compute);
        let plan = b
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: if dt == DType::Bf16 {
                        "cast_bf16"
                    } else {
                        "cast_f16"
                    },
                    spec_idx: 0,
                    dims: vec![("m", m), ("n", k)],
                    scalars: vec![],
                },
                reads: vec![src_a],
                writes: vec![tmp_a],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: if dt == DType::Bf16 {
                        "cast_bf16"
                    } else {
                        "cast_f16"
                    },
                    spec_idx: 0,
                    dims: vec![("m", k), ("n", n)],
                    scalars: vec![],
                },
                reads: vec![src_b],
                writes: vec![tmp_b],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .step(PlanStep {
                op: PlanOp::Kernel {
                    name: if dt == DType::Bf16 {
                        "bgemm_nt_bf16"
                    } else {
                        "bgemm_nt_h16"
                    },
                    spec_idx: 1,
                    dims: vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
                    scalars: vec![],
                },
                reads: vec![tmp_a, tmp_b],
                writes: vec![dst_c1],
                lane: ArenaLane::Compute,
                barrier: true,
            })
            .compile()
            .unwrap();
        let cspec = ops::cast_dtype(dt);
        let specs = vec![
            (cspec.clone(), cspec.schedule),
            (ops::bgemm_dtype(dt, false, true, false, gsched), gsched),
        ];
        let mut cs = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
        let mut ms = State::new(metal.clone(), plan, &specs, Vec::new()).unwrap();
        cs.write_f32(src_a, &a_dat).unwrap();
        cs.write_f32(src_b, &b_dat).unwrap();
        ms.write_f32(src_a, &a_dat).unwrap();
        ms.write_f32(src_b, &b_dat).unwrap();
        cs = cs.run().unwrap();
        ms = ms.run().unwrap();
        let cc = cs.read_f32(dst_c, (m * n) as usize).unwrap();
        let mc = ms.read_f32(dst_c, (m * n) as usize).unwrap();
        let err = cc
            .iter()
            .zip(mc.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1.0e-3, "{name} cpu vs metal max_err={err}");
        eprintln!("lowprec_metal {name}: max_err={err:.2e} ok");
    }
    // Verify deterministic split-K `bgemm_sk_bf16` + `splitk_sum` CPU vs
    // Metal 4 parity.
    let (m, n, k, splits) = (64u32, 64u32, 320u32, 4u32);
    let a_dat: Vec<f32> = (0..(m * k) as usize)
        .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let b_dat: Vec<f32> = (0..(n * k) as usize)
        .map(|i| (((i * 29 + 11) % 89) as f32 - 44.0) * 0.01)
        .collect();
    let gsched = TileSchedule::metal4_tops(64, 64, 4, true);
    let cspec = ops::cast_dtype(DType::Bf16);
    let sspec = ops::splitk_sum();
    let specs = vec![
        (cspec.clone(), cspec.schedule),
        (ops::bgemm_splitk(DType::Bf16, gsched), gsched),
        (sspec.clone(), sspec.schedule),
    ];
    let mut b = PlanBuilder::new("split_k");
    let va = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
    let vb = ViewSpec::contiguous(&[u64::from(n), u64::from(k)], 4).unwrap();
    let vah = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 2).unwrap();
    let vbh = ViewSpec::contiguous(&[u64::from(n), u64::from(k)], 2).unwrap();
    let vp = ViewSpec::contiguous(&[u64::from(splits), u64::from(m), u64::from(n)], 4).unwrap();
    let vc = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
    let (nb, src_a) = b.persistent(BlockLayout::f32(), va, Sharding::Replicated);
    let (nb, src_b) = nb.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
    let (nb, dst_c) = nb.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
    let (nb, dst_c1) = nb.linear(dst_c).unwrap();
    let (nb, ah) = nb.scratch(BlockLayout::f16(), vah, ArenaLane::Compute);
    let (nb, bh) = nb.scratch(BlockLayout::f16(), vbh, ArenaLane::Compute);
    let (nb, part) = nb.scratch(BlockLayout::f32(), vp, ArenaLane::Compute);
    b = nb;
    let plan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "cast_bf16",
                spec_idx: 0,
                dims: vec![("m", m), ("n", k)],
                scalars: vec![],
            },
            reads: vec![src_a],
            writes: vec![ah],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "cast_bf16",
                spec_idx: 0,
                dims: vec![("m", n), ("n", k)],
                scalars: vec![],
            },
            reads: vec![src_b],
            writes: vec![bh],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "bgemm_sk_bf16",
                spec_idx: 1,
                dims: vec![("splits", splits), ("m", m), ("n", n), ("k", k)],
                scalars: vec![],
            },
            reads: vec![ah, bh],
            writes: vec![part],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "splitk_sum",
                spec_idx: 2,
                dims: vec![("splits", splits), ("inner", m * n)],
                scalars: vec![],
            },
            reads: vec![part],
            writes: vec![dst_c1],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .compile()
        .unwrap();
    let mut cs = State::new(Cpu, plan.clone(), &specs, Vec::new()).unwrap();
    let mut ms = State::new(metal.clone(), plan, &specs, Vec::new()).unwrap();
    cs.write_f32(src_a, &a_dat).unwrap();
    cs.write_f32(src_b, &b_dat).unwrap();
    ms.write_f32(src_a, &a_dat).unwrap();
    ms.write_f32(src_b, &b_dat).unwrap();
    cs = cs.run().unwrap();
    ms = ms.run().unwrap();
    let cc = cs.read_f32(dst_c, (m * n) as usize).unwrap();
    let mc = ms.read_f32(dst_c, (m * n) as usize).unwrap();
    let err = cc
        .iter()
        .zip(mc.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1.0e-2, "splitk_bf16 cpu vs metal max_err={err}");
    eprintln!("lowprec_metal splitk_bf16: max_err={err:.2e} ok");
}

#[test]
fn test_tunewire() {
    use ::executor::target::State;
    use bayesop::lower::OptMode;
    use bayesop::{GraphSpec, TrainCfg, lower_train};

    let Ok(rt) = Runtime::shared() else { return };
    let Ok(target) = Metal::shared() else { return };
    let graph = GraphSpec::dense_transformer(32, 1, 4, 4, 32, 48);
    let cfg = TrainCfg::for_seq(32, OptMode::BlockPolar);
    let gsched = TileSchedule::metal4_tops(32, 32, 4, false);
    let mut tp = lower_train(&graph, cfg, gsched).unwrap();
    let orig_specs = tp.specs.clone();
    let path = std::env::temp_dir().join(format!("baux_tunewire_{}.json", std::process::id()));
    let _guard = TempGuard(path.clone());
    let _ = std::fs::remove_file(&path);

    let updated1 = tune_plan(Arc::clone(&rt), &tp.plan, &mut tp.specs, &path, 4).unwrap();
    assert!(updated1 > 0, "tune_plan must tune >= 1 PolyPolar kernel");
    assert!(path.exists(), "tune_plan did not write a manifest");
    let tuned1: Vec<TileSchedule> = tp.specs.iter().map(|(s, _)| s.schedule).collect();

    let mut specs2 = orig_specs;
    let t0 = std::time::Instant::now();
    let updated2 = tune_plan(Arc::clone(&rt), &tp.plan, &mut specs2, &path, 4).unwrap();
    let hit_ms = t0.elapsed().as_secs_f64() * 1e3;
    let tuned2: Vec<TileSchedule> = specs2.iter().map(|(s, _)| s.schedule).collect();
    assert_eq!(updated2, updated1);
    assert_eq!(tuned2, tuned1, "manifest cache hit must replay schedules");

    let mut st = State::new(target, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut st, 17, 1e-3, 1e-3).unwrap();
    st.write_f32(tp.slots.emb_prec, &vec![0.0f32; tp.width as usize])
        .unwrap();
    let toks: Vec<u32> = (0..32).map(|i| i % 48).collect();
    let lbls: Vec<u32> = (0..32).map(|i| (i + 1) % 48).collect();
    tp.set_lr(&mut st, 1e-3, 1e-3, 1.0).unwrap();
    tp.write_batch(&mut st, &toks, &lbls).unwrap();
    let st = st.run().unwrap();
    let nll = st.read_f32(tp.slots.nll, 32).unwrap();
    assert!(nll.iter().all(|v| v.is_finite()), "non-finite NLL");
    eprintln!("test_tunewire: updated={updated1} cache_hit={hit_ms:.1}ms ok");
}

#[test]
fn test_proxygemm() {
    let Ok(_rt) = Runtime::shared() else { return };
    let g = ops::bgemm_bf16(
        false,
        false,
        false,
        TileSchedule::metal4_tops(64, 64, 8, false),
    );
    let env = vec![("batch", 8u32), ("m", 128), ("n", 128), ("k", 128)];
    let (f32s, u32s) = synth_bufs(&g, &env).unwrap();
    let target = IrMetalTarget::new(g, env, Vec::new(), f32s, u32s, 4).unwrap();
    let mut sched = TileSchedule::metal4_tops(64, 128, 8, false);
    sched.bk = 32;
    let mut full = target.base().clone();
    full.schedule = sched;
    full.validate().unwrap();
    let ctx = ShapeContext::new(128, 128, 8, 128);
    let (handle, stats) = target.audit(full.schedule, ctx).unwrap();
    assert_eq!((stats.spill_bytes, stats.fp_atomics), (0, 0));
    target.verify(&handle, ctx).unwrap();
}

#[test]
fn test_profguide() {
    use super::tune_profiled;
    use ::executor::target::State;
    use ::uop::uop::DType;
    use bayesop::{GraphSpec, OptMode, TrainCfg, lower_train};

    let target = Metal::shared().unwrap();
    let rt = Arc::clone(target.runtime());
    let g = GraphSpec::dense_transformer(64, 2, 2, 1, 64, 64);
    let mut cfg = TrainCfg::for_seq(32, OptMode::BlockPolar);
    cfg.gemm_dtype = Some(DType::F32);
    let mut tp = lower_train(&g, cfg, TileSchedule::metal4_tops(32, 32, 4, false)).unwrap();
    let mut st = State::new(target, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    // keep tp mutable for plan step remapping during profile-guided tuning
    tp.init_state(&mut st, 29, 1e-3, 1e-3).unwrap();
    st.write_f32(tp.slots.emb_prec, &vec![0.0f32; tp.width as usize])
        .unwrap();
    let toks: Vec<u32> = (0..32).map(|i| i % 48).collect();
    let lbls: Vec<u32> = (0..32).map(|i| (i + 1) % 48).collect();
    tp.set_lr(&mut st, 1e-3, 1e-3, 1.0).unwrap();
    tp.write_batch(&mut st, &toks, &lbls).unwrap();
    let (_st, prof) = st.profile().unwrap();
    assert_eq!(prof.target, "metal4");
    assert!(!prof.spans.is_empty(), "expected Metal hardware spans");
    assert!(prof.gpu_ms > 0.0, "expected positive Metal GPU time");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prof_manifest.json");
    let updated = tune_profiled(rt, &mut tp.plan, &mut tp.specs, &path, 4, &prof, 4).unwrap();
    assert!(updated >= 1 && updated <= 4, "unexpected updated={updated}");
    eprintln!(
        "test_profguide: spans={} gpu_ms={:.2} tuned_top={updated} ok",
        prof.spans.len(),
        prof.gpu_ms
    );
}

#[test]
#[ignore = "Real 32k mHC4 PolyPolar training 100% step breakdown & tune verification; run with -- --ignored --nocapture"]
fn test_realtrain() {
    use super::tune_profiled;
    use ::executor::target::State;
    use ::uop::uop::DType;
    use bayesop::lower::{MhcCfg, OptMode, mhc::mhc_source};
    use bayesop::{HeadKind, ModelConfig, YarnConfig};

    let target = Metal::shared().unwrap();
    let rt = Arc::clone(target.runtime());
    let caps = baux::apple_gpu::metal_caps(&rt);

    let print_full = |label: &str,
                      prof: &baux::semantics::profile::StepProfile,
                      seq: u32,
                      plan: &CompiledPlan,
                      fwd_cut: usize| {
        let tps = f64::from(seq) / (prof.gpu_ms / 1.0e3);
        let fwd_ms: f64 = prof
            .spans
            .iter()
            .take(fwd_cut)
            .map(|s| s.dur_us / 1.0e3)
            .sum();
        let rest_ms = (prof.gpu_ms - fwd_ms).max(0.0);
        let scratch_mb = plan.scratch_bytes() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "REAL_TRAIN {label}: gpu_ms={:.2} wall_prof_ms={:.2} tok/s={:.0} spans={} barriers={} scratch={:.1}MB | fwd({} spans)={:.2}ms ({:.1}%) bwd+opt({} spans)={:.2}ms ({:.1}%)",
            prof.gpu_ms,
            prof.wall_ms,
            tps,
            prof.spans.len(),
            plan.barrier_count(),
            scratch_mb,
            fwd_cut,
            fwd_ms,
            100.0 * fwd_ms / prof.gpu_ms.max(1e-6),
            prof.spans.len().saturating_sub(fwd_cut),
            rest_ms,
            100.0 * rest_ms / prof.gpu_ms.max(1e-6),
        );
        // Aggregate 100% of gpu_ms by kernel family name (base name before _dims).
        let mut by_base: HashMap<String, (usize, f64)> = HashMap::new();
        for s in &prof.spans {
            let base = if s.name.starts_with("bgemm") {
                s.name.split('_').take(3).collect::<Vec<_>>().join("_")
            } else {
                s.name.clone()
            };
            let e = by_base.entry(base).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += s.dur_us / 1.0e3;
        }
        let mut fams: Vec<(String, usize, f64)> =
            by_base.into_iter().map(|(k, (c, m))| (k, c, m)).collect();
        fams.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut shown_ms = 0.0;
        let mut shown_c = 0usize;
        for (name, calls, ms) in fams.iter().take(18) {
            shown_ms += *ms;
            shown_c += *calls;
            eprintln!(
                "  FAM {:<26} calls={:<4} gpu_ms={:6.2} ({:4.1}%)",
                name,
                calls,
                ms,
                100.0 * ms / prof.gpu_ms.max(1e-6)
            );
        }
        let tail_ms = (prof.gpu_ms - shown_ms).max(0.0);
        let tail_c = prof.spans.len().saturating_sub(shown_c);
        eprintln!(
            "  FAM {:<26} calls={:<4} gpu_ms={:6.2} ({:4.1}%)",
            "<other>",
            tail_c,
            tail_ms,
            100.0 * tail_ms / prof.gpu_ms.max(1e-6)
        );
        for h in prof.headroom(caps).into_iter().take(10) {
            eprintln!(
                "  TOP {:<28} calls={:<3} gpu_ms={:6.2} headroom={:6.2} eff={:4.0}% tf={:4.2} gbs={:5.1} spills={}",
                h.name,
                h.calls,
                h.gpu_ms,
                h.headroom_ms,
                h.eff * 100.0,
                h.tflops,
                h.gbs,
                h.spills
            );
        }
    };

    // Real 32k mHC4 MoE (5L, d=512, 8H/1KVH, 64E, top_k=3, V=50304, PolyPolar,
    // BF16) at T=32768. ONE live state at a time!
    let seq = 32_768u32;
    let vocab = 50_304u32;
    let toks: Vec<u32> = (0..seq).map(|i| (i * 131 + 7) % vocab).collect();
    let lbls: Vec<u32> = (0..seq).map(|i| ((i + 1) * 131 + 7) % vocab).collect();
    let base_sched = TileSchedule::metal4_tops(64, 64, 8, false);
    let skip_tune = std::env::var_os("BAUX_SKIP_TUNE").is_some();
    let dir = tempfile::tempdir().unwrap();
    let model = ModelConfig {
        d_model: 512,
        layers: 5,
        kv_anchors: 3,
        q_heads: 8,
        kv_heads: 1,
        head_dim: 64,
        ffn_width: 256,
        experts: 64,
        top_k: 3,
        context: seq,
        chunk_rows: seq,
        yarn: YarnConfig::for_context(4096, seq, 10_000.0),
        head: HeadKind::UniformNegs { vocab, negs: 8 },
        arch: Default::default(),
    };
    let mcfg = MhcCfg {
        mode: OptMode::BlockPolar,
        gemm_dtype: Some(DType::Bf16),
        ..MhcCfg::default()
    };
    let mp_base = mhc_source(&model, mcfg, base_sched, i32::MAX as u64)
        .unwrap()
        .compile(::synth::synth::Recipe::Fuse)
        .unwrap();
    let mut mp_tuned = mhc_source(&model, mcfg, base_sched, i32::MAX as u64)
        .unwrap()
        .compile(::synth::synth::Recipe::Fuse)
        .unwrap();

    let run_mhc_solo = |mp: &bayesop::lower::MhcPlan,
                        label: &str|
     -> (f64, f64, baux::semantics::profile::StepProfile) {
        let mut st = State::new(target.clone(), mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
        mp.init_mhc(&mut st, 42, 0.0, 0.0).unwrap();
        let (mut st, loss) = mp.step_mhc(st, &toks, &lbls, 43).unwrap();
        let mut step_ms = Vec::new();
        for i in 0..4u64 {
            let t0 = std::time::Instant::now();
            let (s, _) = mp.step_mhc(st, &toks, &lbls, 44 + i).unwrap();
            st = s;
            step_ms.push(t0.elapsed().as_secs_f64() * 1.0e3);
        }
        let (_st, _, prof) = mp.profile_mhc(st, &toks, &lbls, 50).unwrap();
        let mean_ms = step_ms.iter().sum::<f64>() / step_ms.len() as f64;
        eprintln!(
            "REAL_TRAIN_SOLO {label}: single_cb_ms={mean_ms:.2} ({step_ms:.1?}) tok/s={:.0} loss={loss:.5}",
            f64::from(seq) / (mean_ms / 1.0e3)
        );
        print_full(label, &prof, seq, &mp.plan, mp.eval_steps);
        let bwd_ms: f64 = prof
            .spans
            .iter()
            .skip(mp.eval_steps)
            .take(mp.bwd_steps.saturating_sub(mp.eval_steps))
            .map(|s| s.dur_us / 1.0e3)
            .sum();
        let opt_ms: f64 = prof
            .spans
            .iter()
            .skip(mp.bwd_steps)
            .map(|s| s.dur_us / 1.0e3)
            .sum();
        eprintln!(
            "  PHASES {label}: bwd({} spans)={bwd_ms:.2}ms ({:.1}%) opt({} spans)={opt_ms:.2}ms ({:.1}%)",
            mp.bwd_steps.saturating_sub(mp.eval_steps),
            100.0 * bwd_ms / prof.gpu_ms.max(1e-6),
            prof.spans.len().saturating_sub(mp.bwd_steps),
            100.0 * opt_ms / prof.gpu_ms.max(1e-6),
        );
        (mean_ms, loss, prof)
    };

    let (m_base_ms, ml_b1, mp_b0) = run_mhc_solo(&mp_base, "mhc4_100m_base");
    if !skip_tune {
        let m_man = dir.path().join("mhc4_100m.json");
        let m_upd = tune_profiled(
            Arc::clone(&rt),
            &mut mp_tuned.plan,
            &mut mp_tuned.specs,
            &m_man,
            10,
            &mp_b0,
            6,
        )
        .unwrap();
        eprintln!("REAL_TRAIN mhc4_100m tune_profiled updated={m_upd}");
        for (spec, _) in &mp_tuned.specs[mp_base.specs.len()..] {
            eprintln!(
                "  tuned {} -> {}",
                spec.name,
                ::schedule::schedule::schedule_tag(spec.schedule)
            );
        }
        let (m_tuned_ms, ml_t1, _mp_t1) = run_mhc_solo(&mp_tuned, "mhc4_100m_tuned");
        let m_diff = (ml_b1 - ml_t1).abs();
        eprintln!(
            "REAL_TRAIN_SUMMARY mhc4_100m: base={m_base_ms:.2}ms tuned={m_tuned_ms:.2}ms speedup={:.3}x loss_diff={m_diff:.2e}",
            m_base_ms / m_tuned_ms.max(1e-6)
        );
        assert!(m_diff < 5.0e-2, "mhc4 loss mismatch: {m_diff}");
    }
}

#[test]
fn test_u32metal() {
    use ::executor::target::State;
    use ::plan::plan::{PlanBuilder, Sharding};
    use ::uop::uop::{BufParam, Expr};
    use baux::semantics::arena::BlockLayout;

    let Ok(rt) = Runtime::shared() else { return };
    let big = 16_777_217u32;
    let cond = Expr::sub(Expr::Row, Expr::ConstF32(0.5));
    let sel_u32 = Expr::sel(cond, Expr::load(0, Expr::Idx), Expr::ConstU32(big));
    let let_u32 = Expr::let_in(
        0,
        Expr::load(0, Expr::Idx),
        Expr::add(Expr::Var(0), Expr::ConstU32(2)),
    );
    let spec = KernelSpec {
        name: "u32_live",
        dims: vec!["m"],
        bufs: vec![
            BufParam {
                name: "ids",
                dtype: DType::U32,
                shape: Shape::Vec(Dim::Sym("m")),
                access: Access::Read,
            },
            BufParam {
                name: "out_sel",
                dtype: DType::U32,
                shape: Shape::Vec(Dim::Sym("m")),
                access: Access::Write,
            },
            BufParam {
                name: "out_add",
                dtype: DType::U32,
                shape: Shape::Vec(Dim::Sym("m")),
                access: Access::Write,
            },
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Sym("m"),
            cols: Dim::Lit(1),
            stores: vec![(1, sel_u32), (2, let_u32)],
        },
    };
    let view = ViewSpec::contiguous(&[4], 4).expect("view");
    let (b, ids_v) = PlanBuilder::new("u32_live").persistent(
        BlockLayout::f32(),
        view.clone(),
        Sharding::Replicated,
    );
    let (b, sel_v) = b.persistent(BlockLayout::f32(), view.clone(), Sharding::Replicated);
    let (b, add_v) = b.persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let b = b.step(::plan::plan::PlanStep {
        op: PlanOp::Kernel {
            name: "u32_live",
            spec_idx: 0,
            dims: vec![("m", 4)],
            scalars: vec![],
        },
        reads: vec![ids_v],
        writes: vec![sel_v, add_v],
        lane: ArenaLane::Compute,
        barrier: true,
    });
    let plan = b.compile().expect("plan");
    let target = Metal::new(Arc::clone(&rt));
    let mut st =
        State::new(target, plan, &[(spec, TileSchedule::default())], Vec::new()).expect("state");
    st.write_u32(ids_v, &[16_777_215, 16_777_219, 16_777_221, 16_777_223])
        .expect("write");
    let st = st.run().expect("run");
    assert_eq!(
        st.read_u32(sel_v, 4).expect("read sel"),
        vec![16_777_217, 16_777_219, 16_777_221, 16_777_223]
    );
    assert_eq!(
        st.read_u32(add_v, 4).expect("read add"),
        vec![16_777_217, 16_777_221, 16_777_223, 16_777_225]
    );

    // Live Metal execution of unfused Op::Pair (multi-row).
    let mut g = ::synth::synth::Graph::default();
    let a = g.input(3, 2).expect("a");
    let b_in = g.input(3, 4).expect("b");
    let p = g.pair(a, b_in).expect("pair");
    let m = g.lower(&[p], TileSchedule::default()).expect("lower");
    let av: Vec<f32> = (1..=6).map(|v| v as f32).collect();
    let bv: Vec<f32> = (101..=112).map(|v| v as f32).collect();
    let got = m
        .run(Metal::new(rt), ::synth::synth::Recipe::Separate, &[av, bv])
        .expect("metal pair");
    assert_eq!(
        got[0],
        vec![
            1.0, 2.0, 101.0, 102.0, 103.0, 104.0, 3.0, 4.0, 105.0, 106.0, 107.0, 108.0, 5.0, 6.0,
            109.0, 110.0, 111.0, 112.0,
        ]
    );
}
