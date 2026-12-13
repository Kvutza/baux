//! Online Contextual TuRBO-ENN auto-tuning across CPU, Metal 4, and CUDA.
//!
//! Unifies ATF dependent parameter spaces (`baux::semantics::autotune`),
//! `cubecl`-style `AutotuneKey` / `TuneCache` dispatch, `0 B` spill and parity
//! linear-modal gates, interleaved `A/B/B/A` timing, and guarded monotone
//! promotion (`EnnCommit`) driven by `baux::TypedOptimizer<Minimize, ...>`.

pub use baux::artifact::autotune::{ab, cache};
pub mod engine;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod ir_metal;
#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod ir_tests;
pub mod manifest;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod metal {
    pub use baux::apple_gpu::audit::{compile_audited, compile_safe, metal_caps};
}
#[cfg(not(target_arch = "wasm32"))]
pub mod neighbor;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod plan_metal;
pub mod synthesis;
pub mod trace;
pub mod train;

pub use ab::{AbVerdict, BenchConfig, BenchSample, compare_abba, measure_steady};
pub use cache::{AutotuneKey, CacheRecord, TuneCache};
pub use engine::{AuditStats, Audited, ContextTuner, RejectReason, Tunable, TuneReport, Verified};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use ir_metal::{
    IrMetalHandle, IrMetalTarget, decode_bf16, decode_f16, encode_bf16, encode_f16,
};
pub use manifest::{
    MANIFEST_SCHEMA, ManifestEntry, ScheduleManifest, code_digest, count_atomics, load_manifest,
    save_manifest, seed_key,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use metal::{compile_audited, metal_caps};
#[cfg(not(target_arch = "wasm32"))]
pub use neighbor::{NeighborHandle, NeighborTarget, spec_bpann};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use plan_metal::{
    ArenaStep, CompiledKernel, IrManifestTuner, KernelProfile, LockedSpec, ManifestTuner, Metal,
    MetalArena, SearchMode, SlotRef, build_kernel, encode_sched, exec_arena, parse_sched,
    run_chain, spec_key, tune_spec,
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use baux::hash::AffineKey;
    use baux::semantics::autotune::{HardwareProfile, NeighborSpec, OpFamily, ShapeContext};
    use ndarray::Array2;

    struct SpillMock {
        fail_parity: bool,
    }

    impl Tunable for SpillMock {
        type Spec = u32;
        type Handle = u32;

        fn family(&self) -> OpFamily {
            OpFamily::Gemm
        }
        fn hw(&self) -> HardwareProfile {
            HardwareProfile::CudaSm90a
        }
        fn action_dim(&self) -> usize {
            2
        }
        fn decode(&self, u: &[f64], _ctx: ShapeContext) -> u32 {
            if u[0] < 0.25 {
                0
            } else if u[0] < 0.5 {
                1
            } else if u[0] < 0.75 {
                2
            } else {
                3
            }
        }
        fn tag(&self, spec: u32) -> String {
            format!("mock-{spec}")
        }
        fn workload(&self, ctx: ShapeContext) -> Option<baux::semantics::autotune::OpWorkload> {
            Some(baux::semantics::autotune::OpWorkload::gemm(
                ctx.n as u32,
                ctx.d as u32,
                ctx.k as u32,
                1,
                baux::semantics::autotune::OpDtype::Bf16,
                false,
            ))
        }
        fn priors(&self, _ctx: ShapeContext) -> Vec<Vec<f64>> {
            vec![vec![0.6, 0.5]]
        }
        fn audit(&self, spec: u32, _ctx: ShapeContext) -> Result<(u32, AuditStats), RejectReason> {
            let spill = if spec == 0 { 128 } else { 0 };
            let fp_atomics = if spec == 3 { 1 } else { 0 };
            Ok((
                spec,
                AuditStats {
                    regs: 64,
                    smem: 16384,
                    spill_bytes: spill,
                    fp_atomics,
                },
            ))
        }
        fn verify(&self, handle: &u32, _ctx: ShapeContext) -> Result<(), RejectReason> {
            if self.fail_parity && *handle == 1 {
                return Err(RejectReason::Parity(0.25));
            }
            Ok(())
        }
        fn run(&self, handle: &u32, _ctx: ShapeContext) {
            let spins = if *handle == 2 { 50 } else { 2000 };
            let mut acc = 0u64;
            for i in 0..spins {
                acc = acc.wrapping_add(i);
            }
            std::hint::black_box(acc);
        }
    }

    #[test]
    fn gates_reject() {
        let cfg = BenchConfig {
            warmup: 1,
            pairs: 2,
            iters: 2,
            ..BenchConfig::default()
        };
        let tuner = ContextTuner::new(SpillMock { fail_parity: true }, TuneCache::memory(), cfg)
            .with_domain(b"unit-test-ptx");
        let ctx = ShapeContext::new(4096, 512, 1, 16);
        let (tuner, rep) = tuner.tune(ctx, 8).unwrap();
        assert_eq!(rep.winner, 2);
        assert_eq!(rep.stats.spill_bytes, 0);
        assert_eq!(rep.stats.fp_atomics, 0);
        assert!(rep.floor_ns > 0.0);
        assert!(!rep.cache_hit);
        let (_tuner, hit) = tuner.tune(ctx, 8).unwrap();
        assert!(hit.cache_hit);
        assert_eq!(hit.winner, 2);
    }

    #[test]
    fn manifest_locks() {
        let ptx_bad = "atom.global.add.f32 %f1, [%rd1], %f2;\n// atom.global.add.f32 comment\n";
        let msl_bad = "device atomic_float* x; // comment\n";
        let clean = "// atomic_float comment\n// red.global.add.f32 comment\nmov.u32 %r1, %r2;\n";
        assert_eq!(count_atomics(ptx_bad), 1);
        assert_eq!(count_atomics(msl_bad), 1);
        assert_eq!(count_atomics(clean), 0);

        let h1 = code_digest(&[b"kernel-v1"]);
        let h2 = code_digest(&[b"kernel-v2"]);
        let ctx = ShapeContext::new(4096, 512, 1, 262_144);
        assert_eq!(
            seed_key(
                HardwareProfile::Metal4,
                OpFamily::Readout,
                ctx,
                h1.as_bytes()
            )
            .as_key()
            .seed(),
            seed_key(
                HardwareProfile::Metal4,
                OpFamily::Readout,
                ctx,
                h1.as_bytes()
            )
            .as_key()
            .seed()
        );
        let man =
            ScheduleManifest::new("metal4", "Apple M4", "metal4", &h1).upsert(ManifestEntry {
                op: "readout".into(),
                family: "readout".into(),
                n: 4096,
                d: 512,
                batch: 1,
                k: 262_144,
                winner: "mb1024".into(),
                regs: 64,
                smem: 8704,
                spill_bytes: 0,
                fp_atomics: 0,
                parity_err: 1e-6,
                floor_ns: 3.9e8,
                p50_ns: 8.0e8,
                p99_ns: 8.2e8,
                eff: 0.48,
            });
        assert!(man.verify_lock("metal4", "metal4", &h1).is_ok());
        assert!(man.verify_lock("metal4", "metal4", &h2).is_err());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.json");
        save_manifest(&path, &man).unwrap();
        let loaded = load_manifest(&path).unwrap();
        assert_eq!(loaded, man);
    }

    fn rand_matrix(rows: usize, cols: usize, key: AffineKey) -> Array2<f64> {
        let mut rng = key.prng();
        let mut vals = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            let (next, v) = rng.next_f64();
            rng = next;
            vals.push(v);
        }
        Array2::from_shape_vec((rows, cols), vals).unwrap()
    }

    #[test]
    fn neighbor_scaling() {
        let key = AffineKey::new(20261129);
        let mut keys = key.split_n(6).into_iter();
        let hw = if cfg!(all(
            any(target_os = "macos", target_os = "ios"),
            feature = "metal"
        )) {
            HardwareProfile::Metal4
        } else {
            HardwareProfile::CpuNeon
        };
        let cfg = BenchConfig {
            warmup: 1,
            pairs: 2,
            iters: 2,
            ..BenchConfig::default()
        };
        let mut cache = TuneCache::memory();

        for &(n, d, q) in &[(256usize, 16usize, 8usize), (2048, 64, 16)] {
            let train = rand_matrix(n, d, keys.next().unwrap());
            let queries = rand_matrix(q, d, keys.next().unwrap());
            let target = NeighborTarget::new(hw, train, queries, 16).unwrap();
            let ctx = target.shape();
            let tuner = ContextTuner::new(target, cache, cfg).with_key(keys.next().unwrap());
            let (tuner, rep) = tuner.tune(ctx, 10).unwrap();
            let bpann = spec_bpann(rep.winner);
            assert!(bpann.index_max >= 3);
            assert!(bpann.exhaustive_limit <= bpann.skip_limit);
            assert_eq!(rep.stats.spill_bytes, 0);
            println!(
                "AUTOTUNE_NEIGHBOR hw={} N={} D={} Q={} winner={} p50={:.1}us p99={:.1}us promos={} rejects={}",
                hw.tag(),
                n,
                d,
                q,
                tuner.target().tag(rep.winner),
                rep.sample.p50_ns / 1e3,
                rep.sample.p99_ns / 1e3,
                rep.promotions,
                rep.rejects,
            );
            let _: NeighborSpec = rep.winner;
            cache = tuner.cache().clone();
        }
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn penalty_monotone() {
        let p_zero = engine::penalty_log(None, &RejectReason::Spill(0));
        let p_mid = engine::penalty_log(None, &RejectReason::Spill(64));
        let p_big = engine::penalty_log(None, &RejectReason::Spill(4096));
        assert!((p_zero - 3.0).abs() < 1e-12);
        assert!(p_zero < p_mid && p_mid < p_big);
        assert!(
            p_big - p_zero < 1.0,
            "unbounded spill cliff: {p_big} vs {p_zero}"
        );

        let base = 1.4;
        let sp = engine::penalty_log(Some(base), &RejectReason::Spill(32));
        let at = engine::penalty_log(Some(base), &RejectReason::Atomic(1));
        let pa = engine::penalty_log(Some(base), &RejectReason::Parity(0.25));
        let bd = engine::penalty_log(Some(base), &RejectReason::Build("err".into()));
        assert!(sp > base && at > base && pa > base && bd > base);
        assert!((pa - (base + 1.0)).abs() < 1e-12);
        assert!((bd - (base + 1.25)).abs() < 1e-12);
    }

    #[test]
    fn cache_nearest() {
        let hw = HardwareProfile::Metal4;
        let fam = OpFamily::Gemm;
        let sample = BenchSample {
            p50_ns: 100.0,
            p99_ns: 110.0,
            score: 102.5,
        };
        let put = |c: TuneCache, shape: ShapeContext, act: Vec<f64>| {
            c.store(
                CacheRecord {
                    key: AutotuneKey::new(hw, fam, shape),
                    shape,
                    action: act,
                    sample,
                    regs: 32,
                    smem: 0,
                },
                "t",
            )
        };
        let target = ShapeContext::new(1024, 1024, 1, 1024);
        let near_a = ShapeContext::new(2048, 1024, 1, 1024);
        let dup_a = ShapeContext::new(1024, 2048, 1, 1024);
        let near_b = ShapeContext::new(1024, 1024, 1, 512);
        let far_c = ShapeContext::new(1024, 1024, 8, 1024);
        let mut cache = TuneCache::memory();
        cache = put(cache, far_c, vec![0.7, 0.8]);
        cache = put(cache, dup_a, vec![0.1, 0.2]);
        cache = put(cache, near_b, vec![0.3, 0.4]);
        cache = put(cache, near_a, vec![0.1, 0.2]);
        cache = cache.store(
            CacheRecord {
                key: AutotuneKey::new(hw, OpFamily::Attention, target),
                shape: target,
                action: vec![0.9, 0.9],
                sample,
                regs: 32,
                smem: 0,
            },
            "other",
        );

        assert_eq!(
            cache.nearest_actions(hw, fam, target, 2),
            vec![&[0.1, 0.2][..], &[0.3, 0.4][..]]
        );
        assert_eq!(
            cache.nearest_actions(hw, fam, target, 3),
            vec![&[0.1, 0.2][..], &[0.3, 0.4][..], &[0.7, 0.8][..]]
        );
        assert!(cache.nearest_actions(hw, fam, target, 0).is_empty());
    }

    struct DriftMock {
        drift: std::cell::Cell<f64>,
    }

    impl DriftMock {
        fn new() -> Self {
            Self {
                drift: std::cell::Cell::new(1.0),
            }
        }
    }

    impl Tunable for DriftMock {
        type Spec = u32;
        type Handle = u32;

        fn family(&self) -> OpFamily {
            OpFamily::Gemm
        }
        fn hw(&self) -> HardwareProfile {
            HardwareProfile::CudaSm90a
        }
        fn action_dim(&self) -> usize {
            2
        }
        fn decode(&self, u: &[f64], _ctx: ShapeContext) -> u32 {
            if u[0] < 0.25 {
                0
            } else if u[0] < 0.50 {
                1
            } else if u[0] < 0.75 {
                2
            } else {
                3
            }
        }
        fn tag(&self, spec: u32) -> String {
            format!("drift-{spec}")
        }
        fn workload(&self, ctx: ShapeContext) -> Option<baux::semantics::autotune::OpWorkload> {
            Some(baux::semantics::autotune::OpWorkload::gemm(
                ctx.n as u32,
                ctx.d as u32,
                ctx.k as u32,
                1,
                baux::semantics::autotune::OpDtype::Bf16,
                false,
            ))
        }
        fn priors(&self, _ctx: ShapeContext) -> Vec<Vec<f64>> {
            vec![vec![0.10, 0.50], vec![0.35, 0.50], vec![0.60, 0.50]]
        }
        fn audit(&self, spec: u32, _ctx: ShapeContext) -> Result<(u32, AuditStats), RejectReason> {
            if spec > 0 {
                self.drift.set(self.drift.get() * 1.5);
            }
            Ok((
                spec,
                AuditStats {
                    regs: 32,
                    smem: 0,
                    spill_bytes: 0,
                    fp_atomics: 0,
                },
            ))
        }
        fn verify(&self, _handle: &u32, _ctx: ShapeContext) -> Result<(), RejectReason> {
            Ok(())
        }
        fn run(&self, handle: &u32, _ctx: ShapeContext) {
            let base_ns = match *handle {
                0 => 200_000.0,
                1 => 50_000.0,
                2 => 100_000.0,
                _ => 300_000.0,
            };
            let target_ns = (base_ns * self.drift.get()) as u128;
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_nanos() < target_ns {
                std::hint::spin_loop();
            }
        }
    }

    #[test]
    fn drift_invariant() {
        let cfg = BenchConfig {
            warmup: 1,
            pairs: 2,
            iters: 2,
            ..BenchConfig::default()
        };
        let ctx = ShapeContext::new(4096, 512, 1, 512);
        let probe = ContextTuner::new(DriftMock::new(), TuneCache::memory(), cfg);
        let logs = probe.eval_logs(ctx, &[vec![0.10, 0.50], vec![0.35, 0.50], vec![0.60, 0.50]]);
        let d_fast = logs[1] - logs[0];
        let d_mid = logs[2] - logs[0];
        assert!(
            (d_fast - (0.25f64).ln()).abs() < 0.25,
            "expected ~ln(0.25)={:.3}, got {d_fast:.3}",
            (0.25f64).ln()
        );
        assert!(
            (d_mid - (0.50f64).ln()).abs() < 0.25,
            "expected ~ln(0.50)={:.3}, got {d_mid:.3}",
            (0.50f64).ln()
        );

        let tuner = ContextTuner::new(DriftMock::new(), TuneCache::memory(), cfg)
            .with_key(AffineKey::new(20261202));
        let (_tuner, rep) = tuner.tune(ctx, 6).unwrap();
        assert_eq!(rep.winner, 1);
    }
}
