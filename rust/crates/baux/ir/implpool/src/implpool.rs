//! Implementation pool: competing implementations of one pattern
//! contract, selected by measured performance per (shape bucket,
//! hardware). Patterns are contracts; implementations are `KernelSpec`s
//! (different schedules, builders, or hand-derived variants) competing
//! on measured p50 within a bucket. Registration is the caller's
//! contract: only legal, measured entries (post-gate) are registered.

use alloc::vec::Vec;

use crate::uop::KernelSpec;
use semantics::autotune::{HardwareProfile, ShapeContext};

/// One measured implementation of a pattern contract.
#[derive(Clone, Debug)]
pub struct ImplEntry {
    pub spec: KernelSpec,
    /// Autotuner action (`u` vector) that decoded to `spec`, for seeding
    /// future searches without inverse decoding.
    pub action: Vec<f64>,
    pub bucket: [u8; 4],
    pub hw: HardwareProfile,
    pub p50_ns: f64,
    pub p99_ns: f64,
    pub regs: u32,
    pub smem: u32,
    pub spill: u32,
    pub atomics: u32,
    pub trials: u32,
}

/// Determinism-clean entries only are selectable (`spill == 0` and
/// `atomics == 0`); spilling/atomic implementations stay registered for
/// censoring signal but never win selection.
fn selectable(e: &ImplEntry) -> bool {
    e.spill == 0 && e.atomics == 0
}

impl ImplEntry {
    /// Selection score (lower is better): measured median latency.
    pub fn score(&self) -> f64 {
        self.p50_ns
    }
}

/// Registry of measured implementations keyed by (contract, shape
/// bucket, hardware). Selection returns the measured-fastest entry for
/// a template spec's contract, or `None` (caller falls back to decode).
#[derive(Clone, Debug, Default)]
pub struct ImplPool {
    entries: Vec<ImplEntry>,
}

impl ImplPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[ImplEntry] {
        &self.entries
    }

    /// Record a measurement. Re-registering the identical spec in the
    /// same (bucket, hw) replaces its stats and increments `trials`.
    #[allow(clippy::too_many_arguments)]
    pub fn register(
        &mut self,
        spec: KernelSpec,
        action: Vec<f64>,
        ctx: &ShapeContext,
        hw: HardwareProfile,
        p50_ns: f64,
        p99_ns: f64,
        regs: u32,
        smem: u32,
        spill: u32,
        atomics: u32,
    ) {
        let bucket = ctx.bucket_key();
        if let Some(e) = self
            .entries
            .iter_mut()
            .find(|e| e.spec == spec && e.bucket == bucket && e.hw == hw)
        {
            e.action = action;
            e.p50_ns = p50_ns;
            e.p99_ns = p99_ns;
            e.regs = regs;
            e.smem = smem;
            e.spill = spill;
            e.atomics = atomics;
            e.trials += 1;
            return;
        }
        self.entries.push(ImplEntry {
            spec,
            action,
            bucket,
            hw,
            p50_ns,
            p99_ns,
            regs,
            smem,
            spill,
            atomics,
            trials: 1,
        });
    }

    /// Fastest measured implementation of `template`'s contract for the
    /// given shape context and hardware, if any has been registered.
    pub fn select(
        &self,
        template: &KernelSpec,
        ctx: &ShapeContext,
        hw: HardwareProfile,
    ) -> Option<&ImplEntry> {
        self.top(template, ctx, hw, 1).into_iter().next()
    }

    /// Up to `n` fastest determinism-clean implementations of
    /// `template`'s contract, ascending by measured p50.
    pub fn top(
        &self,
        template: &KernelSpec,
        ctx: &ShapeContext,
        hw: HardwareProfile,
        n: usize,
    ) -> Vec<&ImplEntry> {
        let kind = template.pattern.kind();
        let bucket = ctx.bucket_key();
        let mut hits: Vec<&ImplEntry> = self
            .entries
            .iter()
            .filter(|e| {
                selectable(e) && e.bucket == bucket && e.hw == hw && e.spec.pattern.kind() == kind
            })
            .collect();
        hits.sort_by(|a, b| {
            a.score()
                .partial_cmp(&b.score())
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        hits.truncate(n);
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;
    use crate::uop::TileSchedule;

    fn tuned_axpby() -> KernelSpec {
        let mut s = ops::axpby();
        s.schedule = TileSchedule {
            threads: 512,
            vec_width: 4,
            unroll: 4,
            ..TileSchedule::default()
        };
        s
    }

    #[test]
    fn pool_select() {
        let ctx = ShapeContext::new(4096, 512, 1, 262144);
        let mut pool = ImplPool::new();
        assert!(
            pool.select(&ops::axpby(), &ctx, HardwareProfile::Metal4)
                .is_none()
        );
        pool.register(
            ops::axpby(),
            vec![0.1, 0.2],
            &ctx,
            HardwareProfile::Metal4,
            900.0,
            950.0,
            40,
            1024,
            0,
            0,
        );
        pool.register(
            tuned_axpby(),
            vec![0.9, 0.8],
            &ctx,
            HardwareProfile::Metal4,
            500.0,
            540.0,
            64,
            2048,
            0,
            0,
        );
        // Fastest raw measurement spills: registered (censoring signal)
        // but never selectable.
        let mut spilly = ops::axpby();
        spilly.schedule = TileSchedule {
            threads: 64,
            ..TileSchedule::default()
        };
        pool.register(
            spilly,
            vec![0.3],
            &ctx,
            HardwareProfile::Metal4,
            100.0,
            110.0,
            40,
            1024,
            4096,
            0,
        );
        assert_eq!(pool.len(), 3);
        let win = pool
            .select(&ops::axpby(), &ctx, HardwareProfile::Metal4)
            .expect("winner");
        assert_eq!(win.spec.schedule.threads, 512);
        assert_eq!(win.trials, 1);
        // Different hardware: no entry.
        assert!(
            pool.select(&ops::axpby(), &ctx, HardwareProfile::CudaSm90a)
                .is_none()
        );
        // Different shape bucket: no entry.
        let other = ShapeContext::new(16, 16, 1, 16);
        assert!(
            pool.select(&ops::axpby(), &other, HardwareProfile::Metal4)
                .is_none()
        );
        assert_eq!(win.action, vec![0.9, 0.8]);
        // Re-measurement of the default schedule wins after faster stats.
        pool.register(
            ops::axpby(),
            vec![0.1, 0.2],
            &ctx,
            HardwareProfile::Metal4,
            300.0,
            320.0,
            40,
            1024,
            0,
            0,
        );
        assert_eq!(pool.len(), 3);
        let win = pool
            .select(&ops::axpby(), &ctx, HardwareProfile::Metal4)
            .expect("winner after update");
        assert_eq!(win.spec.schedule.threads, TileSchedule::default().threads);
        assert_eq!(win.trials, 2);
    }
}
