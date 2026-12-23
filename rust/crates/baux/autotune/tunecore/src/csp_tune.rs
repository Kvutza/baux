//! CSP-pruned discrete schedule BO loop (`arXiv:2509.26253`,
//! `arXiv:2212.11142`, `arXiv:2506.12818`, `arXiv:2511.03125`,
//! `arXiv:2204.11051`) and POF-guided continuous proposal recovery.

use std::collections::HashMap;

use baux::error::ENNError;
use baux::hash::AffineKey;
use baux::params::ENNParams;
use baux::semantics::autotune as sa;

use super::cache::AutotuneKey;
use super::engine::{ContextTuner, EvalOut, Incumbent, Tunable, TuneReport};
use super::manifest;
use super::surrogate::{
    CspEntry, FeasPoint, PerfPoint, delta_res, laplace_pof, seed_queue, select_next,
};

impl<T: Tunable> ContextTuner<T> {
    pub(crate) fn build_entries(
        &self,
        cands: Vec<T::Spec>,
        ctx: sa::ShapeContext,
        floor_ns: f64,
    ) -> Vec<CspEntry<T::Spec>> {
        let dim = self.target.action_dim().max(1);
        let mut out: Vec<CspEntry<T::Spec>> = cands
            .into_iter()
            .map(|spec| {
                let tag = self.target.tag(spec);
                let action = self
                    .target
                    .encode(spec, ctx)
                    .or_else(|| self.target.embed(spec))
                    .unwrap_or_else(|| vec![0.5; dim]);
                let phi = self.target.embed(spec).unwrap_or_else(|| action.clone());
                let m_base = self.prior_log(spec, ctx, floor_ns);
                CspEntry {
                    spec,
                    tag,
                    action,
                    phi,
                    m_base,
                    excess_m: 0.0,
                }
            })
            .collect();
        let min_m = out.iter().map(|e| e.m_base).fold(f64::INFINITY, f64::min);
        if min_m.is_finite() {
            for e in &mut out {
                e.excess_m = (e.m_base - min_m).max(0.0);
            }
        }
        out
    }

    pub(crate) fn draw_pof(
        &self,
        ctx: sa::ShapeContext,
        dim: usize,
        feas: &[FeasPoint],
        seen: &HashMap<String, EvalOut>,
        key: AffineKey,
    ) -> (Vec<f64>, AffineKey) {
        let (draw_key, next_key) = key.step();
        let mut rng = draw_key.prng();
        let mut best_u = vec![0.5; dim];
        let mut best_s = f64::NEG_INFINITY;
        for _ in 0..16 {
            let mut u = Vec::with_capacity(dim);
            for _ in 0..dim {
                let (r_next, v) = rng.next_f64();
                rng = r_next;
                u.push(v);
            }
            let spec = self.target.decode(&u, ctx);
            let unseen = !seen.contains_key(&self.target.tag(spec));
            let score = laplace_pof(&u, feas) + if unseen { 1.0 } else { 0.0 };
            if score > best_s {
                best_s = score;
                best_u = u;
            }
        }
        (best_u, next_key)
    }

    pub(crate) fn tune_csp(
        mut self,
        key: AutotuneKey,
        ctx: sa::ShapeContext,
        budget: usize,
        cands: Vec<T::Spec>,
    ) -> Result<(Self, TuneReport<T::Spec>), ENNError> {
        let floor_ns = self.floor_ns(ctx);
        let entries = self.build_entries(cands, ctx, floor_ns);
        let total = budget.max(4);
        let d_eff = entries.first().map_or(1, |e| e.phi.len().max(1));
        let init_n = (d_eff + 1).clamp(2, total.min(6)).min(entries.len());
        let cached_tags: Vec<String> = self
            .cache
            .nearest_actions(self.target.hw(), self.target.family(), ctx, 2)
            .into_iter()
            .map(|act| self.target.tag(self.target.decode(act, ctx)))
            .collect();
        let queue = seed_queue(&entries, &cached_tags, init_n);

        let mut cur_key = self.key.take().unwrap_or_else(|| {
            manifest::seed_key(self.target.hw(), self.target.family(), ctx, &self.domain)
        });
        let mut visited = vec![false; entries.len()];
        let mut visited_n = 0usize;
        let mut seen: HashMap<String, EvalOut> = HashMap::new();
        let mut feas: Vec<FeasPoint> = Vec::new();
        let mut perf: Vec<PerfPoint> = Vec::new();
        let mut warm: Option<ENNParams> = None;
        let mut inc: Option<Incumbent<T::Spec, T::Handle>> = None;
        let mut worst_log: Option<f64> = None;
        let mut promotions = 0usize;
        let mut rejects = 0usize;
        let mut trials = 0usize;

        for idx in queue {
            if trials >= total || self.should_stop(ctx, inc.as_ref()) {
                break;
            }
            visited[idx] = true;
            visited_n += 1;
            trials += 1;
            let item = &entries[idx];
            let out = self.eval_out(
                item.spec,
                &item.action,
                ctx,
                &mut inc,
                &mut worst_log,
                &mut promotions,
                &mut rejects,
                &mut seen,
            );
            feas.push(FeasPoint {
                phi: item.phi.clone(),
                feasible: out.ok().is_some(),
            });
            if let Some(y_log) = out.ok() {
                perf.push(PerfPoint {
                    phi: item.phi.clone(),
                    delta: delta_res(y_log, item.m_base),
                    y_log,
                });
            }
        }

        while trials < total && visited_n < entries.len() && !self.should_stop(ctx, inc.as_ref()) {
            let (next_idx, k_next) = select_next(
                &entries,
                &visited,
                &perf,
                &feas,
                trials + 1,
                &mut warm,
                cur_key,
            );
            cur_key = k_next;
            let Some(idx) = next_idx else {
                break;
            };
            visited[idx] = true;
            visited_n += 1;
            trials += 1;
            let item = &entries[idx];
            let out = self.eval_out(
                item.spec,
                &item.action,
                ctx,
                &mut inc,
                &mut worst_log,
                &mut promotions,
                &mut rejects,
                &mut seen,
            );
            feas.push(FeasPoint {
                phi: item.phi.clone(),
                feasible: out.ok().is_some(),
            });
            if let Some(y_log) = out.ok() {
                perf.push(PerfPoint {
                    phi: item.phi.clone(),
                    delta: delta_res(y_log, item.m_base),
                    y_log,
                });
            }
        }
        self.key = Some(cur_key);
        let win = inc
            .ok_or_else(|| ENNError::InvalidParameter("all autotune candidates rejected".into()))?;
        Ok(self.commit_report(key, ctx, win, trials, promotions, rejects))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ab::BenchConfig;
    use crate::cache::TuneCache;
    use crate::engine::{AuditStats, RejectReason};

    struct CspMock {
        n: u32,
        opt: u32,
    }

    impl Tunable for CspMock {
        type Spec = u32;
        type Handle = u32;

        fn family(&self) -> sa::OpFamily {
            sa::OpFamily::Gemm
        }
        fn hw(&self) -> sa::HardwareProfile {
            sa::HardwareProfile::Metal4
        }
        fn action_dim(&self) -> usize {
            1
        }
        fn decode(&self, u: &[f64], _ctx: sa::ShapeContext) -> u32 {
            ((u[0].clamp(0.0, 0.999_999) * f64::from(self.n)) as u32).min(self.n - 1)
        }
        fn tag(&self, spec: u32) -> String {
            format!("csp-{spec}")
        }
        fn candidates(&self, _ctx: sa::ShapeContext) -> Vec<u32> {
            (0..self.n).collect()
        }
        fn encode(&self, spec: u32, _ctx: sa::ShapeContext) -> Option<Vec<f64>> {
            Some(vec![(f64::from(spec) + 0.5) / f64::from(self.n)])
        }
        fn embed(&self, spec: u32) -> Option<Vec<f64>> {
            Some(vec![f64::from(spec) / f64::from((self.n - 1).max(1))])
        }
        fn prior_ns(&self, spec: u32, _ctx: sa::ShapeContext) -> Option<f64> {
            // Deliberately misspecified prior peaking near 0 while true optimum is
            // `self.opt`.
            Some(100_000.0 * (1.0 + 0.4 * f64::from(spec) / f64::from(self.n)))
        }
        fn audit(
            &self,
            spec: u32,
            _ctx: sa::ShapeContext,
        ) -> Result<(u32, AuditStats), RejectReason> {
            // Place a register-spill cliff immediately adjacent to the true optimum.
            let spill = if spec + 1 == self.opt { 128 } else { 0 };
            Ok((
                spec,
                AuditStats {
                    regs: 48,
                    smem: 0,
                    spill_bytes: spill,
                    fp_atomics: 0,
                },
            ))
        }
        fn verify(&self, _handle: &u32, _ctx: sa::ShapeContext) -> Result<(), RejectReason> {
            Ok(())
        }
        fn run(&self, handle: &u32, _ctx: sa::ShapeContext) {
            let d = handle.abs_diff(self.opt);
            let ns = (40_000 + u128::from(d) * 35_000).min(300_000);
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_nanos() < ns {
                std::hint::spin_loop();
            }
        }
    }

    #[test]
    fn test_cspbo() {
        let cfg = BenchConfig {
            warmup: 1,
            pairs: 2,
            iters: 2,
            ..BenchConfig::default()
        };
        let ctx = sa::ShapeContext::new(512, 512, 1, 512);
        let mut wins = 0usize;
        for seed in 1..=5u64 {
            let tuner = ContextTuner::new(CspMock { n: 12, opt: 9 }, TuneCache::memory(), cfg)
                .with_key(AffineKey::new(2026_1220 + seed));
            let (tuner, rep) = tuner.tune(ctx, 10).unwrap();
            assert_eq!(rep.stats.spill_bytes, 0);
            assert!(
                rep.winner.abs_diff(9) <= 1,
                "seed={seed} winner={}",
                rep.winner
            );
            if rep.winner == 9 {
                wins += 1;
            }
            let (_tuner, hit) = tuner.tune(ctx, 10).unwrap();
            assert!(hit.cache_hit);
            assert_eq!(hit.winner, rep.winner);
        }
        assert!(wins >= 4, "expected >=4/5 exact wins, got {wins}/5");
    }
}
