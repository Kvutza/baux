//! Pre-warmed steady-state timing and interleaved `A/B/B/A` thermal-drift
//! verification with guarded monotone promotion (`EnnCommit`).

use super::elapsed_ns;
use semantics::autotune::{commit_accept, latency_score};

/// Steady-state timing summary in nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchSample {
    pub p50_ns: f64,
    pub p99_ns: f64,
    pub score: f64,
}

/// Configuration for pre-warmed `A/B/B/A` verification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchConfig {
    pub warmup: usize,
    pub pairs: usize,
    pub iters: usize,
    pub tail_weight: f64,
    pub rel_margin: f64,
    pub min_margin: f64,
    pub max_tail: f64,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            warmup: 3,
            pairs: 4,
            iters: 3,
            tail_weight: 0.25,
            rel_margin: 0.02,
            min_margin: 500.0,
            max_tail: 0.08,
        }
    }
}

/// Outcome of an interleaved `A/B/B/A` comparison against the live incumbent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbVerdict {
    pub base: BenchSample,
    pub cand: BenchSample,
    pub margin_ns: f64,
    pub promoted: bool,
}

/// Compute `(p50, p99)` percentile summary from raw nanosecond samples.
pub fn summarize_ns(mut times: Vec<f64>, tail_weight: f64) -> BenchSample {
    if times.is_empty() {
        return BenchSample {
            p50_ns: f64::INFINITY,
            p99_ns: f64::INFINITY,
            score: f64::INFINITY,
        };
    }
    times.sort_by(f64::total_cmp);
    let n = times.len();
    let p50 = times[n / 2];
    let p99 = times[((n - 1) * 99) / 100];
    let score = latency_score(p50, p99, tail_weight);
    BenchSample {
        p50_ns: p50,
        p99_ns: p99,
        score,
    }
}

/// Measure one closure after `warmup` pre-warmed iterations.
pub fn measure_steady(cfg: BenchConfig, mut f: impl FnMut()) -> BenchSample {
    for _ in 0..cfg.warmup {
        f();
    }
    let count = cfg.pairs.saturating_mul(cfg.iters).max(1);
    let mut times = Vec::with_capacity(count);
    for _ in 0..count {
        times.push(elapsed_ns(&mut f));
    }
    summarize_ns(times, cfg.tail_weight)
}

/// Like [`measure_steady`], but `scrub()` runs untimed before every sample
/// so each iteration starts from evicted caches.
pub fn measure_clean(
    cfg: BenchConfig,
    mut scrub: impl FnMut(),
    mut f: impl FnMut(),
) -> BenchSample {
    for _ in 0..cfg.warmup {
        scrub();
        f();
    }
    let count = cfg.pairs.saturating_mul(cfg.iters).max(1);
    let mut times = Vec::with_capacity(count);
    for _ in 0..count {
        scrub();
        times.push(elapsed_ns(&mut f));
    }
    summarize_ns(times, cfg.tail_weight)
}

/// Run interleaved `A, B, B, A` blocks to cancel thermal throttling and clock
/// drift, promoting `cand` only if `EnnCommit` strictly clears `margin_ns`
/// with no tail-latency regression.
pub fn compare_abba(
    cfg: BenchConfig,
    mut base_fn: impl FnMut(),
    mut cand_fn: impl FnMut(),
) -> AbVerdict {
    for _ in 0..cfg.warmup {
        base_fn();
        cand_fn();
    }
    let pairs = cfg.pairs.max(1);
    let iters = cfg.iters.max(1);
    let mut a_ns = Vec::with_capacity(pairs * iters * 2);
    let mut b_ns = Vec::with_capacity(pairs * iters * 2);
    for pair_idx in 0..pairs {
        sample_block(&mut base_fn, iters, &mut a_ns);
        sample_block(&mut cand_fn, iters, &mut b_ns);
        sample_block(&mut cand_fn, iters, &mut b_ns);
        sample_block(&mut base_fn, iters, &mut a_ns);
        // Tinygrad BEAM 3x early-stop: abort remaining ABBA pairs immediately
        // when candidate minimum is already > 3x slower than incumbent median.
        if pair_idx == 0 && pairs > 1 {
            let a_med = summarize_ns(a_ns.clone(), cfg.tail_weight).p50_ns;
            let b_min = b_ns.iter().copied().fold(f64::INFINITY, f64::min);
            if a_med.is_finite() && b_min > 3.0 * a_med {
                break;
            }
        }
    }
    verdict(cfg, a_ns, b_ns)
}

/// Common promotion rule for standalone kernels and stateful programs.
pub fn verdict(cfg: BenchConfig, mut a_ns: Vec<f64>, mut b_ns: Vec<f64>) -> AbVerdict {
    // CubeCL SampleKeeper warmup-bias drop: discard sample 0 once >= 3 samples
    // exist so residual allocator/clock-ramp spikes do not pollute p99.
    if a_ns.len() >= 3 {
        a_ns.remove(0);
    }
    if b_ns.len() >= 3 {
        b_ns.remove(0);
    }
    let base = summarize_ns(a_ns, cfg.tail_weight);
    let cand = summarize_ns(b_ns, cfg.tail_weight);
    let margin = (cfg.rel_margin * base.score).max(cfg.min_margin);
    let tail_ok = cand.p99_ns <= base.p99_ns * (1.0 + cfg.max_tail);
    let promoted = tail_ok && commit_accept(base.score, cand.score, margin);
    AbVerdict {
        base,
        cand,
        margin_ns: margin,
        promoted,
    }
}

fn sample_block(f: &mut impl FnMut(), iters: usize, out: &mut Vec<f64>) {
    for _ in 0..iters {
        out.push(elapsed_ns(&mut *f));
    }
}

fn block_clean(scrub: &mut impl FnMut(), f: &mut impl FnMut(), iters: usize, out: &mut Vec<f64>) {
    for _ in 0..iters {
        scrub();
        out.push(elapsed_ns(&mut *f));
    }
}

/// Like [`measure_clean`], but `timed_fn` returns its own device/hardware
/// elapsed duration in nanoseconds (e.g. Metal `GPUStartTime`/`GPUEndTime`).
pub fn measure_timed(
    cfg: BenchConfig,
    mut scrub: impl FnMut(),
    mut timed_fn: impl FnMut() -> f64,
) -> BenchSample {
    for _ in 0..cfg.warmup {
        scrub();
        let _ = timed_fn();
    }
    let count = cfg.pairs.saturating_mul(cfg.iters).max(1);
    let mut times = Vec::with_capacity(count);
    for _ in 0..count {
        scrub();
        times.push(timed_fn());
    }
    summarize_ns(times, cfg.tail_weight)
}

fn block_timed(
    scrub: &mut impl FnMut(),
    f: &mut impl FnMut() -> f64,
    iters: usize,
    out: &mut Vec<f64>,
) {
    for _ in 0..iters {
        scrub();
        out.push(f());
    }
}

fn pair_consistent(a_ns: &[f64], b_ns: &[f64], pairs: usize, iters: usize) -> bool {
    let stride = iters.saturating_mul(2).max(1);
    let actual = (a_ns.len() / stride).min(b_ns.len() / stride).min(pairs);
    if actual < 2 {
        return true;
    }
    let mut wins = 0usize;
    for p in 0..actual {
        let lo = p * stride;
        let hi = lo + stride;
        let am = a_ns[lo..hi].iter().sum::<f64>() / stride as f64;
        let bm = b_ns[lo..hi].iter().sum::<f64>() / stride as f64;
        if bm < am {
            wins += 1;
        }
    }
    let need = if actual <= 3 { actual } else { actual - 1 };
    wins >= need
}

/// Cache-scrubbed [`compare_abba`] using device/hardware nanosecond timings
/// returned directly by `base_fn` and `cand_fn`.
pub fn compare_timed(
    cfg: BenchConfig,
    mut scrub: impl FnMut(),
    mut base_fn: impl FnMut() -> f64,
    mut cand_fn: impl FnMut() -> f64,
) -> AbVerdict {
    for _ in 0..cfg.warmup {
        scrub();
        let _ = base_fn();
        scrub();
        let _ = cand_fn();
    }
    let pairs = cfg.pairs.max(1);
    let iters = cfg.iters.max(1);
    let mut a_ns = Vec::with_capacity(pairs * iters * 2);
    let mut b_ns = Vec::with_capacity(pairs * iters * 2);
    for pair_idx in 0..pairs {
        block_timed(&mut scrub, &mut base_fn, iters, &mut a_ns);
        block_timed(&mut scrub, &mut cand_fn, iters, &mut b_ns);
        block_timed(&mut scrub, &mut cand_fn, iters, &mut b_ns);
        block_timed(&mut scrub, &mut base_fn, iters, &mut a_ns);
        if pair_idx == 0 && pairs > 1 {
            let a_med = summarize_ns(a_ns.clone(), cfg.tail_weight).p50_ns;
            let b_min = b_ns.iter().copied().fold(f64::INFINITY, f64::min);
            if a_med.is_finite() && b_min > 3.0 * a_med {
                break;
            }
        }
    }
    let ok = pair_consistent(&a_ns, &b_ns, pairs, iters);
    let mut v = verdict(cfg, a_ns, b_ns);
    v.promoted = v.promoted && ok;
    v
}

/// Cache-scrubbed [`compare_abba`]: `scrub()` runs untimed before every
/// sample so neither candidate benefits from a warm cache.
pub fn compare_clean(
    cfg: BenchConfig,
    mut scrub: impl FnMut(),
    mut base_fn: impl FnMut(),
    mut cand_fn: impl FnMut(),
) -> AbVerdict {
    for _ in 0..cfg.warmup {
        scrub();
        base_fn();
        scrub();
        cand_fn();
    }
    let pairs = cfg.pairs.max(1);
    let iters = cfg.iters.max(1);
    let mut a_ns = Vec::with_capacity(pairs * iters * 2);
    let mut b_ns = Vec::with_capacity(pairs * iters * 2);
    for pair_idx in 0..pairs {
        block_clean(&mut scrub, &mut base_fn, iters, &mut a_ns);
        block_clean(&mut scrub, &mut cand_fn, iters, &mut b_ns);
        block_clean(&mut scrub, &mut cand_fn, iters, &mut b_ns);
        block_clean(&mut scrub, &mut base_fn, iters, &mut a_ns);
        if pair_idx == 0 && pairs > 1 {
            let a_med = summarize_ns(a_ns.clone(), cfg.tail_weight).p50_ns;
            let b_min = b_ns.iter().copied().fold(f64::INFINITY, f64::min);
            if a_med.is_finite() && b_min > 3.0 * a_med {
                break;
            }
        }
    }
    verdict(cfg, a_ns, b_ns)
}
