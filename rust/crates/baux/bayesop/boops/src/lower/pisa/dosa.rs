//! Certified lossless DoSA (`[MF26]`) exact Top-K sparse indexing.
//!
//! Scores are `S(r, j) = sum_h w[r, h] * relu(q[r, h] . k[j])` over the
//! causal window `[starts[r], ends[r])`. A seed set is scored exactly to
//! obtain a lower bound `tau` on the true Top-K cutoff. Non-seed keys are
//! screened with a subset of heads plus a certified Cauchy-Schwarz upper
//! bound for unscored positive heads (unscored negative heads contribute at
//! most zero, so dropping them is sound), inflated by a floating-point
//! rounding margin. Keys whose inflated bound falls below `tau` are provably
//! ineligible. Survivors are scored exactly; the returned score multiset
//! matches brute-force exact Top-K exactly. Capacity overflow or non-finite
//! bounds fall back to exhaustive exact scoring for that row.

use alloc::vec;
use alloc::vec::Vec;

/// Screening budget and survivor capacity (`0` selects the default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DosaCfg {
    pub budget: usize,
    pub capacity: usize,
}

/// Exact-scoring and pruning telemetry for one [`dosa_topk`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DosaStats {
    pub scored_full: usize,
    pub pruned: usize,
    pub fallback_rows: usize,
    pub skip_rate: f64,
}

/// Exact Top-K indices and scores per query row, plus [`DosaStats`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DosaOut {
    pub indices: Vec<Vec<u32>>,
    pub scores: Vec<Vec<f64>>,
    pub stats: DosaStats,
}

fn dot(q: &[f64], k: &[f64]) -> f64 {
    q.iter().zip(k).map(|(&a, &b)| a * b).sum()
}

fn exact(query: &[f64], keys: &[f64], weights: &[f64], heads: usize, dim: usize, j: usize) -> f64 {
    let mut total = 0.0f64;
    for h in 0..heads {
        let q = &query[h * dim..(h + 1) * dim];
        let k = &keys[j * dim..(j + 1) * dim];
        total += weights[h] * dot(q, k).max(0.0);
    }
    total
}

fn partial(
    query: &[f64],
    keys: &[f64],
    weights: &[f64],
    dim: usize,
    j: usize,
    screened: &[usize],
) -> (f64, f64) {
    let mut total = 0.0f64;
    let mut absolute = 0.0f64;
    for &h in screened {
        let q = &query[h * dim..(h + 1) * dim];
        let k = &keys[j * dim..(j + 1) * dim];
        let term = weights[h] * dot(q, k).max(0.0);
        total += term;
        absolute += term.abs();
    }
    (total, absolute)
}

fn rank(out: &mut DosaOut, scored: &mut Vec<(f64, u32)>, top_k: usize) {
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(top_k);
    out.indices.push(scored.iter().map(|&(_, j)| j).collect());
    out.scores.push(scored.iter().map(|&(s, _)| s).collect());
}

/// Returns the exact Top-`top_k` key indices per row for layouts
/// `q[row, head, dim]`, `k[key, dim]`, and `weights[row, head]`.
#[allow(clippy::too_many_arguments)]
pub fn dosa_topk(
    q: &[f64],
    k: &[f64],
    w: &[f64],
    starts: &[usize],
    ends: &[usize],
    top_k: usize,
    heads: usize,
    dim: usize,
    cfg: DosaCfg,
) -> Result<DosaOut, String> {
    if starts.len() != ends.len() {
        return Err("DoSA starts/ends length mismatch".into());
    }
    if heads == 0 || dim == 0 {
        return Err("DoSA heads/dim must be positive".into());
    }
    let rows = starts.len();
    if q.len() != rows * heads * dim || w.len() != rows * heads {
        return Err("DoSA query/weight storage mismatch".into());
    }
    if !k.len().is_multiple_of(dim) {
        return Err("DoSA key storage mismatch".into());
    }
    let n_keys = k.len() / dim;
    if starts.iter().zip(ends).any(|(&s, &e)| s > e || e > n_keys) {
        return Err("DoSA window outside key range".into());
    }
    let key_norms: Vec<f64> = (0..n_keys)
        .map(|j| dot(&k[j * dim..(j + 1) * dim], &k[j * dim..(j + 1) * dim]).sqrt())
        .collect();
    let budget = if cfg.budget == 0 {
        (heads / 2).max(1)
    } else {
        cfg.budget.min(heads)
    };
    let capacity = if cfg.capacity == 0 {
        usize::MAX
    } else {
        cfg.capacity
    };
    let mut out = DosaOut::default();
    let mut considered = 0usize;
    for r in 0..rows {
        let (start, end) = (starts[r], ends[r]);
        let n = end - start;
        let query = &q[r * heads * dim..(r + 1) * heads * dim];
        let weights = &w[r * heads..(r + 1) * heads];
        if top_k == 0 || n == 0 {
            out.indices.push(Vec::new());
            out.scores.push(Vec::new());
            continue;
        }
        let mut scored: Vec<(f64, u32)> = Vec::new();
        if n <= top_k {
            out.stats.scored_full += n;
            for j in start..end {
                scored.push((exact(query, k, weights, heads, dim, j), j as u32));
            }
            rank(&mut out, &mut scored, top_k);
            continue;
        }
        let seed_target = n.min((2 * top_k).max(16));
        let stride = n.div_ceil(seed_target).max(1);
        let mut seeds: Vec<usize> = Vec::new();
        let mut seed_mark = vec![false; n];
        let mut add_seed = |j: usize, seeds: &mut Vec<usize>| {
            if !seed_mark[j - start] {
                seed_mark[j - start] = true;
                seeds.push(j);
            }
        };
        let mut off = 0usize;
        while off < n {
            add_seed(start + off, &mut seeds);
            off += stride;
        }
        for j in end - top_k..end {
            add_seed(j, &mut seeds);
        }
        let mut seed_scores: Vec<f64> = Vec::with_capacity(seeds.len());
        for &j in &seeds {
            let s = exact(query, k, weights, heads, dim, j);
            seed_scores.push(s);
            scored.push((s, j as u32));
        }
        out.stats.scored_full += seeds.len();
        let mut tau = f32::NEG_INFINITY as f64;
        if seed_scores.len() >= top_k && seed_scores.iter().all(|s| s.is_finite()) {
            let mut sorted = seed_scores.clone();
            sorted.sort_unstable_by(|a, b| b.total_cmp(a));
            tau = sorted[top_k - 1];
        }
        let q_norms: Vec<f64> = (0..heads)
            .map(|h| {
                dot(
                    &query[h * dim..(h + 1) * dim],
                    &query[h * dim..(h + 1) * dim],
                )
                .sqrt()
            })
            .collect();
        let mut impacts: Vec<(f64, usize)> = (0..heads)
            .map(|h| (weights[h].abs() * q_norms[h], h))
            .collect();
        impacts.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let screened: Vec<usize> = impacts[..budget].iter().map(|&(_, h)| h).collect();
        let mut is_screened = vec![false; heads];
        for &h in &screened {
            is_screened[h] = true;
        }
        let mut resid_coeff = 0.0f64;
        for h in 0..heads {
            if !is_screened[h] && weights[h] > 0.0 {
                resid_coeff += weights[h] * q_norms[h];
            }
        }
        let gamma = 16.0 * ((dim * heads + dim + heads) as f64) * f64::EPSILON;
        let mut survivors: Vec<usize> = Vec::new();
        let mut fallback = !tau.is_finite() || !resid_coeff.is_finite();
        if !fallback {
            for j in start..end {
                if seed_mark[j - start] {
                    continue;
                }
                considered += 1;
                let (part, part_abs) = partial(query, k, weights, dim, j, &screened);
                let resid = resid_coeff * key_norms[j];
                let ub = part + resid;
                if !ub.is_finite() || !part.is_finite() || !resid.is_finite() {
                    fallback = true;
                    break;
                }
                let inflated = ub + (part_abs + resid.abs()) * gamma;
                if inflated < tau {
                    out.stats.pruned += 1;
                } else {
                    survivors.push(j);
                    if survivors.len() > capacity {
                        fallback = true;
                        break;
                    }
                }
            }
        }
        if fallback {
            out.stats.fallback_rows += 1;
            for j in start..end {
                if !seed_mark[j - start] {
                    out.stats.scored_full += 1;
                    scored.push((exact(query, k, weights, heads, dim, j), j as u32));
                }
            }
        } else {
            for &j in &survivors {
                out.stats.scored_full += 1;
                scored.push((exact(query, k, weights, heads, dim, j), j as u32));
            }
        }
        rank(&mut out, &mut scored, top_k);
    }
    out.stats.skip_rate = if considered == 0 {
        0.0
    } else {
        out.stats.pruned as f64 / considered as f64
    };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn brute(
        q: &[f64],
        k: &[f64],
        w: &[f64],
        starts: &[usize],
        ends: &[usize],
        top_k: usize,
        heads: usize,
        dim: usize,
    ) -> Vec<Vec<f64>> {
        let mut rows = Vec::new();
        for r in 0..starts.len() {
            let query = &q[r * heads * dim..(r + 1) * heads * dim];
            let weights = &w[r * heads..(r + 1) * heads];
            let mut scored: Vec<f64> = (starts[r]..ends[r])
                .map(|j| exact(query, k, weights, heads, dim, j))
                .collect();
            scored.sort_unstable_by(|a, b| b.total_cmp(a));
            scored.truncate(top_k);
            rows.push(scored);
        }
        rows
    }

    fn fixture(
        rows: usize,
        heads: usize,
        dim: usize,
        n_keys: usize,
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>) {
        let mut state = seed;
        let q: Vec<f64> = (0..rows * heads * dim).map(|_| lcg(&mut state)).collect();
        let k: Vec<f64> = (0..n_keys * dim).map(|_| lcg(&mut state)).collect();
        let w: Vec<f64> = (0..rows * heads).map(|_| lcg(&mut state) * 2.0).collect();
        let starts: Vec<usize> = (0..rows).map(|r| (r * 7) % 5).collect();
        let ends: Vec<usize> = (0..rows).map(|r| n_keys - (r * 3) % 11).collect();
        (q, k, w, starts, ends)
    }

    fn check(out: &DosaOut, expect: &[Vec<f64>], starts: &[usize], ends: &[usize]) {
        assert_eq!(out.scores.len(), expect.len());
        for (r, row) in out.scores.iter().enumerate() {
            assert_eq!(row.len(), expect[r].len(), "row {r} length");
            for (a, b) in row.iter().zip(&expect[r]) {
                assert_eq!(a.to_bits(), b.to_bits(), "row {r} score multiset");
            }
            let mut seen = Vec::new();
            for &j in &out.indices[r] {
                assert!((starts[r] as u32..ends[r] as u32).contains(&j));
                assert!(!seen.contains(&j));
                seen.push(j);
            }
        }
    }

    #[test]
    fn test_dosa() {
        for (heads, dim) in [(8usize, 4usize), (32, 8), (64, 4)] {
            let (q, k, w, starts, ends) = fixture(3, heads, dim, 97, 12345 + heads as u64);
            let expect = brute(&q, &k, &w, &starts, &ends, 7, heads, dim);
            let out = dosa_topk(
                &q,
                &k,
                &w,
                &starts,
                &ends,
                7,
                heads,
                dim,
                DosaCfg::default(),
            )
            .expect("DoSA");
            check(&out, &expect, &starts, &ends);
        }
    }

    #[test]
    fn test_hot() {
        let (heads, dim, n_keys) = (8usize, 8usize, 128usize);
        let mut state = 99u64;
        let mut q = vec![0.0f64; 2 * heads * dim];
        let mut w = vec![-0.05f64; 2 * heads];
        for r in 0..2 {
            q[(r * heads) * dim] = 3.0;
            w[r * heads] = 2.0;
            w[r * heads + 1] = 0.01;
            for h in 0..heads {
                for d in 0..dim {
                    if h > 0 {
                        q[(r * heads + h) * dim + d] = lcg(&mut state) * 0.1;
                    }
                }
            }
        }
        let mut k: Vec<f64> = (0..n_keys * dim).map(|_| lcg(&mut state) * 0.1).collect();
        for j in n_keys - 8..n_keys {
            k[j * dim] = 2.0;
        }
        let starts = vec![0usize, 0];
        let ends = vec![n_keys, n_keys];
        let expect = brute(&q, &k, &w, &starts, &ends, 4, heads, dim);
        let out = dosa_topk(
            &q,
            &k,
            &w,
            &starts,
            &ends,
            4,
            heads,
            dim,
            DosaCfg::default(),
        )
        .expect("DoSA hot");
        check(&out, &expect, &starts, &ends);
        assert!(
            out.stats.skip_rate > 0.5,
            "skip_rate={}",
            out.stats.skip_rate
        );
        assert!(out.stats.pruned > 0);
    }

    #[test]
    fn test_ties() {
        let (heads, dim) = (4usize, 3usize);
        let q = vec![0.0f64; 2 * heads * dim];
        let k = vec![0.0f64; 20 * dim];
        let w = vec![1.0f64; 2 * heads];
        let starts = vec![0usize, 3];
        let ends = vec![20usize, 20];
        let expect = brute(&q, &k, &w, &starts, &ends, 5, heads, dim);
        let out = dosa_topk(
            &q,
            &k,
            &w,
            &starts,
            &ends,
            5,
            heads,
            dim,
            DosaCfg::default(),
        )
        .expect("DoSA ties");
        check(&out, &expect, &starts, &ends);
    }

    #[test]
    fn test_empty() {
        let (heads, dim) = (8usize, 4usize);
        let (q, k, w, _, _) = fixture(2, heads, dim, 16, 7);
        let starts = vec![0usize, 2];
        let ends = vec![0usize, 3];
        let expect = brute(&q, &k, &w, &starts, &ends, 10, heads, dim);
        let out = dosa_topk(
            &q,
            &k,
            &w,
            &starts,
            &ends,
            10,
            heads,
            dim,
            DosaCfg::default(),
        )
        .expect("DoSA empty");
        check(&out, &expect, &starts, &ends);
        assert_eq!(out.indices[0].len(), 0);
        assert_eq!(out.indices[1].len(), 1);
    }

    #[test]
    fn test_fallback() {
        let (heads, dim) = (8usize, 4usize);
        let (q, k, w, starts, ends) = fixture(2, heads, dim, 64, 4242);
        let expect = brute(&q, &k, &w, &starts, &ends, 6, heads, dim);
        let cfg = DosaCfg {
            budget: 2,
            capacity: 1,
        };
        let out = dosa_topk(&q, &k, &w, &starts, &ends, 6, heads, dim, cfg).expect("DoSA fallback");
        check(&out, &expect, &starts, &ends);
        assert!(out.stats.fallback_rows > 0, "stats={:?}", out.stats);
    }

    #[test]
    fn test_scale() {
        let (heads, dim) = (64usize, 4usize);
        let (mut q, mut k, w, starts, ends) = fixture(2, heads, dim, 80, 777);
        for v in &mut q {
            *v *= 1.0e12;
        }
        for v in &mut k {
            *v *= 1.0e6;
        }
        let expect = brute(&q, &k, &w, &starts, &ends, 5, heads, dim);
        let out = dosa_topk(
            &q,
            &k,
            &w,
            &starts,
            &ends,
            5,
            heads,
            dim,
            DosaCfg::default(),
        )
        .expect("DoSA scale");
        check(&out, &expect, &starts, &ends);
    }
}
