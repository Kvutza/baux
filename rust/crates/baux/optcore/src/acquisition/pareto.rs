//! Multi-objective Pareto front acquisition optimizer.

use ndarray::{ArrayView1, ArrayView2};

use crate::baux::semantics::optimizer::surrogate::BetterScore;

use crate::hash::{AffineKey, Key, Prng};

use super::{AcquisitionError, AcquisitionResult};

/// Pareto front acquisition optimizer for multi-objective problems.
///
/// Uses non-dominated sorting across predictive objectives, breaking ties
/// within an overflowing front by exact exclusive hypervolume contribution (for
/// up to 4 objectives and moderate front sizes), NSGA-II crowding distance,
/// predictive uncertainty `se`, and deterministic `Key::fold` tie-breaking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParetoAcquisition;

impl ParetoAcquisition {
    /// Create new Pareto acquisition optimizer.
    pub const fn new() -> Self {
        Self
    }

    /// Pure functional Pareto front selection driven by an immutable `Key`.
    pub fn select_key(
        &self,
        mu: &ArrayView2<f64>,
        se: &ArrayView2<f64>,
        num_arms: usize,
        key: Key,
    ) -> AcquisitionResult {
        self.select_inner(mu, se, num_arms, key, key.seed())
    }

    /// Affine-key Pareto front selection advancing the single-use `AffineKey`.
    pub fn select_affine(
        &self,
        mu: &ArrayView2<f64>,
        se: &ArrayView2<f64>,
        num_arms: usize,
        key: AffineKey,
    ) -> Result<(Vec<usize>, AffineKey), AcquisitionError> {
        let (draw, next) = key.step();
        let arms = self.select_key(mu, se, num_arms, draw)?;
        Ok((arms, next))
    }

    /// Select arms from Pareto front with pure [`Prng`] threading.
    pub fn select(
        &self,
        mu: &ArrayView2<f64>,
        se: &ArrayView2<f64>,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Vec<usize>, Prng), AcquisitionError> {
        let (rng, seed) = rng.next_u64();
        let key = Key::new(seed);
        let arms = self.select_inner(mu, se, num_arms, key, seed)?;
        Ok((arms, rng))
    }

    fn select_inner(
        &self,
        mu: &ArrayView2<f64>,
        se: &ArrayView2<f64>,
        num_arms: usize,
        key: Key,
        seed_1d: u64,
    ) -> AcquisitionResult {
        let n_candidates = mu.nrows();
        let n_objectives = mu.ncols();

        if n_candidates == 0 {
            return Err(AcquisitionError::NoCandidates);
        }

        if num_arms == 0 {
            return Ok(Vec::new());
        }

        if mu.shape() != se.shape() {
            return Err(AcquisitionError::InvalidParameter(format!(
                "mu shape {:?} does not match se shape {:?}",
                mu.shape(),
                se.shape()
            )));
        }

        if n_objectives == 1 {
            return Self::pareto_seed(&mu.column(0), &se.column(0), num_arms, seed_1d);
        }

        let pareto_fronts = self.nondomin_sort(mu);
        let mut selected = Vec::with_capacity(num_arms.min(n_candidates));
        for (front_idx, front) in pareto_fronts.into_iter().enumerate() {
            if selected.len() >= num_arms {
                break;
            }

            let remaining = num_arms - selected.len();
            if front.len() <= remaining {
                selected.extend(front);
            } else {
                let chosen =
                    Self::truncate_front(&front, mu, se, remaining, key.fold(front_idx as u64));
                selected.extend(chosen);
            }
        }

        Ok(selected)
    }

    /// Compute NSGA-II crowding distances for candidates in `front`.
    pub fn crowding_dist(front: &[usize], objectives: &ArrayView2<f64>) -> Vec<f64> {
        let k = front.len();
        let m = objectives.ncols();
        if k == 0 {
            return Vec::new();
        }
        if k <= 2 || m == 0 {
            return vec![f64::INFINITY; k];
        }

        let mut distances = vec![0.0_f64; k];
        let mut order: Vec<usize> = (0..k).collect();

        for obj in 0..m {
            order.sort_by(|&a, &b| {
                BetterScore::new(objectives[[front[a], obj]])
                    .cmp(&BetterScore::new(objectives[[front[b], obj]]))
                    .then_with(|| front[a].cmp(&front[b]))
            });
            let low = objectives[[front[order[0]], obj]];
            let high = objectives[[front[order[k - 1]], obj]];
            let span = high - low;
            if !span.is_finite() || span <= 0.0 {
                continue;
            }
            distances[order[0]] = f64::INFINITY;
            distances[order[k - 1]] = f64::INFINITY;
            for pos in 1..(k - 1) {
                if distances[order[pos]].is_finite() {
                    let prev = objectives[[front[order[pos - 1]], obj]];
                    let next = objectives[[front[order[pos + 1]], obj]];
                    distances[order[pos]] += (next - prev) / span;
                }
            }
        }

        distances
    }

    fn truncate_front(
        front: &[usize],
        mu: &ArrayView2<f64>,
        se: &ArrayView2<f64>,
        remaining: usize,
        key: Key,
    ) -> Vec<usize> {
        let k = front.len();
        if remaining >= k {
            return front.to_vec();
        }
        let m = mu.ncols();
        let crowd = Self::crowding_dist(front, mu);

        let hv = if m <= 4 && k <= 64 {
            let mut flat = Vec::with_capacity(k * m);
            let mut mins = vec![f64::INFINITY; m];
            let mut maxs = vec![f64::NEG_INFINITY; m];
            for &idx in front {
                for obj in 0..m {
                    let ucb = mu[[idx, obj]] + se[[idx, obj]].max(0.0);
                    let val = if ucb.is_finite() { ucb } else { 0.0 };
                    flat.push(val);
                    mins[obj] = mins[obj].min(val);
                    maxs[obj] = maxs[obj].max(val);
                }
            }
            let ref_pt: Vec<f64> = (0..m)
                .map(|obj| {
                    let span = (maxs[obj] - mins[obj]).max(1.0);
                    mins[obj] - 0.1 * span
                })
                .collect();
            let y_view = ArrayView2::from_shape((k, m), &flat).expect("k x m shape");
            let ref_view = ArrayView1::from(&ref_pt);
            crate::hypervolume::hv_contributions(&y_view, &ref_view)
                .unwrap_or_else(|_| vec![0.0; k])
        } else {
            vec![0.0; k]
        };

        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| {
            let idx_a = front[a];
            let idx_b = front[b];
            let clean_a = (0..m).all(|obj| !mu[[idx_a, obj]].is_nan());
            let clean_b = (0..m).all(|obj| !mu[[idx_b, obj]].is_nan());
            let se_a: f64 = (0..m).map(|obj| se[[idx_a, obj]].max(0.0)).sum();
            let se_b: f64 = (0..m).map(|obj| se[[idx_b, obj]].max(0.0)).sum();
            let tie_a = key.fold(idx_a as u64).seed();
            let tie_b = key.fold(idx_b as u64).seed();
            clean_b
                .cmp(&clean_a)
                .then_with(|| BetterScore::new(hv[b]).cmp(&BetterScore::new(hv[a])))
                .then_with(|| BetterScore::new(crowd[b]).cmp(&BetterScore::new(crowd[a])))
                .then_with(|| BetterScore::new(se_b).cmp(&BetterScore::new(se_a)))
                .then_with(|| tie_b.cmp(&tie_a))
                .then_with(|| idx_a.cmp(&idx_b))
        });

        order
            .into_iter()
            .take(remaining)
            .map(|pos| front[pos])
            .collect()
    }

    /// Non-dominated sorting across candidate rows (maximization in all
    /// columns).
    pub fn nondomin_sort(&self, objectives: &ArrayView2<f64>) -> Vec<Vec<usize>> {
        if objectives.ncols() == 2 && !objectives.iter().any(|v| v.is_nan()) {
            return self.nondomin_2d(objectives);
        }

        let n = objectives.nrows();
        if n == 0 {
            return Vec::new();
        }

        // Domination counts and dominated set
        let mut domination_count: Vec<usize> = vec![0; n];
        let mut dominated: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut fronts: Vec<Vec<usize>> = Vec::new();

        // Compute domination
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }

                if dominates(objectives, i, j) {
                    dominated[i].push(j);
                } else if dominates(objectives, j, i) {
                    domination_count[i] += 1;
                }
            }
        }

        // First front: points with domination count 0
        let mut current_front: Vec<usize> = (0..n).filter(|&i| domination_count[i] == 0).collect();

        while !current_front.is_empty() {
            let mut next_front = Vec::new();
            for &i in &current_front {
                for &j in &dominated[i] {
                    domination_count[j] -= 1;
                    if domination_count[j] == 0 {
                        next_front.push(j);
                    }
                }
            }
            fronts.push(current_front);
            current_front = next_front;
        }

        fronts
    }

    /// Non-dominated sorting specialized for 2 objectives.
    ///
    /// Uses NaN-safe skyline peeling with objective-0 sort + objective-1 sweep
    /// via [`BetterScore`], guaranteeing finite termination (`<= n` passes)
    /// even when `-Infinity` or `NaN` entries are present.
    fn nondomin_2d(&self, objectives: &ArrayView2<f64>) -> Vec<Vec<usize>> {
        let n = objectives.nrows();
        if n == 0 {
            return Vec::new();
        }

        let mut remaining: Vec<usize> = (0..n).collect();
        let mut fronts: Vec<Vec<usize>> = Vec::new();

        while !remaining.is_empty() {
            remaining.sort_by(|&i, &j| {
                BetterScore::new(objectives[[j, 0]])
                    .cmp(&BetterScore::new(objectives[[i, 0]]))
                    .then_with(|| {
                        BetterScore::new(objectives[[j, 1]])
                            .cmp(&BetterScore::new(objectives[[i, 1]]))
                    })
                    .then_with(|| i.cmp(&j))
            });

            let mut front: Vec<usize> = Vec::new();
            let mut best_obj1: Option<BetterScore<f64>> = None;
            let mut last_pair: Option<(BetterScore<f64>, BetterScore<f64>)> = None;

            for &idx in &remaining {
                let obj0 = BetterScore::new(objectives[[idx, 0]]);
                let obj1 = BetterScore::new(objectives[[idx, 1]]);
                if best_obj1.is_none_or(|best| obj1 > best) {
                    front.push(idx);
                    best_obj1 = Some(obj1);
                    last_pair = Some((obj0, obj1));
                } else if Some((obj0, obj1)) == last_pair {
                    front.push(idx);
                }
            }

            let mut in_front = vec![false; n];
            for &idx in &front {
                in_front[idx] = true;
            }
            remaining.retain(|&idx| !in_front[idx]);
            fronts.push(front);
        }

        fronts
    }

    /// Select arms from 2D `(mu, se)` Pareto fronts for single-objective inputs
    /// without materializing intermediate arrays.
    fn pareto_seed(
        mu: &ArrayView1<f64>,
        sigma: &ArrayView1<f64>,
        num_arms: usize,
        seed: u64,
    ) -> AcquisitionResult {
        let n = mu.len();
        if n == 0 {
            return Err(AcquisitionError::NoCandidates);
        }
        let k = num_arms.min(n);
        if mu.iter().all(|v| v.is_finite()) && sigma.iter().all(|v| v.is_finite()) {
            let empty = ArrayView2::from_shape((0, 0), &[]).expect("0x0 view is valid");
            return Ok(crate::enn_math::pareto_arms(&empty, mu, sigma, k, seed));
        }
        let pair =
            ndarray::Array2::from_shape_fn((n, 2), |(i, c)| if c == 0 { mu[i] } else { sigma[i] });
        let zero_se = ndarray::Array2::zeros((n, 2));
        ParetoAcquisition.select_key(&pair.view(), &zero_se.view(), k, Key::new(seed))
    }
}

fn dominates(objectives: &ArrayView2<f64>, left: usize, right: usize) -> bool {
    let l_row = objectives.row(left);
    let r_row = objectives.row(right);
    if let (Some(l_slice), Some(r_slice)) = (l_row.as_slice(), r_row.as_slice()) {
        return crate::baux::semantics::morbo::dominates(l_slice, r_slice);
    }
    let cols = objectives.ncols();
    if cols == 0 {
        return false;
    }
    let mut strictly_better = false;
    for objective in 0..cols {
        let a = objectives[[left, objective]];
        let b = objectives[[right, objective]];
        if a.is_nan() {
            return false;
        }
        if b.is_nan() {
            strictly_better = true;
            continue;
        }
        let ordering = a.total_cmp(&b);
        if ordering.is_lt() {
            return false;
        }
        strictly_better |= ordering.is_gt();
    }
    strictly_better
}

impl Default for ParetoAcquisition {
    fn default() -> Self {
        Self::new()
    }
}
